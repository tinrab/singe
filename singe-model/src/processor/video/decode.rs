use std::{collections::BTreeSet, io::Cursor, sync::Once};

use ffmpeg_next::{
    Error as FfmpegError, codec, format,
    format::{Pixel, context::StreamIo},
    frame,
    media::Type,
    software::scaling::{Context as Scaler, Flags},
};
use singe::Device;

#[cfg(feature = "nvdec")]
use crate::processor::video::nvdec;
use crate::{
    error::{Error, Result},
    processor::{
        image::Image,
        video::{Video, VideoDecoder, spread},
    },
};

pub(crate) struct Probe {
    pub(crate) index: usize,
    pub(crate) parameters: codec::Parameters,
    pub(crate) wanted: BTreeSet<usize>,
    pub(crate) last: usize,
    rate: f64,
    total: usize,
}

pub(crate) fn media_error(what: &'static str) -> impl FnOnce(FfmpegError) -> Error {
    move |error| Error::Media(format!("{what}: {error}"))
}

fn initialized() -> Result<()> {
    static INIT: Once = Once::new();
    let mut result = Ok(());
    INIT.call_once(|| result = ffmpeg_next::init());
    result.map_err(media_error("initialize FFmpeg"))
}

fn opened(bytes: &[u8]) -> Result<format::context::Input> {
    let io = StreamIo::from_read_seek(Cursor::new(bytes.to_vec()))
        .map_err(media_error("read a video"))?;
    format::input_from_stream(io, None, None).map_err(media_error("open a video"))
}

fn probed(bytes: &[u8], count: usize) -> Result<(format::context::Input, Probe)> {
    let mut input = opened(bytes)?;
    let stream = input
        .streams()
        .best(Type::Video)
        .ok_or_else(|| Error::Media("a video without a video stream".to_owned()))?;
    let index = stream.index();
    let parameters = stream.parameters();
    let rate = f64::from(stream.avg_frame_rate());
    let stored = usize::try_from(stream.frames()).unwrap_or(0);
    let total = if stored > 0 {
        stored
    } else {
        let packets = input
            .packets()
            .filter(|(stream, _)| stream.index() == index)
            .count();
        input = opened(bytes)?;
        packets
    };
    let wanted = if total <= count {
        (0..total).collect::<BTreeSet<_>>()
    } else {
        spread(total, count).into_iter().collect()
    };
    let Some(&last) = wanted.last() else {
        return Err(Error::Media("a video without frames".to_owned()));
    };
    Ok((
        input,
        Probe {
            index,
            parameters,
            wanted,
            last,
            rate,
            total,
        },
    ))
}

impl Video {
    pub fn decode(
        bytes: &[u8],
        count: usize,
        decoder: VideoDecoder,
        device: Device,
    ) -> Result<(Self, f64)> {
        initialized()?;
        let (mut input, probe) = probed(bytes, count)?;
        let on_gpu = match (decoder, device) {
            (VideoDecoder::Cpu, _) | (VideoDecoder::Auto, Device::Cpu | Device::Meta) => false,
            (VideoDecoder::Nvdec, Device::Cpu | Device::Meta) => {
                return Err(Error::invalid("NVDEC decoding for a model off the GPU"));
            }
            (VideoDecoder::Auto | VideoDecoder::Nvdec, Device::Cuda(_)) => true,
        };
        let frames = if on_gpu {
            match decode_gpu(&mut input, &probe, device) {
                Ok(frames) => frames,
                Err(error) if decoder == VideoDecoder::Auto => {
                    tracing::debug!("decoding the video with FFmpeg, as NVDEC failed: {error}");
                    let (mut input, probe) = probed(bytes, count)?;
                    decode_cpu(&mut input, &probe)?
                }
                Err(error) => return Err(error),
            }
        } else {
            decode_cpu(&mut input, &probe)?
        };

        if frames.is_empty() {
            return Err(Error::Media(
                "a video whose frames do not decode".to_owned(),
            ));
        }

        // The samples' rate is the stream's, thinned as the samples thin its frames.
        let rate = if probe.rate.is_finite() && probe.rate > 0.0 {
            probe.rate * frames.len() as f64 / probe.total.max(1) as f64
        } else {
            1.0
        };
        Ok((Self { frames }, rate))
    }
}

#[cfg(feature = "nvdec")]
fn decode_gpu(
    input: &mut format::context::Input,
    probe: &Probe,
    device: Device,
) -> Result<Vec<Image>> {
    nvdec::decode(input, probe, device)
}

#[cfg(not(feature = "nvdec"))]
fn decode_gpu(
    _input: &mut format::context::Input,
    _probe: &Probe,
    _device: Device,
) -> Result<Vec<Image>> {
    Err(Error::unsupported(
        "NVDEC decoding in a build without the `nvdec` feature",
    ))
}

fn decode_cpu(input: &mut format::context::Input, probe: &Probe) -> Result<Vec<Image>> {
    let mut decoder = codec::context::Context::from_parameters(probe.parameters.clone())
        .map_err(media_error("read a video's codec"))?
        .decoder()
        .video()
        .map_err(media_error("open a video decoder"))?;
    let mut scaler: Option<Scaler> = None;
    let mut decoded = frame::Video::empty();
    let mut frames = Vec::with_capacity(probe.wanted.len());
    let mut position = 0;
    let mut take = |decoder: &mut codec::decoder::Video, frames: &mut Vec<Image>| -> Result<bool> {
        while decoder.receive_frame(&mut decoded).is_ok() {
            if probe.wanted.contains(&position) {
                let scaler = match &mut scaler {
                    Some(scaler) => scaler,
                    None => scaler.insert(
                        Scaler::get(
                            decoded.format(),
                            decoded.width(),
                            decoded.height(),
                            Pixel::RGB24,
                            decoded.width(),
                            decoded.height(),
                            Flags::BILINEAR,
                        )
                        .map_err(media_error("convert a video's frames to RGB"))?,
                    ),
                };
                frames.push(rgb(scaler, &decoded)?);
            }

            position += 1;
            if position > probe.last {
                return Ok(true);
            }
        }
        Ok(false)
    };
    for (stream, packet) in input.packets() {
        if stream.index() != probe.index {
            continue;
        }

        decoder
            .send_packet(&packet)
            .map_err(media_error("decode a video packet"))?;
        if take(&mut decoder, &mut frames)? {
            return Ok(frames);
        }
    }

    decoder
        .send_eof()
        .map_err(media_error("finish decoding a video"))?;
    take(&mut decoder, &mut frames)?;
    Ok(frames)
}

fn rgb(scaler: &mut Scaler, decoded: &frame::Video) -> Result<Image> {
    let mut converted = frame::Video::empty();
    scaler
        .run(decoded, &mut converted)
        .map_err(media_error("convert a video frame to RGB"))?;
    let (width, height) = (converted.width(), converted.height());
    let stride = converted.stride(0);
    let row = width as usize * 3;
    let data = converted.data(0);
    let pixels = (0..height as usize)
        .flat_map(|line| &data[line * stride..line * stride + row])
        .copied()
        .collect();
    Ok(Image {
        width,
        height,
        pixels,
    })
}
