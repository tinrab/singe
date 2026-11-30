use ffmpeg_next::{codec, codec::Id, format, format::Pixel};
use singe::Device;
use singe_cuda::{
    context::Context as CudaContext,
    device::Device as CudaDevice,
    stream::{Stream, StreamOptions},
};
use singe_nvdec::{
    decoder::Decoder,
    error::Error as NvdecError,
    types::{ChromaFormat, Codec, DecoderCaps, SequenceFormat, SurfaceFormat},
};

use crate::{
    error::{Error, Result},
    processor::{
        image::Image,
        video::decode::{Probe, media_error},
    },
};

const START_CODE: &[u8] = &[0, 0, 0, 1];

enum Bitstream {
    AnnexB,
    Prefixed { length: usize, header: Vec<u8> },
    Prepended { header: Vec<u8> },
}

pub(crate) fn decode(
    input: &mut format::context::Input,
    probe: &Probe,
    device: Device,
) -> Result<Vec<Image>> {
    let Device::Cuda(index) = device else {
        return Err(Error::invalid("NVDEC decoding for a model off the GPU"));
    };
    let context = CudaContext::create_for_device(CudaDevice::new(index)).map_err(nvdec_error)?;
    let parameters = codec::context::Context::from_parameters(probe.parameters.clone())
        .map_err(media_error("read a video's codec"))?;
    let extradata = parameters.extradata().unwrap_or_default().to_vec();
    let opened = parameters
        .decoder()
        .video()
        .map_err(media_error("read a video's format"))?;
    let codec = match opened.id() {
        Id::H264 => Codec::H264,
        Id::HEVC => Codec::Hevc,
        Id::VP9 => Codec::Vp9,
        Id::AV1 => Codec::Av1,
        other => {
            return Err(Error::unsupported(format!(
                "NVDEC decoding of {other:?}, where it reads H.264, HEVC, VP9, and AV1"
            )));
        }
    };
    let bit_depth = match opened.format() {
        Pixel::YUV420P | Pixel::YUVJ420P | Pixel::NV12 => 8,
        Pixel::YUV420P10LE | Pixel::P010LE => 10,
        Pixel::YUV420P12LE => 12,
        other => {
            return Err(Error::unsupported(format!(
                "NVDEC decoding of {other:?} pixels, where it reads 4:2:0 at 8, 10, or 12 bits"
            )));
        }
    };
    let caps = DecoderCaps::query(&context, codec, ChromaFormat::Yuv420, bit_depth)
        .map_err(nvdec_error)?;
    if !caps.is_size_supported(opened.width(), opened.height()) {
        return Err(Error::unsupported(format!(
            "NVDEC decoding of {codec:?} at {}x{} on this GPU",
            opened.width(),
            opened.height()
        )));
    }

    let bitstream = Bitstream::read(codec, &extradata)?;
    let cuda_stream = context
        .create_stream(StreamOptions::default())
        .map_err(nvdec_error)?;
    let mut decoder = Decoder::create(&context, codec).map_err(nvdec_error)?;
    let mut frames = Vec::with_capacity(probe.wanted.len());
    let mut position = 0;
    let mut first = true;
    for (stream, packet) in input.packets() {
        if stream.index() != probe.index {
            continue;
        }

        let Some(data) = packet.data() else {
            continue;
        };
        let data = bitstream.converted(data, first || packet.is_key())?;
        first = false;
        decoder
            .decode(&data, packet.pts().unwrap_or(0))
            .map_err(nvdec_error)?;
        if take(
            &mut decoder,
            &cuda_stream,
            probe,
            &mut position,
            &mut frames,
        )? {
            return Ok(frames);
        }
    }

    decoder.finish().map_err(nvdec_error)?;
    take(
        &mut decoder,
        &cuda_stream,
        probe,
        &mut position,
        &mut frames,
    )?;
    Ok(frames)
}

fn take(
    decoder: &mut Decoder,
    stream: &Stream,
    probe: &Probe,
    position: &mut usize,
    frames: &mut Vec<Image>,
) -> Result<bool> {
    let format = decoder.format();
    for picture in decoder.take_displayed() {
        if probe.wanted.contains(position)
            && let Some(format) = &format
        {
            let mapped = decoder.map(&picture, stream).map_err(nvdec_error)?;
            let bytes = mapped.copy_to_host().map_err(nvdec_error)?;
            frames.push(rgb(
                &bytes,
                mapped.width(),
                mapped.height(),
                mapped.surface_format(),
                format,
            )?);
        }

        *position += 1;
        if *position > probe.last {
            return Ok(true);
        }
    }
    Ok(false)
}

fn nvdec_error(error: impl Into<NvdecError>) -> Error {
    Error::Media(format!("decode a video with NVDEC: {}", error.into()))
}

impl Bitstream {
    fn read(codec: Codec, extradata: &[u8]) -> Result<Self> {
        // MP4 and MKV store H.264 and HEVC with length-prefixed units and their parameter sets in the codec's extradata, where NVDEC's parser reads start codes.
        // AV1 keeps its sequence header there.
        let is_configuration = extradata.first() == Some(&1);
        match codec {
            Codec::H264 if is_configuration => avc_configuration(extradata),
            Codec::Hevc if is_configuration => hevc_configuration(extradata),
            Codec::Av1 if extradata.len() > 4 => Ok(Self::Prepended {
                header: extradata[4..].to_vec(),
            }),
            _ => Ok(Self::AnnexB),
        }
    }

    fn converted(&self, packet: &[u8], is_key: bool) -> Result<Vec<u8>> {
        match self {
            Self::AnnexB => Ok(packet.to_vec()),
            Self::Prepended { header } => Ok(if is_key {
                [header.as_slice(), packet].concat()
            } else {
                packet.to_vec()
            }),
            Self::Prefixed { length, header } => {
                let mut converted = if is_key { header.clone() } else { Vec::new() };
                let mut rest = packet;
                while !rest.is_empty() {
                    let (prefix, after) = rest.split_at_checked(*length).ok_or_else(truncated)?;
                    let size = prefix
                        .iter()
                        .fold(0_usize, |size, &byte| (size << 8) | usize::from(byte));
                    let (unit, after) = after.split_at_checked(size).ok_or_else(truncated)?;
                    converted.extend_from_slice(START_CODE);
                    converted.extend_from_slice(unit);
                    rest = after;
                }
                Ok(converted)
            }
        }
    }
}

fn truncated() -> Error {
    Error::Media("a video packet whose units overrun it".to_owned())
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.position + count;
        let taken = self.bytes.get(self.position..end).ok_or_else(|| {
            Error::Media("a video codec configuration shorter than it says".to_owned())
        })?;
        self.position = end;
        Ok(taken)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn short(&mut self) -> Result<usize> {
        let bytes = self.take(2)?;
        Ok(usize::from(u16::from_be_bytes([bytes[0], bytes[1]])))
    }

    fn units(&mut self, count: usize, header: &mut Vec<u8>) -> Result<()> {
        for _ in 0..count {
            let size = self.short()?;
            header.extend_from_slice(START_CODE);
            header.extend_from_slice(self.take(size)?);
        }
        Ok(())
    }
}

fn avc_configuration(extradata: &[u8]) -> Result<Bitstream> {
    // ISO/IEC 14496-15's AVCDecoderConfigurationRecord: the length size in byte 4, then the sequence and picture parameter sets.
    let mut reader = Reader {
        bytes: extradata,
        position: 4,
    };
    let length = usize::from(reader.byte()? & 0b11) + 1;
    let mut header = Vec::new();
    let sequences = usize::from(reader.byte()? & 0b1_1111);
    reader.units(sequences, &mut header)?;
    let pictures = usize::from(reader.byte()?);
    reader.units(pictures, &mut header)?;
    Ok(Bitstream::Prefixed { length, header })
}

fn hevc_configuration(extradata: &[u8]) -> Result<Bitstream> {
    // ISO/IEC 14496-15's HEVCDecoderConfigurationRecord: the length size in byte 21, then arrays of parameter sets from byte 22.
    let mut reader = Reader {
        bytes: extradata,
        position: 21,
    };
    let length = usize::from(reader.byte()? & 0b11) + 1;
    let mut header = Vec::new();
    let arrays = reader.byte()?;
    for _ in 0..arrays {
        reader.byte()?;
        let units = reader.short()?;
        reader.units(units, &mut header)?;
    }
    Ok(Bitstream::Prefixed { length, header })
}

fn rgb(
    bytes: &[u8],
    width: u32,
    height: u32,
    surface: SurfaceFormat,
    format: &SequenceFormat,
) -> Result<Image> {
    if !matches!(surface, SurfaceFormat::Nv12 | SurfaceFormat::P016) {
        return Err(Error::unsupported(format!(
            "NVDEC frames in {surface}, where only 4:2:0 converts to RGB"
        )));
    }

    let (red, blue) = match format.matrix_coefficients {
        1 => (0.2126, 0.0722),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    // The stream's matrix and range convert each pixel, which takes the chroma sample of its 2x2 block.
    let green = 1.0 - red - blue;
    let (luma_scale, luma_offset, chroma_scale) = if format.is_full_range {
        (1.0, 0.0, 1.0)
    } else {
        (255.0 / 219.0, 16.0, 255.0 / 224.0)
    };
    let sample = surface.bytes_per_sample();
    let (width, height) = (width as usize, height as usize);
    let luma_row = width * sample;
    let chroma_row = width.div_ceil(2) * 2 * sample;
    let chroma_start = luma_row * height;
    // P016 keeps each sample in a little-endian word's high bits, so the word over 256 is the value on the 8-bit scale.
    let read = |offset: usize| -> f32 {
        if sample == 1 {
            f32::from(bytes[offset])
        } else {
            f32::from(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])) / 256.0
        }
    };
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let luma = (read(y * luma_row + x * sample) - luma_offset) * luma_scale;
            let chroma = chroma_start + (y / 2) * chroma_row + (x / 2) * 2 * sample;
            let cb = (read(chroma) - 128.0) * chroma_scale;
            let cr = (read(chroma + sample) - 128.0) * chroma_scale;
            let r = luma + 2.0 * (1.0 - red) * cr;
            let g = luma
                - 2.0 * blue * (1.0 - blue) / green * cb
                - 2.0 * red * (1.0 - red) / green * cr;
            let b = luma + 2.0 * (1.0 - blue) * cb;
            pixels.extend([r, g, b].map(|value| value.round().clamp(0.0, 255.0) as u8));
        }
    }
    Ok(Image {
        width: width as u32,
        height: height as u32,
        pixels,
    })
}
