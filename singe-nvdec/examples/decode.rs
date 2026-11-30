use std::{env, fs, io::Write, path::PathBuf};

use anyhow::{Context as _, bail};
use singe_cuda::{context::Context as CudaContext, stream::StreamOptions};
use singe_nvdec::{
    decoder::Decoder,
    types::{Codec, DecoderCaps, SurfaceFormat},
};

const PACKET_BYTES: usize = 4096;

fn main() -> anyhow::Result<()> {
    let input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("videos")
        .join("testsrc2.h264");
    let output_path = env::args_os().nth(1).map_or_else(
        || env::temp_dir().join("singe-nvdec-frame.pgm"),
        PathBuf::from,
    );
    let bitstream = fs::read(&input_path)
        .with_context(|| format!("failed to read {}", input_path.display()))?;

    let context = CudaContext::create()?;
    let stream = context.create_stream(StreamOptions::default())?;
    let mut decoder = Decoder::create(&context, Codec::H264)?;

    let mut frames = Vec::new();
    for (timestamp, packet) in (0..).zip(bitstream.chunks(PACKET_BYTES)) {
        decoder.decode(packet, timestamp)?;
        for picture in decoder.take_displayed() {
            let frame = decoder.map(&picture, &stream)?;
            frames.push((
                frame.width(),
                frame.height(),
                frame.surface_format(),
                frame.copy_to_host()?,
            ));
        }
    }

    decoder.finish()?;
    for picture in decoder.take_displayed() {
        let frame = decoder.map(&picture, &stream)?;
        frames.push((
            frame.width(),
            frame.height(),
            frame.surface_format(),
            frame.copy_to_host()?,
        ));
    }

    let Some(format) = decoder.format() else {
        bail!("{} holds no sequence header", input_path.display());
    };
    let caps = DecoderCaps::query(
        &context,
        format.codec,
        format.chroma_format,
        format.bit_depth,
    )?;
    println!(
        "{}: {} {}x{}, {} bits, {} frames, on {} nvdec engines",
        input_path.display(),
        format.codec,
        format.display.width,
        format.display.height,
        format.bit_depth,
        frames.len(),
        caps.decoder_count,
    );

    let Some((width, height, surface_format, bytes)) = frames.get(frames.len() / 2) else {
        bail!("{} decoded to no frames", input_path.display());
    };
    if *surface_format != SurfaceFormat::Nv12 {
        bail!("expected 8-bit NV12 frames, got {surface_format}");
    }

    let luma = &bytes[..*width as usize * *height as usize];
    let mut file = fs::File::create(&output_path)
        .with_context(|| format!("failed to create {}", output_path.display()))?;
    write!(file, "P5\n{width} {height}\n255\n")?;
    file.write_all(luma)?;
    println!(
        "wrote frame {} as {}",
        frames.len() / 2,
        output_path.display()
    );
    Ok(())
}
