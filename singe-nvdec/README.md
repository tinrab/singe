# singe-nvdec

<!-- [![Rust](https://github.com/tinrab/singe/workflows/Rust/badge.svg)](https://github.com/tinrab/singe/actions) -->

[![Latest version](https://img.shields.io/crates/v/singe-nvdec.svg)](https://crates.io/crates/singe-nvdec)
[![Documentation](https://docs.rs/singe-nvdec/badge.svg)](https://docs.rs/singe-nvdec)
![License](https://img.shields.io/crates/l/singe-nvdec.svg)

Safe Rust wrappers for NVIDIA NVDEC, for decoding video on the GPU.

This crate provides:

- **Decoding:** `Decoder` parses a codec's elementary stream, such as H.264 or HEVC in Annex B form, decodes it on the GPU's NVDEC engines, and returns its pictures in display order.
- **Mapped frames:** `MappedFrame` exposes a decoded picture as a device surface in NV12, P016, or planar 4:4:4, and copies it to host memory.
- **Capabilities:** `DecoderCaps` reports whether the GPU decodes a codec, chroma format, and bit depth, and at what sizes.

The crate demuxes nothing: a container's packets come from a demuxer, such as `ffmpeg-next`, or the elementary stream is read as it is.

## Example

Decode an H.264 elementary stream and copy each picture to host memory:

```rust,no_run
use std::fs;

use singe_cuda::{context::Context, stream::StreamOptions};
use singe_nvdec::{decoder::Decoder, types::Codec};

fn main() -> anyhow::Result<()> {
    let context = Context::create()?;
    let stream = context.create_stream(StreamOptions::default())?;
    let mut decoder = Decoder::create(&context, Codec::H264)?;

    let bitstream = fs::read("input.h264")?;
    let mut frames = Vec::new();
    for (timestamp, packet) in (0..).zip(bitstream.chunks(4096)) {
        decoder.decode(packet, timestamp)?;
        for picture in decoder.take_displayed() {
            frames.push(decoder.map(&picture, &stream)?.copy_to_host()?);
        }
    }
    decoder.finish()?;
    for picture in decoder.take_displayed() {
        frames.push(decoder.map(&picture, &stream)?.copy_to_host()?);
    }
    Ok(())
}
```

`decode` blocks while NVDEC decodes the pictures a packet completes.
A displayed picture's surface is reused by later pictures, so map each picture before more than four further pictures are displayed.
`map` enqueues NVDEC's post-processing on the stream it is given, and `copy_to_host` copies on that stream and waits.

## Loading

Nothing links at build time.
[`singe-nvdec-sys`](../singe-nvdec-sys/README.md) loads `libnvcuvid`, which the NVIDIA driver installs, on the first NVDEC call.

## More examples

- [Decode](./examples/decode.rs): decode an H.264 elementary stream, print its format, and write one frame's luma plane as a PGM file.
