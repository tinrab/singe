# singe-nvdec-sys

<!-- [![Rust](https://github.com/tinrab/singe/workflows/Rust/badge.svg)](https://github.com/tinrab/singe/actions) -->

[![Latest version](https://img.shields.io/crates/v/singe-nvdec-sys.svg)](https://crates.io/crates/singe-nvdec-sys)
[![Documentation](https://docs.rs/singe-nvdec-sys/badge.svg)](https://docs.rs/singe-nvdec-sys)
![License](https://img.shields.io/crates/l/singe-nvdec-sys.svg)

Low-level FFI bindings for NVIDIA NVDEC, the hardware video decoder of the NVIDIA Video Codec SDK.

Most users want the safe crate, [`singe-nvdec`](../singe-nvdec/README.md).

## Bindings

| Binds                                                    | Header                                       | Module     | Feature      |
| -------------------------------------------------------- | -------------------------------------------- | ---------- | ------------ |
| the decoder, the bitstream parser, and the context locks | `dynlink_cuviddec.h` and `dynlink_nvcuvid.h` | crate root | `nvdec_12_1` |

The `nvdec_12_1` feature is on by default.
The bindings are generated with bindgen from FFmpeg's `nv-codec-headers` 12.1, which declare the Video Codec SDK 12.1 API.
The CUDA types they name, such as `CUresult` and `CUcontext`, are `singe-cuda-sys`'s.

## Loading

Nothing links at build time.
[`singe-loader`](../singe-loader/README.md) loads `libnvcuvid`, which the NVIDIA driver installs, on the first call of one of its functions, or up front with `load`.
When the library or one of its symbols is missing, a function returns an error status, and `take_absence` reports what was missing.
