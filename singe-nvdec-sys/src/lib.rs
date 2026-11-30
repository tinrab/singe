//! Low-level FFI bindings for NVIDIA NVDEC, the hardware video decoder of the NVIDIA Video Codec SDK.
//!
//! Most users want the safe crate, `singe-nvdec`.
//!
//! # Bindings
//!
//! | Binds                                                    | Header                                       | Module     | Feature      |
//! | -------------------------------------------------------- | -------------------------------------------- | ---------- | ------------ |
//! | the decoder, the bitstream parser, and the context locks | `dynlink_cuviddec.h` and `dynlink_nvcuvid.h` | crate root | `nvdec_12_1` |
//!
//! The `nvdec_12_1` feature is on by default.
//! The bindings are generated with bindgen from FFmpeg's `nv-codec-headers` 12.1, which declare the Video Codec SDK 12.1 API.
//! The CUDA types they name, such as `CUresult` and `CUcontext`, are `singe-cuda-sys`'s.
//!
//! # Loading
//!
//! Nothing links at build time.
//! [`singe_loader`] loads `libnvcuvid`, which the NVIDIA driver installs, on the first call of one of its functions, or up front with [`load`].
//! When the library or one of its symbols is missing, a function returns an error status, and [`take_absence`] reports what was missing.
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unnecessary_transmutes,
    unused_imports,
    unused_qualifications,
    unpredictable_function_pointer_comparisons,
    missing_debug_implementations,
    unnameable_types,
    unreachable_pub,
    clippy::correctness,
    clippy::suspicious,
    clippy::complexity,
    clippy::perf,
    clippy::style,
    clippy::absolute_paths,
    clippy::pedantic,
    clippy::nursery,
    clippy::undocumented_unsafe_blocks,
    reason = "generated bindings preserve upstream ABI conventions and documentation"
)]

#[cfg(not(feature = "nvdec_12_1"))]
compile_error!("singe-nvdec-sys requires a version feature, such as `nvdec_12_1`");

use singe_cuda_sys::driver::{CUcontext, CUresult, CUstream};

#[cfg(feature = "nvdec_12_1")]
include!("sys_1201.rs");

pub use singe_loader::{Absence, LoadError, take_absence};

static LIBRARY: singe_loader::Library = singe_loader::Library::nvcuvid();

/// Loads NVDEC now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load() -> Result<(), LoadError> {
    LIBRARY.load()
}
