//! Binding documentation injection and cuTile kernel generation for workspace commands.

/// Generates cuTile kernels for the supported scalar dtypes.
pub mod cutile_dtype_kernels;

/// Generates fused cuTile kernels from the configured expressions.
pub mod cutile_fused;

/// Adds scraped NVIDIA API documentation to generated FFI declarations.
pub mod document;

/// Generates the C header of the CUDA emulator library.
pub mod emulator_header;

/// Generates the checked-in ONNX protobuf types of `singe-onnx`.
pub mod onnx_proto;

/// Locates the workspace and writes generated files only when their contents change.
pub mod utility;
