//! Errors and NVDEC status codes.

use std::{borrow::Cow, result::Result as StdResult};

use singe_cuda::{error::Error as CudaError, sys::driver};
use singe_nvdec_sys as sys;
use thiserror::Error;

singe_core::wrapper_status! {
    library = "nvdec",
    error = Error::Nvdec,
    raw = driver::CUresult,
    success = CUDA_SUCCESS,
    absence = sys::take_absence,
    unknown = "UNKNOWN_NVDEC_STATUS",
    /// Status returned by NVDEC functions, which report CUDA driver results.
    pub enum Status: u32 {
        /// The call succeeded.
        Success = CUDA_SUCCESS => "success",
        /// An argument was invalid, such as a decode setting outside the GPU's capabilities.
        InvalidValue = CUDA_ERROR_INVALID_VALUE => "invalid value",
        /// The GPU ran out of memory for decode or output surfaces.
        OutOfMemory = CUDA_ERROR_OUT_OF_MEMORY => "out of memory",
        /// The CUDA driver was not initialized.
        NotInitialized = CUDA_ERROR_NOT_INITIALIZED => "not initialized",
        /// No CUDA device is available.
        NoDevice = CUDA_ERROR_NO_DEVICE => "no device",
        /// No CUDA context is current, or the current one is invalid.
        InvalidContext = CUDA_ERROR_INVALID_CONTEXT => "invalid context",
        /// A decoded picture could not be mapped.
        MapFailed = CUDA_ERROR_MAP_FAILED => "map failed",
        /// A mapped picture could not be unmapped.
        UnmapFailed = CUDA_ERROR_UNMAP_FAILED => "unmap failed",
        /// A parser, decoder, or context lock handle was invalid.
        InvalidHandle = CUDA_ERROR_INVALID_HANDLE => "invalid handle",
        /// The GPU does not decode the requested codec, format, or size.
        NotSupported = CUDA_ERROR_NOT_SUPPORTED => "not supported",
        /// NVDEC failed for an unspecified reason.
        UnknownError = CUDA_ERROR_UNKNOWN => "unknown error",
    }
}

/// Error returned by NVDEC wrappers.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum Error {
    /// NVDEC or one of its symbols would not load.
    #[error(transparent)]
    Load(#[from] sys::LoadError),

    /// CUDA call failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),

    /// NVDEC call failed.
    #[error("nvdec error ({code}): {}", code.description())]
    Nvdec {
        /// Status returned by NVDEC.
        code: Status,
    },

    /// NVDEC returned a null handle.
    #[error("unexpected null handle")]
    NullHandle,

    /// A stream belongs to a different CUDA context.
    #[error("stream belongs to a different cuda context")]
    StreamContextMismatch,

    /// A native enum value has no typed variant in this crate.
    #[error("unknown `{name}` value {value}")]
    UnknownEnumValue {
        /// Name of the typed enum.
        name: Cow<'static, str>,
        /// Unrecognized native value.
        value: i64,
    },

    /// Value does not fit the type NVDEC expects.
    #[error("`{name}` is out of range")]
    OutOfRange {
        /// Name of the argument or field.
        name: Cow<'static, str>,
    },

    /// The video uses a format this crate or the GPU does not decode.
    #[error("unsupported video: {reason}")]
    Unsupported {
        /// What is not supported.
        reason: Cow<'static, str>,
    },

    /// A picture came from another decoder, or from a sequence the decoder has since replaced.
    #[error("picture belongs to another decoder or an earlier sequence")]
    StalePicture,

    /// A parser callback panicked, and the parse stopped.
    #[error("nvdec `{name}` callback panicked")]
    CallbackPanicked {
        /// Name of the callback.
        name: Cow<'static, str>,
    },
}

/// Result type of NVDEC wrappers.
pub type Result<T> = StdResult<T, Error>;

impl From<singe_core::UnknownEnumValue> for Error {
    fn from(error: singe_core::UnknownEnumValue) -> Self {
        Self::UnknownEnumValue {
            name: error.name.into(),
            value: error.value,
        }
    }
}

impl Error {
    pub(crate) fn out_of_range(name: impl Into<Cow<'static, str>>) -> Self {
        Self::OutOfRange { name: name.into() }
    }

    pub(crate) fn unsupported(reason: impl Into<Cow<'static, str>>) -> Self {
        Self::Unsupported {
            reason: reason.into(),
        }
    }
}

// Converts a raw NVDEC status into this crate's `Result`.
macro_rules! try_ffi {
    ($expr:expr) => {
        $crate::error::Error::check($expr)
    };
}

pub(crate) use try_ffi;
