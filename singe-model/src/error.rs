use std::{
    io::Error as IoError,
    path::{Path, PathBuf},
    result::Result as StdResult,
};

use image::ImageError;
use serde_json::Error as JsonError;
use singe::Error as SingeError;
#[cfg(feature = "cuda_13_4")]
use singe::backend::cuda::export::compiled::ProgramError;
#[cfg(feature = "onnx")]
use singe::onnx::Error as OnnxError;
use singe_onnx::Error as OnnxFileError;
use thiserror::Error;
use tokenizers::Error as TokenizerError;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error(transparent)]
    Singe(#[from] SingeError),
    // Boxed, since the ONNX error would double the size of every `Result` here.
    #[cfg(feature = "onnx")]
    #[error(transparent)]
    Onnx(Box<OnnxError>),
    #[cfg(feature = "cuda_13_4")]
    #[error(transparent)]
    Program(Box<ProgramError>),
    #[error("failed to read the ONNX file {}", path.display())]
    OnnxFile {
        path: PathBuf,
        #[source]
        source: OnnxFileError,
    },
    #[error("failed to access {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: IoError,
    },
    #[error("failed to parse {}", path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: JsonError,
    },
    #[error("failed to {what}")]
    JsonValue {
        what: &'static str,
        #[source]
        source: JsonError,
    },
    #[error("unsupported model config: {0}")]
    UnsupportedConfig(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error(
        "model {repository} is not in the Hugging Face cache at {}; download it with `hf download {repository}`",
        cache.display()
    )]
    NotCached { repository: String, cache: PathBuf },
    #[error(
        "model {repository} is in the Hugging Face cache at {}, but not its revision {revision}; download it with `hf download {repository} --revision {revision}`",
        cache.display()
    )]
    RevisionNotCached {
        repository: String,
        revision: String,
        cache: PathBuf,
    },
    #[error(
        "the model directory {} lacks the weight files {}",
        directory.display(),
        files.join(", ")
    )]
    MissingWeights {
        directory: PathBuf,
        files: Vec<String>,
    },
    #[error(
        "model {repository}:{quantization}, whose cached snapshot holds no GGUF file ending in {}.gguf but {}; download one with `hf download {repository} --include '*{}*.gguf'`",
        quantization.to_lowercase(),
        held_files(.held),
        quantization.to_uppercase()
    )]
    GgufNotCached {
        repository: String,
        quantization: String,
        held: Vec<String>,
    },
    #[error("checkpoint tensors no rule maps: {0:?}")]
    UnmappedTensors(Vec<String>),
    #[error("failed to render chat template")]
    Template(#[source] minijinja::Error),
    #[error("failed to access the image {}", path.display())]
    Image {
        path: PathBuf,
        #[source]
        source: ImageError,
    },
    #[error("failed to encode an image")]
    ImageEncoding(#[source] ImageError),
    #[error("unreadable media: {0}")]
    Media(String),
    /// A failed load of a head that none of the snapshot's classes names, so the snapshot may lack the head's weights.
    #[error("loading head {head} from a snapshot of {classes:?}")]
    HeadWeights {
        head: &'static str,
        classes: Vec<String>,
        #[source]
        source: Box<Self>,
    },
    #[error("failed to {what}")]
    Tokenizer {
        what: &'static str,
        #[source]
        source: TokenizerError,
    },
    #[error("grammar failed: {0}")]
    Grammar(String),
}

pub type Result<T> = StdResult<T, Error>;

#[cfg(feature = "onnx")]
impl From<OnnxError> for Error {
    fn from(error: OnnxError) -> Self {
        Self::Onnx(Box::new(error))
    }
}

#[cfg(feature = "cuda_13_4")]
impl From<ProgramError> for Error {
    fn from(error: ProgramError) -> Self {
        Self::Program(Box::new(error))
    }
}

impl Error {
    #[must_use]
    pub fn unsupported(what: impl Into<String>) -> Self {
        Self::UnsupportedConfig(what.into())
    }

    #[must_use]
    pub fn invalid(what: impl Into<String>) -> Self {
        Self::InvalidInput(what.into())
    }

    /// Returns a closure for `map_err` that wraps a failed access to `path` as [`Error::Io`].
    pub(crate) fn io(path: &Path) -> impl FnOnce(IoError) -> Self + use<> {
        let path = path.to_owned();
        move |source| Self::Io { path, source }
    }

    pub(crate) fn onnx_file(path: &Path) -> impl FnOnce(OnnxFileError) -> Self + use<> {
        let path = path.to_owned();
        move |source| Self::OnnxFile { path, source }
    }

    pub(crate) fn json(path: &Path) -> impl FnOnce(JsonError) -> Self + use<> {
        let path = path.to_owned();
        move |source| Self::Json { path, source }
    }

    pub(crate) fn json_value(what: &'static str) -> impl FnOnce(JsonError) -> Self + use<> {
        move |source| Self::JsonValue { what, source }
    }

    pub(crate) fn image(path: &Path) -> impl FnOnce(ImageError) -> Self + use<> {
        let path = path.to_owned();
        move |source| Self::Image { path, source }
    }
}

fn held_files(held: &[String]) -> String {
    if held.is_empty() {
        return "none".to_owned();
    }

    held.join(", ")
}
