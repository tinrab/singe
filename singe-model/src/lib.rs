//! Models built on Singe, loaded from Singe's own format or from Hugging Face snapshots, with the processors that turn a task's inputs into a model's and back.

pub mod assembly;
mod batch;
mod decoder_cache;
mod error;
#[cfg(any(feature = "cuda_13_4", feature = "onnx"))]
pub mod export;
pub mod format;
pub mod function;
pub mod head;
mod host;
pub mod model;
pub mod processor;
pub mod quantization;
pub mod schema;
pub mod source;
pub mod structured;
pub mod task;
pub mod tune;
#[cfg(feature = "cuda_13_4")]
mod utility;

pub use self::{
    batch::{BatchOptions, TokenSink},
    error::{Error, Result},
    source::{ExpertPlacement, Format, LoadOptions, Source},
};
