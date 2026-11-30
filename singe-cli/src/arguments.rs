//! Values more than one command takes.

use clap::{Args, ValueEnum};
use singe_model::processor::video::VideoDecoder;
use singe_server::config::DataTypeChoice;

#[derive(Args)]
pub struct LoadArguments {
    /// The task to run, or else each snapshot's default.
    #[arg(long)]
    pub task: Option<String>,
    /// The type the weights load in.
    #[arg(long = "type", value_enum)]
    pub data_type: Option<TypeChoice>,
    /// `cuda`, `cuda:N`, or `cpu`.
    #[arg(long)]
    pub device: Option<String>,
    /// How video files decode.
    /// `auto` uses NVDEC when the model is on a GPU that decodes the codec, and the CPU otherwise.
    #[arg(long, value_enum)]
    pub video_decoder: Option<VideoDecoderChoice>,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum VideoDecoderChoice {
    Auto,
    Cpu,
    Nvdec,
}

impl VideoDecoderChoice {
    pub const fn decoder(self) -> VideoDecoder {
        match self {
            Self::Auto => VideoDecoder::Auto,
            Self::Cpu => VideoDecoder::Cpu,
            Self::Nvdec => VideoDecoder::Nvdec,
        }
    }
}

#[derive(Clone, Copy, Default, ValueEnum)]
pub enum TypeChoice {
    #[default]
    Auto,
    F32,
    F16,
    Bf16,
}

impl TypeChoice {
    pub const fn choice(self) -> DataTypeChoice {
        match self {
            Self::Auto => DataTypeChoice::Auto,
            Self::F32 => DataTypeChoice::F32,
            Self::F16 => DataTypeChoice::F16,
            Self::Bf16 => DataTypeChoice::Bf16,
        }
    }
}
