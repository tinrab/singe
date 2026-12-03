//! Values more than one command takes.

use clap::{Args, ValueEnum};
use singe_model::{
    ExpertPlacement, processor::video::VideoDecoder, quantization::Quantize, source::Split,
};
use singe_server::config::DataTypeChoice;

#[derive(Args)]
pub struct LoadArguments {
    /// The task to run, or else each snapshot's default.
    #[arg(long)]
    pub task: Option<String>,
    /// The type the weights load in.
    #[arg(long = "type", value_enum)]
    pub data_type: Option<TypeChoice>,
    /// What a dense checkpoint's decoder weights are rounded to as they load.
    #[arg(long, value_enum)]
    pub quantize: Option<QuantizeChoice>,
    /// Where a mixture of experts keeps its routed experts: `device`, or `host:SIZE` or `file:SIZE`, in host memory or the checkpoint's files behind a device cache of `SIZE`, such as `host:4GiB`.
    #[arg(long)]
    pub experts: Option<ExpertPlacement>,
    /// `cuda`, `cuda:N`, or `cpu`.
    /// `singe serve` also takes several `cuda:N` separated by commas, such as `cuda:0,cuda:1`, which a text generation model splits over, each device holding a share of its weights, as `--split` says.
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

#[derive(Clone, Copy, ValueEnum)]
pub enum QuantizeChoice {
    /// `F8E4M3` with a scale per output feature.
    Fp8,
    /// `I8` with a scale per output feature.
    Int8,
    /// Signed 4-bit integers with a scale per group of 128 input features.
    Int4,
}

impl QuantizeChoice {
    pub const fn quantize(self) -> Quantize {
        match self {
            Self::Fp8 => Quantize::Fp8,
            Self::Int8 => Quantize::Int8,
            Self::Int4 => Quantize::Int4,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SplitChoice {
    /// By the model's tensors or experts where it can, and by its layers otherwise.
    Model,
    /// A range of the model's layers on each device, which passes its hidden state to the next.
    Layers,
    /// The whole model on each device, and each sequence's attention cache dealt out a token to each device in turn.
    Context,
}

impl SplitChoice {
    pub const fn split(self) -> Split {
        match self {
            Self::Model => Split::Model,
            Self::Layers => Split::Layers,
            Self::Context => Split::Context,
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
