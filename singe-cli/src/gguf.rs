//! `singe gguf`: writes a model as a GGUF file llama.cpp reads.

use std::{fs, path::PathBuf};

use anyhow::{Context as _, Result};
use bytesize::ByteSize;
use clap::{Args, Subcommand, ValueEnum};
use singe::nn::checkpoint::gguf::GgmlType;
use singe_model::{Source, format::gguf};

#[derive(Subcommand)]
pub enum GgufCommand {
    /// Convert a dense Llama, Qwen2, or Qwen3 model to a GGUF file.
    ///
    /// Writes norms in F32 and matrices in `--type`.
    Build(BuildArguments),
}

impl GgufCommand {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Build(arguments) => build(&arguments),
        }
    }
}

#[derive(Args)]
pub struct BuildArguments {
    /// A model directory, or a Hugging Face repository the local cache holds, as `owner/name` or `owner/name@revision`.
    model: String,
    /// The GGUF file to write.
    output: PathBuf,
    /// The type of the written matrices; a matrix whose rows do not split into blocks of 32 is written in F16 for `q8_0`.
    #[arg(long = "type", value_enum, default_value_t = MatrixType::Q8_0)]
    data_type: MatrixType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum MatrixType {
    F16,
    Bf16,
    #[value(name = "q8_0")]
    Q8_0,
}

fn build(arguments: &BuildArguments) -> Result<()> {
    let source = Source::find(&arguments.model)?;
    let matrices = match arguments.data_type {
        MatrixType::F16 => GgmlType::F16,
        MatrixType::Bf16 => GgmlType::Bf16,
        MatrixType::Q8_0 => GgmlType::Q8_0,
    };
    let tensors = gguf::build(&source, &arguments.output, matrices)?;
    let bytes = fs::metadata(&arguments.output)
        .with_context(|| format!("reading {}", arguments.output.display()))?
        .len();
    println!(
        "wrote {} tensors in {} to {}, {}",
        tensors,
        matrices.name(),
        arguments.output.display(),
        ByteSize(bytes)
    );
    Ok(())
}
