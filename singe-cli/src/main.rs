//! `singe`: command-line tools for Singe models.

mod arguments;
mod embed;
mod export;
mod flashpack;
mod gguf;
mod inspect;
mod serve;

use std::process::ExitCode;

use anyhow::anyhow;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use singe::Device;

use crate::{
    embed::EmbedArguments, export::ExportArguments, flashpack::FlashpackCommand, gguf::GgufCommand,
    serve::ServeArguments,
};

/// The command-line tool of Singe.
#[derive(Parser)]
#[command(name = "singe", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve models over HTTP with OpenAI-compatible endpoints.
    ///
    /// Takes models from the command line, a config file, or both.
    Serve(Box<ServeArguments>),
    /// Compute embeddings of texts, images, videos, and audio files.
    ///
    /// Writes one vector per input to standard output, in the order the command line gives them.
    Embed(Box<EmbedArguments>),
    /// Export a model as a CUDA C++ program or an ONNX file.
    ///
    /// `--tune` keeps the fastest kernels measured on the local GPU.
    Export(Box<ExportArguments>),
    /// Show a model's format, task, and endpoints without loading its weights.
    ///
    /// Also describes export directories, ONNX files, and tuning records files.
    Inspect {
        /// A model directory, a GGUF file, a Hugging Face repository the local cache holds (`owner/name:QUANT` for one of its GGUF files), an export directory, an ONNX file, or a tuning records file.
        model: String,
        /// The GPU that a tuning records file is checked against.
        #[arg(long, default_value_t = 0)]
        device: i32,
    },
    /// List every task and the endpoints that serve it.
    Tasks,
    /// Work with the Flashpack format by FAL.
    #[command(subcommand)]
    Flashpack(FlashpackCommand),
    /// Convert models to GGUF files.
    #[command(subcommand)]
    Gguf(GgufCommand),
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let result = match cli.command {
        Command::Serve(arguments) => serve::serve(*arguments),
        Command::Embed(arguments) => matches
            .subcommand_matches("embed")
            .ok_or_else(|| anyhow!("embed's arguments are missing"))
            .and_then(|matches| embed::embed(&arguments, matches)),
        Command::Export(arguments) => export::export(&arguments),
        Command::Inspect { model, device } => inspect::inspect(&model, Device::Cuda(device)),
        Command::Tasks => {
            inspect::tasks();
            Ok(())
        }
        Command::Flashpack(command) => command.run(),
        Command::Gguf(command) => command.run(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
