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

use crate::{
    embed::EmbedArguments, export::ExportArguments, flashpack::FlashpackCommand, gguf::GgufCommand,
    serve::ServeArguments,
};

/// Command-line tools for Singe models.
#[derive(Parser)]
#[command(name = "singe", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serves models over HTTP, from the command line or a config file.
    Serve(Box<ServeArguments>),
    /// Writes a model's vectors of texts, images, videos, and audio to standard output, in the order the command line gives them.
    Embed(Box<EmbedArguments>),
    /// Writes a model as a CUDA C++ program, autotuned with `--tune`, or a snapshot as an ONNX file.
    Export(Box<ExportArguments>),
    /// Describes what a model would serve, without loading its weights, or what a tuning records file holds.
    Inspect {
        /// A model directory, a GGUF file, a Hugging Face repository the local cache holds (`owner/name:QUANT` for one of its GGUF files), an export directory, an ONNX file, or a tuning records file.
        model: String,
    },
    /// Lists every task and the endpoints that serve it.
    Tasks,
    /// Writes models with flashpack weights.
    #[command(subcommand)]
    Flashpack(FlashpackCommand),
    /// Writes models as GGUF files.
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
        Command::Inspect { model } => inspect::inspect(&model),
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
