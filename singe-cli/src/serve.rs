//! `singe serve`: serves models over HTTP with `singe-server`, from the command line or a config file.

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Args;
use singe_model::{function::DimensionRange, source::Split, tune::TuneConfig};
use singe_server::{
    config::{ModelConfig, ServerConfig},
    server,
};
use tokio::runtime::Runtime;
use tracing_subscriber::EnvFilter;

use crate::{
    arguments::{LoadArguments, QuantizeChoice, SplitChoice},
    export::{TuneArguments, named_ranges, named_shapes, parse_dim, parse_input, parse_range},
};

#[derive(Args)]
pub struct ServeArguments {
    /// Models to serve: each a directory, a GGUF file, or a cached Hugging Face repository, with `:QUANT` to pick a repository's GGUF file such as `owner/name:Q4_K_M`, as `MODEL` or `NAME=MODEL`.
    models: Vec<String>,
    /// Exported programs to serve, each a `singe export --target cuda` directory, as `DIR` or `NAME=DIR`.
    #[arg(long = "program")]
    programs: Vec<String>,
    /// ONNX files to serve through Singe, as `FILE` or `NAME=FILE`.
    #[arg(long = "file")]
    files: Vec<String>,
    /// A TOML file of the server's settings and models, which the other options override and add to.
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    host: Option<String>,
    #[arg(long)]
    port: Option<u16>,
    /// Keys a request must carry one of, as `Authorization: Bearer KEY`.
    #[arg(long = "api-key", env = "SINGE_API_KEY", value_delimiter = ',')]
    api_keys: Vec<String>,
    /// Origins browsers may call from, or `*` for any.
    #[arg(long = "allowed-origin", value_delimiter = ',')]
    allowed_origins: Vec<String>,
    /// The largest request body, in bytes.
    #[arg(long)]
    max_body_size: Option<usize>,
    /// Seconds running requests may finish after a signal to stop.
    #[arg(long)]
    shutdown_grace: Option<u64>,
    /// Domains media URLs may name, each with its subdomains.
    /// Without any, every domain is allowed.
    #[arg(long = "allowed-media-domain", value_delimiter = ',')]
    allowed_media_domains: Vec<String>,
    /// Lets media URLs reach loopback, private, and link-local addresses.
    #[arg(long)]
    allow_private_media_addresses: bool,
    /// A directory whose files `file://` media URLs may name.
    #[arg(long)]
    allowed_local_media_path: Option<PathBuf>,
    /// The largest media file a request may name, in bytes.
    #[arg(long)]
    max_media_size: Option<usize>,
    #[command(flatten)]
    model: ModelArguments,
}

#[derive(Args)]
struct ModelArguments {
    #[command(flatten)]
    load: LoadArguments,
    /// Runs eager steps rather than compiled ones.
    #[arg(long)]
    eager: bool,
    #[arg(long)]
    max_model_len: Option<usize>,
    #[arg(long)]
    max_num_seqs: Option<usize>,
    #[arg(long)]
    cache_tokens: Option<usize>,
    #[arg(long)]
    gpu_memory_utilization: Option<f64>,
    /// How a text generation model splits over the devices `--device` lists.
    #[arg(long, value_enum)]
    split: Option<SplitChoice>,
    /// The copies of a text generation model that serve requests, each on its own share of the devices `--device` lists, in order.
    #[arg(long)]
    data_parallel_size: Option<usize>,
    #[arg(long)]
    max_queued_requests: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    /// A Silero VAD v5 snapshot, such as `onnx-community/silero-vad`, that a speech recognizer's realtime sessions find turns with.
    #[arg(long)]
    voice_activity: Option<String>,
    /// The snapshot whose tokenizer or image processor and config a program or an ONNX file's task reads.
    #[arg(long)]
    processor: Option<String>,
    /// An ONNX file's named dimension, as `sequence_length=128,512`: a step per combination, which requests pad up to.
    #[arg(long = "dim", value_parser = parse_dim)]
    dims: Vec<(String, Vec<i64>)>,
    /// An ONNX file's named dimension that follows each request's size, as `height=224..1344` or `height=224..`; the file imports at the least size.
    #[arg(long = "range", value_parser = parse_range)]
    ranges: Vec<(String, DimensionRange)>,
    /// Fixes every axis of an ONNX file's input.
    #[arg(long = "input", value_parser = parse_input)]
    inputs: Vec<(String, Vec<i64>)>,
    #[command(flatten)]
    tune: TuneArguments,
}

#[derive(Clone, Copy)]
enum ModelKind {
    Snapshot,
    Program,
    Onnx,
}

impl ModelArguments {
    fn config(&self, argument: &str, kind: ModelKind) -> Result<ModelConfig> {
        let (name, model) = match argument.split_once('=') {
            Some((name, model)) => (Some(name.to_owned()), model),
            None => (None, argument),
        };
        let mut config = match kind {
            ModelKind::Snapshot => ModelConfig::new(model),
            ModelKind::Program => ModelConfig::program(PathBuf::from(model)),
            ModelKind::Onnx => ModelConfig::file(PathBuf::from(model)),
        };
        config.name = name;
        config.task.clone_from(&self.load.task);
        if let Some(device) = &self.load.device {
            config.device.clone_from(device);
        }

        if let Some(queued) = self.max_queued_requests {
            config.max_queued_requests = queued;
        }

        config.voice_activity.clone_from(&self.voice_activity);

        match kind {
            ModelKind::Snapshot => {
                if let Some(data_type) = self.load.data_type {
                    config.data_type = data_type.choice();
                }

                config.quantize = self.load.quantize.map(QuantizeChoice::quantize);
                config.experts = self.load.experts.unwrap_or_default();
                config.split = self.split.map_or_else(Split::default, SplitChoice::split);
                if let Some(copies) = self.data_parallel_size {
                    config.data_parallel_size = copies;
                }

                config.eager = self.eager;
                config.max_model_len = self.max_model_len;
                config.max_num_seqs = self.max_num_seqs;
                config.cache_tokens = self.cache_tokens;
                if let Some(utilization) = self.gpu_memory_utilization {
                    config.gpu_memory_utilization = utilization;
                }

                config.seed = self.seed;
                // Tuning inputs are for files, and the snapshot models beside them tune on a fixed prompt.
                config.tune = TuneConfig {
                    inputs: None,
                    ..self.tune.config()
                };
            }
            ModelKind::Program => {
                config.processor.clone_from(&self.processor);
                config.max_model_len = self.max_model_len;
                config.max_num_seqs = self.max_num_seqs;
                config.seed = self.seed;
            }
            ModelKind::Onnx => {
                config.processor.clone_from(&self.processor);
                config.dims = named_shapes("--dim", &self.dims)?;
                config.ranges = named_ranges(&self.ranges)?;
                config.inputs = named_shapes("--input", &self.inputs)?;
                config.tune = self.tune.config();
            }
        }
        Ok(config)
    }

    fn has_snapshot_options(&self) -> bool {
        self.load.data_type.is_some()
            || self.load.quantize.is_some()
            || self.load.experts.is_some()
            || self.split.is_some()
            || self.data_parallel_size.is_some()
            || self.eager
            || self.cache_tokens.is_some()
            || self.gpu_memory_utilization.is_some()
    }

    const fn has_generation_options(&self) -> bool {
        self.max_model_len.is_some() || self.max_num_seqs.is_some() || self.seed.is_some()
    }
}

pub fn serve(arguments: ServeArguments) -> Result<()> {
    // A tuning report is logged at debug, so `--tune-report` raises tuning's level.
    let filter = if arguments.model.tune.tune_report {
        "info,singe_model::tune=debug"
    } else {
        "info"
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(filter)),
        )
        .init();
    let mut config = match &arguments.config {
        Some(path) => ServerConfig::read(path)?,
        None => ServerConfig::default(),
    };
    if let Some(host) = arguments.host {
        config.host = host;
    }

    if let Some(port) = arguments.port {
        config.port = port;
    }

    config.api_keys.extend(arguments.api_keys);
    config.allowed_origins.extend(arguments.allowed_origins);
    if let Some(size) = arguments.max_body_size {
        config.max_body_size = size;
    }

    if let Some(grace) = arguments.shutdown_grace {
        config.shutdown_grace_seconds = grace;
    }

    let media = &mut config.media;
    media
        .allowed_domains
        .extend(arguments.allowed_media_domains);
    media.allow_private_addresses |= arguments.allow_private_media_addresses;
    if let Some(path) = arguments.allowed_local_media_path {
        media.allowed_local_path = Some(path);
    }

    if let Some(size) = arguments.max_media_size {
        media.max_size = size;
    }

    if let Some(choice) = arguments.model.load.video_decoder {
        media.video_decoder = choice.decoder();
    }

    let model = &arguments.model;
    if arguments.files.is_empty()
        && (!model.dims.is_empty()
            || !model.ranges.is_empty()
            || !model.inputs.is_empty()
            || model.tune.tune_inputs.is_some())
    {
        bail!("--dim, --range, --input, and --tune-inputs apply to --file models");
    }

    if arguments.files.is_empty()
        && arguments.models.is_empty()
        && (model.tune.tune || model.tune.tune_records.is_some())
    {
        bail!("--tune and --tune-records apply to --file and --model models");
    }

    if model.tune.save_tune_records.is_some() && arguments.files.len() + arguments.models.len() > 1
    {
        bail!(
            "--save-tune-records with more than one --file or --model model, each of which would write the file"
        );
    }

    if arguments.programs.is_empty() && arguments.files.is_empty() && model.processor.is_some() {
        bail!("--processor applies to --program and --file models");
    }

    if arguments.models.is_empty() && model.has_snapshot_options() {
        bail!(
            "--type, --eager, --cache-tokens, and --gpu-memory-utilization apply to snapshot models"
        );
    }

    if arguments.models.is_empty()
        && arguments.programs.is_empty()
        && model.has_generation_options()
    {
        bail!(
            "--seed, --max-model-len, and --max-num-seqs apply to snapshot models and exported generators"
        );
    }

    let sources = [
        (&arguments.models, ModelKind::Snapshot),
        (&arguments.programs, ModelKind::Program),
        (&arguments.files, ModelKind::Onnx),
    ];
    for (models, kind) in sources {
        for model in models {
            config.models.push(arguments.model.config(model, kind)?);
        }
    }

    Runtime::new()?.block_on(server::serve(config))?;
    Ok(())
}
