use std::{
    fs,
    io::{self, BufRead, BufWriter, IsTerminal, Write},
    path::Path,
};

use anyhow::{Context, Result, anyhow, bail};
use clap::{ArgMatches, Args, ValueEnum};
use singe_model::{
    LoadOptions, Source,
    processor::{
        audio::Audio,
        image::Image,
        text::TextTokenizer,
        video::{Video, VideoDecoder},
    },
    task::{
        self, Task,
        embedder::{self, EmbeddingInput},
    },
};
use singe_server::{
    api::embedding::{Embedding, EmbeddingList, EmbeddingUsage, EmbeddingVector},
    config::{DataTypeChoice, MediaConfig, parse_device},
    fetch::{MediaFetcher, MediaKind},
};
use tokio::runtime::Runtime;
use tracing_subscriber::EnvFilter;

use crate::arguments::{LoadArguments, QuantizeChoice, TypeChoice, VideoDecoderChoice};

#[derive(Args)]
pub struct EmbedArguments {
    /// A model directory or a Hugging Face repository the local cache holds.
    model: String,
    /// Texts to embed.
    /// `-` reads one text per line from standard input.
    texts: Vec<String>,
    /// An image file or `http(s)` URL to embed.
    /// Repeat it for more.
    #[arg(long = "image")]
    images: Vec<String>,
    /// A video file, a directory of frame images, or an `http(s)` URL to embed.
    /// Repeat it for more.
    #[arg(long = "video")]
    videos: Vec<String>,
    /// An audio file or `http(s)` URL to embed.
    /// Repeat it for more.
    #[arg(long = "audio")]
    audios: Vec<String>,
    /// How the vectors are written.
    #[arg(long, value_enum, default_value_t)]
    format: OutputFormat,
    /// Keeps the first this many dimensions of each vector, normalized again.
    #[arg(long)]
    dimensions: Option<usize>,
    #[command(flatten)]
    load: LoadArguments,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    /// One JSON array per input, one per line.
    #[default]
    Jsonl,
    /// The list `/v1/embeddings` returns.
    Json,
    /// One `[N, D]` `float32` array in `.npy` format.
    Npy,
    /// `N · D` little-endian `f32`s.
    F32,
}

#[derive(Clone, Copy)]
enum InputKind {
    Text,
    Image,
    Video,
    Audio,
}

pub fn embed(arguments: &EmbedArguments, matches: &ArgMatches) -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    if matches!(arguments.format, OutputFormat::Npy | OutputFormat::F32)
        && io::stdout().is_terminal()
    {
        bail!(
            "--format npy and --format f32 write binary, which a terminal does not show; redirect standard output"
        );
    }

    if arguments.dimensions == Some(0) {
        bail!("--dimensions 0 keeps no dimensions");
    }

    let mut ordered = Vec::new();
    let ids = [
        ("texts", InputKind::Text),
        ("images", InputKind::Image),
        ("videos", InputKind::Video),
        ("audios", InputKind::Audio),
    ];
    for (id, kind) in ids {
        if let (Some(indices), Some(values)) =
            (matches.indices_of(id), matches.get_many::<String>(id))
        {
            ordered.extend(
                indices
                    .zip(values)
                    .map(|(index, value)| (index, kind, value.clone())),
            );
        }
    }

    ordered.sort_by_key(|&(index, ..)| index);
    if ordered.is_empty() {
        bail!("nothing to embed: give texts, --image, --video, or --audio");
    }

    let source = Source::find(&arguments.model)?;
    let task = match &arguments.load.task {
        Some(task) => Task::from_id(task)?,
        None => Task::default_for(&source)?,
    };
    let device = parse_device(arguments.load.device.as_deref().unwrap_or("cuda"))?;
    let data_type = arguments
        .load
        .data_type
        .map_or(DataTypeChoice::Auto, TypeChoice::choice)
        .resolve(&source)?;
    let options = LoadOptions {
        quantize: arguments.load.quantize.map(QuantizeChoice::quantize),
        experts: arguments.load.experts.unwrap_or_default(),
        ..LoadOptions::new(device, data_type)
    };
    let pipeline = task::load(task, &source, options)?;
    let embedder = pipeline.embedder().ok_or_else(|| {
        anyhow!(
            "task {} embeds nothing; embedding takes sentence-similarity, zero-shot-image-classification, or zero-shot-audio-classification",
            task.id()
        )
    })?;
    let decoder = arguments
        .load
        .video_decoder
        .map_or(VideoDecoder::Auto, VideoDecoderChoice::decoder);

    let mut fetcher = None;
    let mut inputs = Vec::with_capacity(ordered.len());
    for (_, kind, value) in ordered {
        let decoding = || format!("failed to decode {value}");
        match kind {
            InputKind::Text if value == "-" => {
                for line in io::stdin().lock().lines() {
                    let line = line.context("failed to read standard input")?;
                    if !line.is_empty() {
                        inputs.push(EmbeddingInput::Text(line));
                    }
                }
            }
            InputKind::Text => inputs.push(EmbeddingInput::Text(value)),
            InputKind::Image => {
                let bytes = read(&mut fetcher, &value, MediaKind::Image)?;
                let image = Image::decode(&bytes).with_context(decoding)?;
                inputs.push(EmbeddingInput::Image(image));
            }
            InputKind::Video if Path::new(&value).is_dir() => {
                inputs.push(EmbeddingInput::Video(Video::open(&value)?));
            }
            InputKind::Video => {
                let bytes = read(&mut fetcher, &value, MediaKind::Video)?;
                let (video, _) =
                    Video::decode(&bytes, embedder.video_frames(), decoder, embedder.device())
                        .with_context(decoding)?;
                inputs.push(EmbeddingInput::Video(video));
            }
            InputKind::Audio => {
                let bytes = read(&mut fetcher, &value, MediaKind::Audio)?;
                let audio = Audio::decode(&bytes).with_context(decoding)?;
                inputs.push(EmbeddingInput::Audio(audio));
            }
        }
    }

    if inputs.is_empty() {
        bail!("standard input held no texts");
    }

    let vectors = embedder
        .embed(&inputs)?
        .into_iter()
        .map(|vector| embedder::truncated(vector, arguments.dimensions))
        .collect::<Vec<_>>();
    let mut output = BufWriter::new(io::stdout().lock());
    match arguments.format {
        OutputFormat::Jsonl => {
            for vector in &vectors {
                serde_json::to_writer(&mut output, vector)?;
                output.write_all(b"\n")?;
            }
        }
        OutputFormat::Json => {
            let tokens = text_tokens(&source, &inputs);
            let list = EmbeddingList {
                object: "list",
                data: vectors
                    .into_iter()
                    .enumerate()
                    .map(|(index, vector)| Embedding {
                        object: "embedding",
                        index,
                        embedding: EmbeddingVector::Float(vector),
                    })
                    .collect(),
                model: arguments.model.clone(),
                usage: EmbeddingUsage {
                    prompt_tokens: tokens,
                    total_tokens: tokens,
                },
            };
            serde_json::to_writer(&mut output, &list)?;
            output.write_all(b"\n")?;
        }
        OutputFormat::Npy => {
            let width = width(&vectors)?;
            output.write_all(&npy_header(vectors.len(), width))?;
            write_floats(&mut output, &vectors)?;
        }
        OutputFormat::F32 => {
            width(&vectors)?;
            write_floats(&mut output, &vectors)?;
        }
    }

    output.flush()?;
    Ok(())
}

fn read(
    fetcher: &mut Option<(Runtime, MediaFetcher)>,
    value: &str,
    kind: MediaKind,
) -> Result<Vec<u8>> {
    if !(value.starts_with("http://") || value.starts_with("https://")) {
        return fs::read(value).with_context(|| format!("failed to read {value}"));
    }

    let (runtime, fetcher) = if let Some(fetcher) = fetcher {
        fetcher
    } else {
        // The user runs the command, so a URL may name their own network.
        let policy = MediaConfig {
            allow_private_addresses: true,
            ..MediaConfig::default()
        };
        let created = MediaFetcher::new(policy).map_err(|error| anyhow!(error.message))?;
        fetcher.insert((Runtime::new()?, created))
    };
    runtime
        .block_on(fetcher.fetch(value, kind))
        .map_err(|error| anyhow!("failed to fetch {value}: {}", error.message))
}

fn text_tokens(source: &Source, inputs: &[EmbeddingInput]) -> usize {
    let Ok(tokenizer) = TextTokenizer::load(source) else {
        return 0;
    };
    inputs
        .iter()
        .filter_map(|input| match input {
            EmbeddingInput::Text(text) => {
                tokenizer.encode(text, true).ok().map(|tokens| tokens.len())
            }
            _ => None,
        })
        .sum()
}

fn width(vectors: &[Vec<f32>]) -> Result<usize> {
    let width = vectors.first().map_or(0, Vec::len);
    if vectors.iter().any(|vector| vector.len() != width) {
        bail!("vectors of different widths, which one array cannot hold");
    }
    Ok(width)
}

fn npy_header(rows: usize, width: usize) -> Vec<u8> {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {width}), }}");
    // NumPy's format 1.0 pads the magic, version, length, and header to a multiple of 64 bytes, ending in a newline.
    let unpadded = 10 + header.len() + 1;
    header.push_str(&" ".repeat(unpadded.next_multiple_of(64) - unpadded));
    header.push('\n');
    let length = u16::try_from(header.len()).unwrap_or(u16::MAX);
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes
}

fn write_floats(output: &mut impl Write, vectors: &[Vec<f32>]) -> Result<()> {
    for value in vectors.iter().flatten() {
        output.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
