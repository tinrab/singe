//! Exported programs checked against the references: a case's snapshot exported as CUDA C++ programs with nothing of Singe, built with `nvcc` as their manifests say, run on the case's inputs written to files, and what they give compared with the reference's outputs.
//! A generation loop reads a prompt's tokens, one about an image the image as a PPM file and the question's text, a transcriber's loop a clip's samples and its prompt's tokens, and an autoencoder's two runners pixels and then latents.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Deserialize as _;
use serde_json::{Value, json};
use singe::{
    backend::cuda::{
        clear_cache,
        export::compiled::{
            build_written_loop, build_written_runner, device_multiprocessors, program_target,
        },
    },
    generation::{Decoder, GenerationOptions, generate_batch},
};
use singe_model::{
    Source,
    export::cuda::{ExportOptions, WeightsFile, export},
    function::generator::ProgramDecoder,
    processor::{audio::Audio, image::Image, text::TextTokenizer},
    task::Task,
};

#[cfg(feature = "model_whisper")]
use singe_model::model::audio::whisper::{self, WhisperTask};

use crate::support::{Case, DEVICE, compare, media};

/// The tokens a sequence of an exported generation loop holds, more than any case's prompt and generated tokens.
const CAPACITY: i64 = 64;

const IMAGE_CAPACITY: i64 = 512;

/// Exports `snapshot` to `directory` for `case`'s task, builds what runs it, and runs it on each of the case's inputs, returning whether every output matched the reference's and what each comparison found.
pub fn run(case: &Case, snapshot: &Path, directory: &Path) -> Result<(bool, Vec<String>)> {
    let architecture = program_target(DEVICE).context("a GPU and nvcc to build the program for")?;
    let mut options = ExportOptions::new(architecture);
    options.multiprocessors = device_multiprocessors(DEVICE);
    options.data_type = Some(case.data_type);
    options.weights = WeightsFile::Written;
    let task = match case.task.as_str() {
        "text-generation" => {
            options.capacity = CAPACITY;
            Task::TextGeneration
        }
        "image-text-to-text" => {
            options.capacity = IMAGE_CAPACITY;
            Task::ImageTextToText
        }
        "automatic-speech-recognition" => Task::AutomaticSpeechRecognition,
        "image-to-image" => Task::ImageToImage,
        other => bail!("no exported check for {other}"),
    };
    if directory.exists() {
        fs::remove_dir_all(directory)?;
    }
    fs::create_dir_all(directory)?;
    let inputs = case
        .inputs
        .iter()
        .map(|input| media(input.clone()))
        .collect::<Vec<_>>();
    if task == Task::ImageToImage {
        let side = inputs
            .first()
            .and_then(Value::as_str)
            .map(|path| Image::open(Path::new(path)))
            .transpose()?
            .context("an autoencoder's input is an image")?
            .width;
        options.image_size = i64::from(side);
    }
    let name = snapshot
        .to_str()
        .context("a snapshot path that is not UTF-8")?;
    export(name, task, directory, &options)?;
    // The program runs in a process of its own, which needs the memory the export left cached.
    clear_cache(DEVICE)?;
    let source = Source::open(snapshot)?;

    let mut matched = true;
    let mut details = Vec::new();
    for (index, (input, want)) in inputs.iter().zip(&case.expected).enumerate() {
        let got = match task {
            Task::TextGeneration => generate(&source, directory, input, &case.parameters)?,
            Task::ImageTextToText => answer(directory, input, &case.parameters, index)?,
            Task::AutomaticSpeechRecognition => {
                transcribe(&source, directory, input, &case.parameters, index)?
            }
            _ => reconstruct(directory, input, index)?,
        };
        let (same, detail) = compare::outputs(&case.task, want, &got);
        matched &= same;
        details.push(detail);
        if task == Task::TextGeneration {
            for got in decode(&source, directory, input, &case.parameters)? {
                let (same, detail) = compare::outputs(&case.task, want, &got);
                matched &= same;
                details.push(format!("decoder: {detail}"));
            }
        }
    }
    Ok((matched, details))
}

fn decode(
    source: &Source,
    directory: &Path,
    input: &Value,
    parameters: &Value,
) -> Result<Vec<Value>> {
    let mut decoder = ProgramDecoder::open(directory, None, DEVICE)?;
    let prompt = input.as_str().context("a generation's input is a prompt")?;
    let prompt = TextTokenizer::load(source)?.encode(prompt, false)?;
    let options = GenerationOptions {
        max_new_tokens: max_new_tokens(parameters, 24)?,
        stop_tokens: source.stop_tokens()?,
        ..GenerationOptions::default()
    };
    // One more prompt than rows, so the last joins in a row another sequence released.
    let prompts = vec![prompt.as_slice(); decoder.sequences() + 1];
    let sequences = generate_batch(
        &mut decoder,
        &prompts,
        &options,
        None,
        |_, _, _| Ok(()),
        |_, _| Ok(()),
    )?;
    Ok(sequences
        .into_iter()
        .map(|tokens| json!({ "generated_token_ids": tokens }))
        .collect())
}

/// The tokens the generation loop gives after `input`, a prompt encoded without special tokens, as the reference encodes it, since an exported loop's tokenizer may only decode.
fn generate(source: &Source, directory: &Path, input: &Value, parameters: &Value) -> Result<Value> {
    let program = build_written_loop(directory)?;
    let prompt = input.as_str().context("a generation's input is a prompt")?;
    let prompt = TextTokenizer::load(source)?
        .encode(prompt, false)?
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let new = max_new_tokens(parameters, 24)?.to_string();
    let tokens = ids(Command::new(program)
        .args(["--ids", "--tokens", &new, &prompt])
        .current_dir(directory))?;
    Ok(json!({ "generated_token_ids": tokens }))
}

fn answer(directory: &Path, input: &Value, parameters: &Value, index: usize) -> Result<Value> {
    let program = build_written_loop(directory)?;
    let parts = input[0]["content"]
        .as_array()
        .context("a question about an image is a message of parts")?;
    let part = |kind: &str| {
        parts
            .iter()
            .find(|part| part["type"] == kind)
            .and_then(|part| part[kind].as_str())
            .with_context(|| format!("a question about an image has a {kind} part"))
    };
    let image = Image::open(Path::new(part("image")?))?;
    let mut ppm = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
    ppm.extend_from_slice(&image.pixels);
    let path = input_file(directory, index, "image");
    fs::write(&path, ppm).with_context(|| format!("write {}", path.display()))?;
    let new = max_new_tokens(parameters, 24)?.to_string();
    let tokens = ids(Command::new(program)
        .arg("--ids")
        .arg("--image")
        .arg(&path)
        .args([new.as_str(), part("text")?])
        .current_dir(directory))?;
    Ok(json!({ "generated_token_ids": tokens }))
}

/// The text the transcriber's loop gives for `input`, a clip of 16 kHz samples, after Whisper's prompt for an English transcription.
#[cfg(feature = "model_whisper")]
fn transcribe(
    source: &Source,
    directory: &Path,
    input: &Value,
    parameters: &Value,
    index: usize,
) -> Result<Value> {
    let program = build_written_loop(directory)?;
    let tokenizer = TextTokenizer::load(source)?;
    let clip = Audio::open(Path::new(
        input
            .as_str()
            .context("a transcription's input is a clip")?,
    ))?;
    ensure!(clip.rate == 16_000, "a clip of other than 16 kHz");
    let samples = input_file(directory, index, "samples");
    write_values(&samples, &clip.samples, f32::to_le_bytes)?;
    let prompt = whisper::prompt(&tokenizer, "en", WhisperTask::Transcribe)?
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let new = max_new_tokens(parameters, 128)?.to_string();
    let tokens = ids(Command::new(program)
        .args(["--ids", "--tokens", &new])
        .arg(&samples)
        .arg(prompt)
        .current_dir(directory))?;
    let text = tokenizer.decode(&tokens, true)?.trim().to_owned();
    Ok(json!({ "text": text }))
}

#[cfg(not(feature = "model_whisper"))]
fn transcribe(
    _source: &Source,
    _directory: &Path,
    _input: &Value,
    _parameters: &Value,
    _index: usize,
) -> Result<Value> {
    bail!("an exported transcriber's check in a build without the `model_whisper` feature")
}

/// `input`, an image, through the autoencoder's encoder and then its decoder, in [-1, 1] as the pipeline scales it.
fn reconstruct(directory: &Path, input: &Value, index: usize) -> Result<Value> {
    let image = Image::open(Path::new(
        input
            .as_str()
            .context("an autoencoder's input is an image")?,
    ))?;
    let (width, height) = (
        usize::try_from(image.width)?,
        usize::try_from(image.height)?,
    );
    // Pixels from height-width-channel bytes to channel-height-width values in [-1, 1].
    let mut pixels = vec![0.0_f32; 3 * height * width];
    for (at, &byte) in image.pixels.iter().enumerate() {
        let (position, channel) = (at / 3, at % 3);
        pixels[channel * height * width + position] = f32::from(byte) * (2.0 / 255.0) - 1.0;
    }
    let file = |name: &str| input_file(directory, index, name);
    write_values(&file("pixels"), &pixels, f32::to_le_bytes)?;
    for (part, from, to) in [
        ("encoder", "pixels", "latents"),
        ("decoder", "latents", "output"),
    ] {
        let runner = build_written_runner(directory, part)?;
        let status = Command::new(runner)
            .arg(file(from))
            .arg(file(to))
            .current_dir(directory)
            .status()
            .with_context(|| format!("run the exported {part}"))?;
        ensure!(status.success(), "the exported {part} exited with {status}");
    }
    let values = floats(&fs::read(file("output"))?);
    ensure!(
        values.len() == pixels.len(),
        "the decoder gave another image size"
    );
    // Values in [-1, 1] back to bytes, as the pipeline rounds them.
    let bytes = (0..height * width * 3)
        .map(|at| {
            let (position, channel) = (at / 3, at % 3);
            let value = values[channel * height * width + position];
            (((value + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect();
    let output = Image {
        width: image.width,
        height: image.height,
        pixels: bytes,
    };
    Ok(serde_json::to_value(&output)?)
}

/// The token ids a generation loop printed with `--ids`, one a line.
fn ids(command: &mut Command) -> Result<Vec<i64>> {
    let output = command
        .output()
        .context("run the exported generation loop")?;
    ensure!(
        output.status.success(),
        "the exported generation loop exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)?
        .lines()
        .map(|line| Ok(line.trim().parse::<i64>()?))
        .collect()
}

fn input_file(directory: &Path, index: usize, name: &str) -> PathBuf {
    directory.join(format!("input-{index}-{name}.bin"))
}

fn write_values<T: Copy, const N: usize>(
    path: &Path,
    values: &[T],
    bytes: fn(T) -> [u8; N],
) -> Result<()> {
    let written = values
        .iter()
        .flat_map(|&value| bytes(value))
        .collect::<Vec<_>>();
    fs::write(path, written).with_context(|| format!("write {}", path.display()))
}

/// Little-endian `F32` values.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect()
}

fn max_new_tokens(parameters: &Value, default: usize) -> Result<usize> {
    match &parameters["max_new_tokens"] {
        Value::Null => Ok(default),
        tokens => Ok(usize::deserialize(tokens)?),
    }
}
