//! Writes a model as CUDA C++ programs for one task, with what runs them with nothing of Singe: a generation loop for a task that generates, and a runner for one that maps inputs to outputs.

#[cfg(feature = "onnx")]
pub mod file;
mod tokenizer;

use std::{collections::HashMap, env, path::Path, process};

use serde_json::{Map, Value};
use singe::{
    DataType, Device, Error as SingeError, Shape, Tensor,
    backend::cuda::{
        export::{CudaExport, Decoding, GpuArchitecture, Library, compiled::CompiledProgram},
        tuning::TuningRecordSet,
    },
    generation::{DecoderStepGraph, GenerationOptions},
    graph::Graph,
    nn::{Layer, Model, TensorGroup, TokenBatch},
    tensor::SamplingOptions,
};

pub use self::tokenizer::{PromptTemplate, loop_tokenizer};
use crate::{
    error::{Error, Result},
    export::{Compared, compare, compare_choices, image_size, matched_lines},
    head::{
        Autoencoder, CapturedStep, CausalLm, ImageEncoder, ImageTextToText, LoopLimits,
        LoopStepSet, MaskedLm, QuestionAnswerer, SentenceEmbedder, SequenceClassifier,
        SpeechToText, TextEncoder, TokenClassifier,
    },
    model,
    processor::{
        chat::{ChatTemplate, Content, Message, Part},
        image::ImagePreprocessor,
        text::TextTokenizer,
    },
    source::{LoadOptions, Source},
    task::Task,
    tune::TuneConfig,
};

/// The settings of an export: the target and libraries, the type of the weights, and the sizes its programs fix.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub architecture: GpuArchitecture,
    /// The multiprocessors of the GPU the programs are for, which decide how their kernels split work.
    pub multiprocessors: Option<u32>,
    pub libraries: Vec<Library>,
    pub data_type: DataType,
    /// The device the model loads on, which runs its captures eagerly.
    pub device: Device,
    /// The tokens a generating model's sequence holds, prompt included, 1024 by default.
    pub capacity: i64,
    /// The rows of a generating model's prompt step, beside its one-token step, 64 by default.
    pub prompt_rows: usize,
    /// The sequences a generating model's loop runs at once, one per row, 1 by default.
    pub rows: usize,
    /// How a generating model chooses each token, or the most likely one for `None`; the exported loop takes the seed when it runs.
    pub sampling: Option<SamplingOptions>,
    /// The seconds of audio a speech model's encode step reads, 30 by default.
    pub audio_seconds: i64,
    /// The tokens a text encoder's sequence holds, 128 by default.
    pub sequence_length: i64,
    /// The side of a square image an autoencoder reads, 256 by default.
    pub image_size: i64,
    /// The most patches of an image a vision-language model's encode step reads, which exporting a model with an encode step, such as Qwen3.5, needs.
    pub image_patches: Option<i64>,
    /// Whether generated kernels merge neighbouring operations, as they do by default.
    pub fusion: bool,
    /// Whether a program of one step gets functions that read and replace each state tensor.
    pub state_functions: bool,
    pub weights: WeightsFile,
    /// Tunes the programs' choices on the local GPU, or reads records that did, with each step's captured inputs; `None` takes the lowering's own choices.
    pub tuning: Option<TuneConfig>,
    /// Builds each program and runs each step that kept its output on the inputs it was captured on, comparing what it gives with what Singe computed.
    pub check: bool,
}

impl ExportOptions {
    #[must_use]
    pub fn new(architecture: GpuArchitecture) -> Self {
        Self {
            architecture,
            multiprocessors: None,
            libraries: Library::ALL.to_vec(),
            data_type: DataType::Bf16,
            device: Device::Cuda(0),
            capacity: 1024,
            prompt_rows: 64,
            rows: 1,
            sampling: None,
            audio_seconds: 30,
            sequence_length: 128,
            image_size: 256,
            image_patches: None,
            fusion: true,
            state_functions: false,
            weights: WeightsFile::Omitted,
            tuning: None,
            check: false,
        }
    }

    fn export(&self) -> CudaExport {
        CudaExport::new(self.architecture)
            .with_multiprocessors(self.multiprocessors)
            .with_libraries(self.libraries.clone())
            .with_fusion(self.fusion)
            .with_state_functions(self.state_functions)
    }

    const fn load(&self) -> LoadOptions {
        LoadOptions {
            join_projections: false,
            ..LoadOptions::new(self.device, self.data_type)
        }
    }

    fn limits(&self, source: &Source) -> LoopLimits {
        LoopLimits {
            capacity: self.capacity,
            prompt_rows: self.prompt_rows,
            rows: self.rows,
            audio_seconds: self.audio_seconds,
            image_patches: self.image_patches,
            prompt: check_prompt(source),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightsFile {
    Written,
    #[default]
    Omitted,
}

/// What kind of program an export wrote, and the files that run it, each of which `model.json` or its own manifest says how to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    /// `model_generate`, a generation loop over a program set.
    Generator,
    /// `model_run`, which maps input files to output files.
    Runner,
    /// `encoder_run` and `decoder_run`, an autoencoder's halves.
    Autoencoder,
}

/// What an export wrote, the records it read or measured, and what checking its steps found.
#[derive(Debug)]
pub struct Exported {
    /// Which entry points the programs have.
    pub kind: ExportKind,
    /// The records the programs were exported with, when tuned.
    pub records: Option<TuningRecordSet>,
    /// What checking each step against Singe found, one line per output.
    pub checks: Vec<String>,
}

/// A program an export writes under `prefix`, with how its loop decodes when it has one.
struct Program {
    prefix: &'static str,
    steps: Vec<Step>,
    decoding: Option<Decoding>,
}

impl Program {
    fn single(prefix: &'static str, step: Step) -> Self {
        Self {
            prefix,
            steps: vec![step],
            decoding: None,
        }
    }

    /// Writes this program under its prefix in `directory`, with its weights when `weights` is [`WeightsFile::Written`], and when `check` asks, builds it elsewhere and compares what each step gives on its captured inputs with what Singe computed.
    fn write(
        self,
        export: CudaExport,
        directory: &Path,
        weights: WeightsFile,
        check: bool,
    ) -> Result<Vec<Compared>> {
        let scratch = || {
            env::temp_dir().join(format!(
                "singe-export-check-{}-{}",
                process::id(),
                self.prefix
            ))
        };
        let compiled = match (self.decoding, self.steps.as_slice()) {
            (None, [step]) => {
                let program = export.export(&step.graph)?;
                if weights == WeightsFile::Written {
                    program.write_to(directory, self.prefix)?;
                } else {
                    program.write_code_to(directory, self.prefix)?;
                }
                check
                    .then(|| CompiledProgram::create_in(&program, scratch()))
                    .transpose()?
            }
            (decoding, steps) => {
                let export = match decoding {
                    Some(decoding) => export.with_decoding(decoding),
                    None => export,
                };
                let named = steps
                    .iter()
                    .map(|step| (step.name, &step.graph))
                    .collect::<Vec<_>>();
                let set = export.export_steps(&named)?;
                if weights == WeightsFile::Written {
                    set.write_to(directory, self.prefix)?;
                } else {
                    set.write_code_to(directory, self.prefix)?;
                }
                check
                    .then(|| CompiledProgram::create_set_in(&set, scratch()))
                    .transpose()?
            }
        };
        let Some(compiled) = compiled else {
            return Ok(Vec::new());
        };

        let mut comparisons = Vec::new();
        for step in &self.steps {
            let Some(expected) = &step.output else {
                continue;
            };
            let interface = compiled
                .steps()
                .iter()
                .find(|interface| interface.name == step.name)
                .ok_or_else(|| {
                    Error::invalid(format!("a program without the step {}", step.name))
                })?;
            let operands = interface
                .inputs
                .iter()
                .map(|value| {
                    step.inputs.get(&value.graph_name).cloned().ok_or_else(|| {
                        Error::invalid(format!("no captured input {}", value.graph_name))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            // Each step runs on a new instance, whose caches start empty, as they did when the step was captured.
            let outputs = compiled.instance()?.run_step(step.name, &operands, 1)?;
            let [output] = outputs.as_slice() else {
                return Err(Error::invalid(format!(
                    "step {} of {} outputs, where its capture kept one",
                    step.name,
                    outputs.len()
                )));
            };
            let label = if step.name.is_empty() {
                self.prefix
            } else {
                step.name
            };
            comparisons.push(match &step.scoring {
                Some(scoring) => compare_choices(label, expected, output, &scoring.output)?,
                None => compare(label, expected, output)?,
            });
        }
        Ok(comparisons)
    }
}

/// A step of a program: its graph, the inputs it was captured on, and the output it gave, when the capture kept it.
struct Step {
    name: &'static str,
    graph: Graph,
    inputs: HashMap<String, Tensor>,
    output: Option<Tensor>,
    /// A choosing step's twin that returns its logits, which tuning measures in its place and checking judges a different choice by.
    scoring: Option<DecoderStepGraph>,
}

impl Step {
    fn decoder(name: &'static str, step: DecoderStepGraph) -> Self {
        Self {
            name,
            graph: step.graph,
            inputs: step.inputs,
            output: Some(step.output),
            scoring: step.scoring.map(|scoring| *scoring),
        }
    }

    /// A generation loop's encode step, whose output stays in the caches it writes, so checking skips it.
    fn encode(step: CapturedStep) -> Self {
        Self {
            name: "encode",
            graph: step.graph,
            inputs: step.inputs,
            output: None,
            scoring: None,
        }
    }

    /// A program's one step.
    fn single(graph: Graph, inputs: HashMap<String, Tensor>, output: Tensor) -> Self {
        Self {
            name: "",
            graph,
            inputs,
            output: Some(output),
            scoring: None,
        }
    }
}

/// Writes `source`'s programs for `task` to `directory`, tuned when `options` asks, and returns what it wrote.
///
/// # Errors
///
/// Returns an error if exporting does not support `task`, if the model does not load for `task`, if an image encoder's processor keeps the aspect ratio, if the chat template drops the user's text, if tuning or writing the programs fails, or if a checked step differs from Singe.
pub fn export(
    source: &Source,
    task: Task,
    directory: impl AsRef<Path>,
    options: &ExportOptions,
) -> Result<Exported> {
    let directory = directory.as_ref();
    let (kind, programs) = programs(source, task, options)?;
    let records = options
        .tuning
        .as_ref()
        .map(|tuning| {
            tuning.get_program_records(
                options.architecture,
                options.device,
                options.export().lowering_policy(),
                directory,
                || {
                    Ok(programs
                        .iter()
                        .flat_map(|program| &program.steps)
                        .map(|step| {
                            step.scoring
                                .as_ref()
                                .map_or((&step.graph, &step.inputs), |scoring| {
                                    (&scoring.graph, &scoring.inputs)
                                })
                        })
                        .map(|(graph, inputs)| (graph.clone(), inputs.clone()))
                        .collect())
                },
            )
        })
        .transpose()?;
    let mut comparisons = Vec::new();
    for program in programs {
        let mut export = options.export();
        if let Some(records) = &records {
            export = export.with_tuning_records(records.clone());
        }

        comparisons.extend(program.write(export, directory, options.weights, options.check)?);
    }

    Ok(Exported {
        kind,
        records,
        checks: matched_lines(comparisons)?,
    })
}

/// Loads `source` for `task` and captures the programs its export writes.
fn programs(
    source: &Source,
    task: Task,
    options: &ExportOptions,
) -> Result<(ExportKind, Vec<Program>)> {
    let load = options.load();
    let loop_program = |steps, template| -> Result<(ExportKind, Vec<Program>)> {
        Ok((
            ExportKind::Generator,
            vec![generator(steps, source, template)?],
        ))
    };
    match task {
        Task::TextGeneration => {
            let model: Box<dyn CausalLm> = model::load(source, load)?;
            let steps = model.loop_steps(&options.limits(source), &choices(source, options)?)?;
            loop_program(steps, prompt_template(source, None)?)
        }
        Task::AutomaticSpeechRecognition => {
            let model: Box<dyn SpeechToText> = model::load(source, load)?;
            let steps = model.loop_steps(&options.limits(source), &choices(source, options)?)?;
            loop_program(steps, None)
        }
        Task::ImageTextToText => {
            let model: Box<dyn ImageTextToText> = model::load(source, load)?;
            let steps = model.loop_steps(&options.limits(source), &choices(source, options)?)?;
            // A prompt asks about the image, whose rows stand where the template's image token does.
            let template = prompt_template(source, Some(model.image_token()))?;
            loop_program(steps, template)
        }
        Task::FeatureExtraction => {
            let model: TextEncoder = model::load(source, load)?;
            token_runner(&model, options)
        }
        Task::TextClassification | Task::TextRanking | Task::ZeroShotClassification => {
            let model: SequenceClassifier = model::load(source, load)?;
            token_runner(model.get_model()?, options)
        }
        Task::TokenClassification => {
            let model: TokenClassifier = model::load(source, load)?;
            token_runner(model.get_model()?, options)
        }
        Task::QuestionAnswering => {
            let model: QuestionAnswerer = model::load(source, load)?;
            token_runner(model.get_model()?, options)
        }
        Task::FillMask => {
            let model: MaskedLm = model::load(source, load)?;
            token_runner(model.get_model()?, options)
        }
        Task::SentenceSimilarity => {
            let model = SentenceEmbedder::load(source, load)?;
            token_runner(model.get_model()?, options)
        }
        Task::ImageFeatureExtraction => {
            let model: ImageEncoder = model::load(source, load)?;
            let size = image_size(&ImagePreprocessor::load(source)?)?;
            let images = Tensor::zeroed_on(
                options.device,
                options.data_type,
                Shape::create([1, 3, size.height, size.width])?,
            )?;
            let (graph, output) = model.capture_graph("images", images.clone())?;
            Ok((
                ExportKind::Runner,
                vec![Program::single(
                    "model",
                    Step::single(
                        graph,
                        HashMap::from([("images".to_owned(), images)]),
                        output,
                    ),
                )],
            ))
        }
        Task::ImageToImage => Ok((ExportKind::Autoencoder, autoencoder(source, options)?)),
        other => Err(Error::unsupported(format!("exporting task {}", other.id()))),
    }
}

/// A prompt whose next token a model predicts with a margin, which a generation loop's steps are captured on.
const CHECK_PROMPT: &str =
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is";

/// Returns the tokens of `CHECK_PROMPT` in the source's tokenizer, or none when it has no tokenizer, and the steps read zeros.
fn check_prompt(source: &Source) -> Vec<i64> {
    TextTokenizer::load(source)
        .and_then(|tokenizer| tokenizer.encode(CHECK_PROMPT, false))
        .unwrap_or_default()
}

/// Returns what a generating model's steps choose and when its loop stops: the source's stop tokens, and the sampling `options` asks for.
fn choices(source: &Source, options: &ExportOptions) -> Result<GenerationOptions> {
    Ok(GenerationOptions {
        stop_tokens: source.stop_tokens()?,
        sampling: options.sampling,
        ..GenerationOptions::default()
    })
}

/// Returns the text a prompt goes between in the source's chat template, for a user turn of one prompt, read after an image when `image` names the image token, without thinking.
/// A source without a chat template gives `None`, and reads prompts as they are.
fn prompt_template(source: &Source, image: Option<i64>) -> Result<Option<PromptTemplate>> {
    const MARKER: &str = "\u{e000}";
    let Some(template) = ChatTemplate::load(source)? else {
        return Ok(None);
    };
    let content = match image {
        Some(_) => Content::Parts(vec![
            Part::Image {
                image: String::new(),
            },
            Part::Text {
                text: MARKER.to_owned(),
            },
        ]),
        None => Content::Text(MARKER.to_owned()),
    };
    let arguments = Map::from_iter([("enable_thinking".to_owned(), Value::Bool(false))]);
    let text = template.render(&[Message::new("user", content)], true, &arguments)?;
    let (before, after) = text
        .split_once(MARKER)
        .ok_or_else(|| Error::unsupported("a chat template that drops the user's text"))?;
    Ok(Some(PromptTemplate {
        before: before.to_owned(),
        after: after.to_owned(),
        placeholder: image,
    }))
}

fn generator(
    steps: LoopStepSet,
    source: &Source,
    template: Option<PromptTemplate>,
) -> Result<Program> {
    let decoding = Decoding {
        layout: steps.step.layout,
        stop_tokens: steps.generation.stop_tokens.clone(),
        tokenizer: loop_tokenizer(source, template)?,
    };
    let steps = steps
        .encode
        .map(Step::encode)
        .into_iter()
        .chain([Step::decoder("decode", steps.step)])
        .chain(steps.prompt.map(|prompt| Step::decoder("prompt", prompt)))
        .collect();
    Ok(Program {
        prefix: "model",
        steps,
        decoding: Some(decoding),
    })
}

/// Returns a batch of one sequence of `options.sequence_length` tokens, which a text encoder's program reads.
fn token_batch(options: &ExportOptions) -> Result<TokenBatch> {
    let tokens = vec![
        0;
        usize::try_from(options.sequence_length)
            .map_err(|_| SingeError::out_of_range("sequence length"))?
    ];
    Ok(TokenBatch::from_sequences(
        options.device,
        &[tokens.as_slice()],
    )?)
}

/// Captures an autoencoder's halves, each a program with its runner: `encoder` from images, and `decoder` from the latents it gives.
fn autoencoder(source: &Source, options: &ExportOptions) -> Result<Vec<Program>> {
    let model: Autoencoder = model::load(source, options.load())?;
    let size = options.image_size;
    let images = Tensor::zeroed_on(
        options.device,
        options.data_type,
        Shape::create([1, 3, size, size])?,
    )?;
    let latents = model.encode(&images)?;
    [
        ("encoder", model.encoder(), images),
        ("decoder", model.decoder(), latents),
    ]
    .into_iter()
    .map(|(prefix, half, input)| {
        let (graph, output) = half.capture_graph("input", input.clone())?;
        Ok(Program::single(
            prefix,
            Step::single(graph, HashMap::from([("input".to_owned(), input)]), output),
        ))
    })
    .collect()
}

/// Captures a program of `model`, over a batch of one sequence of `options.sequence_length` tokens, as an encoder's heads read it.
fn token_runner<L: Layer<TokenBatch>>(
    model: &Model<L>,
    options: &ExportOptions,
) -> Result<(ExportKind, Vec<Program>)> {
    let batch = token_batch(options)?;
    let (graph, output) = model.capture_group(&batch)?;
    let inputs = batch.named_tensors().into_iter().collect();
    Ok((
        ExportKind::Runner,
        vec![Program::single(
            "model",
            Step::single(graph, inputs, output),
        )],
    ))
}
