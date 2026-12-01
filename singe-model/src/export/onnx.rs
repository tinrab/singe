//! Writes a model as an ONNX file for one task, `model.onnx`, at ONNX's opset 28, with the inputs, outputs, and dynamic axes `optimum-onnx` gives the task, so that code written for `optimum`'s exports runs Singe's. The export holds the model alone; as with `optimum`, the caller copies the tokenizer's or processor's files beside it.
//! A model builds on [`Device::Meta`] with no example input, so exporting runs no kernel and needs no GPU.

use std::{collections::HashSet, fs, path::Path};

use singe::{
    DataType, Device, Error as SingeError, Result as SingeResult, Shape, Tensor,
    graph::{Graph, GraphInputSpec, GraphProgram, capture},
    nn::{Layer, Model, ModelState, TokenBatch},
    onnx::{WeightPlacement, export_file},
    shape::spatial::{Spatial2d, Spatial2dI64},
    value::ValueSpec,
};

use crate::{
    error::{Error, Result},
    export::image_size,
    head::{
        AudioClassifier, ContrastiveEncoder, CtcInput, CtcRecognizer, DepthEstimator, Head,
        ImageClassifier, ImageEncoder, ImageSegmenter, MaskedLm, ObjectDetector, QuestionAnswerer,
        SegmenterLayout, SentenceEmbedder, SequenceClassifier, TextEncoder, TokenClassifier,
        VideoClassifier, VideoEncoder, ZeroShotAudioClassifier,
    },
    model,
    processor::image::{ImagePreprocessor, Resize},
    source::{LoadOptions, Source},
    task::{Task, vision::video_classification},
};

/// The batch and sequence length a model builds with, as `optimum`'s dummy inputs have them; each is a dynamic axis of the export.
const BATCH: i64 = 2;

const SEQUENCE: i64 = 16;

const PAIRED_BATCH: i64 = 3;

/// The samples of a clip a waveform model builds with.
const SAMPLES: i64 = 16_000;

/// The log-mel frames of a clip a spectrogram model builds with, which a subsampling by eight leaves eight rows of.
const FRAMES: i64 = 64;

/// The settings of an ONNX export.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// The type of the weights and of floating inputs, `F32` by default.
    pub data_type: DataType,
    /// Where the weights go: by default in `model.onnx` up to 1.5 GiB of them, and in `model.onnx_data` beside it above.
    pub weights: WeightPlacement,
    /// The shape of the model's main input when the export reads that shape alone, every axis fixed: `[batch, sequence]` for text, `[batch, 3, height, width]` for images, `[batch, samples]` for waveforms, and `[batch, frames, mels]` for spectrograms.
    /// The export then runs only at that shape, and its caller resizes or crops inputs to it.
    /// `None`, the default, keeps the batch and the length or image axes dynamic.
    pub input_shape: Option<Vec<i64>>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            data_type: DataType::F32,
            weights: WeightPlacement::Automatic,
            input_shape: None,
        }
    }
}

impl ExportOptions {
    const fn load(&self) -> LoadOptions {
        LoadOptions {
            join_projections: false,
            ..LoadOptions::new(Device::Cpu, self.data_type)
        }
    }
}

/// Writes `program`, reading `state`, as `model.onnx` under `directory`, with its weights in `model.onnx_data` when `weights` places them there.
///
/// # Errors
///
/// Returns an error if the directory or the file cannot be written.
pub fn write(
    program: &GraphProgram,
    state: &ModelState,
    directory: &Path,
    weights: WeightPlacement,
) -> Result<()> {
    fs::create_dir_all(directory).map_err(Error::io(directory))?;
    export_file(
        program,
        state.snapshot(),
        &directory.join("model.onnx"),
        weights,
    )?;
    Ok(())
}

/// Returns `source`'s program for `task`, with named inputs, outputs, and dynamic axes, and the state it reads, which [`write`] writes as an ONNX file.
///
/// Text models read `input_ids`, `attention_mask`, and `token_type_ids` when the model reads token types, each `[batch_size, sequence_length]` of `I64`.
/// Vision models read `pixel_values`, `[batch_size, 3, H, W]` at the size the processor gives every image, or with `height` and `width` axes when the processor keeps each image's aspect ratio; waveform models read `input_values`, `[batch_size, sequence_length]`, and spectrogram classifiers `input_values`, `[batch_size, frames, mels]`.
/// Contrastive models read texts as `input_ids` and `attention_mask`, `[text_batch_size, sequence_length]`, beside `pixel_values`, `[image_batch_size, 3, H, W]`, or CLAP's `input_features`, `[audio_batch_size, 1, frames, mels]`, and video models read `pixel_values`, `[batch_size, num_frames, 3, H, W]`, with the frames an axis only for a model that reads any number of them.
/// Outputs are named as `optimum`'s `_TASK_TO_COMMON_OUTPUTS` names them: `logits` for classifiers, taggers, fill-mask, segmentation, audio classification, and CTC, `last_hidden_state` for feature extraction, with `pooler_output` beside it for an image or video encoder that pools, `start_logits` and `end_logits` for question answering, `logits` and `pred_boxes` for detection, `predicted_depth` for depth, `token_embeddings` and `sentence_embedding` for a `sentence-transformers` model, and, as `CLIPModel` and `ClapModel` name them, `logits_per_image` or `logits_per_audio`, `logits_per_text`, `text_embeds`, and `image_embeds` or `audio_embeds` for a contrastive model.
///
/// # Errors
///
/// Returns an error if exporting does not support `task`, if the model does not load for `task` or does not build on metadata, or if ONNX has no operator for one of the model's operations.
pub fn program(
    source: &Source,
    task: Task,
    options: &ExportOptions,
) -> Result<(GraphProgram, ModelState)> {
    let load = options.load();
    let data_type = options.data_type;
    match task {
        Task::FeatureExtraction => {
            let model: TextEncoder = model::load(source, load)?;
            text(
                options,
                &model,
                &[("last_hidden_state", OutputGranularity::PerToken)],
                forward,
            )
        }
        Task::TextClassification | Task::TextRanking | Task::ZeroShotClassification => {
            let model: SequenceClassifier = model::load(source, load)?;
            text(
                options,
                model.get_model()?,
                &[("logits", OutputGranularity::PerSequence)],
                forward,
            )
        }
        Task::TokenClassification => {
            let model: TokenClassifier = model::load(source, load)?;
            text(
                options,
                model.get_model()?,
                &[("logits", OutputGranularity::PerToken)],
                forward,
            )
        }
        Task::FillMask => {
            let model: MaskedLm = model::load(source, load)?;
            text(
                options,
                model.get_model()?,
                &[("logits", OutputGranularity::PerToken)],
                forward,
            )
        }
        Task::QuestionAnswering => {
            let model: QuestionAnswerer = model::load(source, load)?;
            text(
                options,
                model.get_model()?,
                &[
                    ("start_logits", OutputGranularity::PerToken),
                    ("end_logits", OutputGranularity::PerToken),
                ],
                |layer, batch, state| {
                    let scores = layer.forward(batch, state)?;
                    Ok(vec![scores.select(2, 0)?, scores.select(2, 1)?])
                },
            )
        }
        Task::SentenceSimilarity => {
            let model = SentenceEmbedder::load(source, load)?;
            let model = model.get_model()?;
            // An encoder that pools itself, as a contrastive model's text tower does, has no states per token to export.
            if !model.layer().has_pooling() {
                return text(
                    options,
                    model,
                    &[("sentence_embedding", OutputGranularity::PerSequence)],
                    |layer, batch, state| Ok(vec![layer.forward(batch, state)?]),
                );
            }

            text(
                options,
                model,
                &[
                    ("token_embeddings", OutputGranularity::PerToken),
                    ("sentence_embedding", OutputGranularity::PerSequence),
                ],
                |layer, batch, state| Ok(layer.embeddings(batch, state)?.to_vec()),
            )
        }
        Task::ImageClassification => {
            let ImageClassifier(classifier) = model::load(source, load)?;
            image(
                source,
                classifier.get_model()?,
                options,
                &["logits"],
                forward,
            )
        }
        Task::ImageFeatureExtraction => {
            let model: ImageEncoder = model::load(source, load)?;
            // `pooler_output` is what `pool=True` returns, as `optimum` exports it beside the hidden states.
            image(
                source,
                &model,
                options,
                &["last_hidden_state", "pooler_output"],
                |layer, pixels, state| {
                    let hidden = layer.forward(pixels, state)?;
                    let pooled = layer.pooled(&hidden, state)?;
                    Ok(vec![hidden, pooled])
                },
            )
        }
        Task::ImageSegmentation => {
            let model: ImageSegmenter = model::load(source, load)?;
            match model.layout() {
                SegmenterLayout::Semantic => {
                    image(source, model.get_model()?, options, &["logits"], forward)
                }
                SegmenterLayout::Universal { stride } => {
                    let scores = model.config().label_count()? + 1;
                    image(
                        source,
                        model.get_model()?,
                        options,
                        &["class_queries_logits", "masks_queries_logits"],
                        |layer, pixels, state| {
                            let output = layer.forward(pixels, state)?;
                            let (height, width) =
                                (pixels.dimension(2)? / stride, pixels.dimension(3)? / stride);
                            let masks = output
                                .narrow_with(2, scores, height.clone() * width.clone())?
                                .reshape_with(&[
                                    output.dimension(0)?,
                                    output.dimension(1)?,
                                    height,
                                    width,
                                ])?;
                            Ok(vec![output.narrow(2, 0, scores)?, masks])
                        },
                    )
                }
            }
        }
        Task::DepthEstimation => {
            let model: DepthEstimator = model::load(source, load)?;
            image(
                source,
                model.get_model()?,
                options,
                &["predicted_depth"],
                forward,
            )
        }
        Task::ObjectDetection => {
            let model: ObjectDetector = model::load(source, load)?;
            // Each query's scores, then its box.
            let scores = i64::try_from(model.scoring().columns(model.config().labels().len()))
                .map_err(|_| SingeError::out_of_range("detection scores"))?;
            image(
                source,
                model.get_model()?,
                options,
                &["logits", "pred_boxes"],
                |layer, pixels, state| {
                    let detections = layer.forward(pixels, state)?;
                    Ok(vec![
                        detections.narrow(2, 0, scores)?,
                        detections.narrow(2, scores, 4)?,
                    ])
                },
            )
        }
        Task::AudioClassification => {
            let model: AudioClassifier = model::load(source, load)?;
            let [frames, mels] = [model.features.frames, model.features.mels]
                .map(|count| i64::try_from(count).map_err(|_| SingeError::out_of_range("mels")));
            let spec = input_spec(
                options,
                data_type,
                &[BATCH, frames?, mels?],
                &[(0, "batch_size")],
            )?;
            single(
                model.classifier.get_model()?,
                "input_values",
                spec,
                &["logits"],
            )
        }
        Task::AutomaticSpeechRecognition => {
            if model::default_head(source)? != Head::Ctc {
                return Err(Error::unsupported(
                    "exporting a speech recognizer that generates text as onnx",
                ));
            }

            let model: CtcRecognizer = model::load(source, load)?;
            if let CtcInput::LogMel(front_end) = model.input() {
                // `transformers`' Parakeet reads `input_features`, `[B, frames, mels]`, which the layers read as `[B, mels, frames]`.
                let mels = front_end.options().mels;
                let spec = input_spec(
                    options,
                    data_type,
                    &[BATCH, FRAMES, mels],
                    &[(0, "batch_size"), (1, "sequence_length")],
                )?;
                let graph = build(
                    model.get_model()?,
                    vec![("input_features", spec)],
                    &["logits"],
                    |layer, tensors, state| forward(layer, &tensors[0].transpose(1, 2)?, state),
                )?;
                let state = model.get_model()?.state();
                return Ok((state.program(&graph)?, state.clone()));
            }

            let spec = input_spec(
                options,
                data_type,
                &[BATCH, SAMPLES],
                &[(0, "batch_size"), (1, "sequence_length")],
            )?;
            single(model.get_model()?, "input_values", spec, &["logits"])
        }
        Task::VideoFeatureExtraction => {
            let model: VideoEncoder = model::load(source, load)?;
            let spec = clip_spec(source, options, model.frames())?;
            let graph = build(
                model.model(),
                vec![("pixel_values", spec)],
                &["last_hidden_state", "pooler_output"],
                |layer, tensors, state| {
                    let hidden = layer.forward(&tensors[0], state)?;
                    let pooled = layer.pooled(&hidden, state)?;
                    Ok(vec![hidden, pooled])
                },
            )?;
            let state = model.model().state();
            Ok((state.program(&graph)?, state.clone()))
        }
        Task::VideoClassification => {
            let VideoClassifier(classifier) = model::load(source, load)?;
            let spec = clip_spec(
                source,
                options,
                Some(video_classification::frame_count(source)?),
            )?;
            let model = classifier.get_model()?;
            let graph = build(
                model,
                vec![("pixel_values", spec)],
                &["logits"],
                |layer, tensors, state| forward(layer, &tensors[0], state),
            )?;
            Ok((model.state().program(&graph)?, model.state().clone()))
        }
        Task::ZeroShotImageClassification => {
            let model: ContrastiveEncoder = model::load(source, load)?;
            // The images trace at another batch than the texts, so the export's check does not take a shape that follows one batch for one that ignores the other.
            contrastive(
                options,
                &model,
                (
                    "pixel_values",
                    pixel_spec(source, options, &[(PAIRED_BATCH, Some("image_batch_size"))])?,
                ),
                &[
                    "logits_per_image",
                    "logits_per_text",
                    "text_embeds",
                    "image_embeds",
                ],
            )
        }
        Task::ZeroShotAudioClassification => {
            let model: ZeroShotAudioClassifier = model::load(source, load)?;
            let spectrogram = model.spectrogram;
            // A clip is cut or repeated to a fixed length, whose frames are centered on every hop.
            let [frames, mels] =
                [spectrogram.samples / spectrogram.hop + 1, spectrogram.mels].map(|count| {
                    i64::try_from(count).map_err(|_| SingeError::out_of_range("spectrogram"))
                });
            let spec = input_spec(
                options,
                data_type,
                &[PAIRED_BATCH, 1, frames?, mels?],
                &[(0, "audio_batch_size")],
            )?;
            contrastive(
                options,
                &model.encoder,
                ("input_features", spec),
                &[
                    "logits_per_audio",
                    "logits_per_text",
                    "text_embeds",
                    "audio_embeds",
                ],
            )
        }
        other => Err(Error::unsupported(format!(
            "exporting task {} as onnx",
            other.id()
        ))),
    }
}

fn forward<I, L: Layer<I> + ?Sized>(
    layer: &L,
    input: &I,
    state: &ModelState,
) -> SingeResult<Vec<Tensor>> {
    Ok(vec![layer.forward(input, state)?])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputGranularity {
    PerToken,
    PerSequence,
}

/// Builds `model` on metadata over the named `inputs`, with `results` giving its outputs, named `outputs`, from the input tensors.
fn build<L>(
    model: &Model<L>,
    inputs: Vec<(&str, GraphInputSpec)>,
    outputs: &[&str],
    results: impl FnOnce(&L, &[Tensor], &ModelState) -> SingeResult<Vec<Tensor>>,
) -> Result<Graph> {
    let state = model.state().to(Device::Meta, None)?;
    let graph = Graph::build(inputs, state.capture_bindings()?, |tensors| {
        results(model.layer(), tensors, &state)
    })?;
    Ok(graph.with_output_names(outputs.iter().copied())?)
}

/// A text model over `input_ids`, `attention_mask`, and `token_type_ids`, which it leaves out when the model never reads it, as `optimum` does for `DistilBERT` and `RoBERTa`.
///
/// The mask may mark real tokens anywhere in a row: each row's real tokens move to its start before the model runs, and the outputs marked [`OutputGranularity::PerToken`] move back to the positions the caller sent.
fn text<L: Layer<TokenBatch>>(
    options: &ExportOptions,
    model: &Model<L>,
    outputs: &[(&str, OutputGranularity)],
    results: impl Fn(&L, &TokenBatch, &ModelState) -> SingeResult<Vec<Tensor>>,
) -> Result<(GraphProgram, ModelState)> {
    let output_names = outputs.iter().map(|&(name, _)| name).collect::<Vec<_>>();
    let graph = |names: &[&str]| -> Result<Graph> {
        let inputs = names
            .iter()
            .map(|&name| {
                let spec = input_spec(
                    options,
                    DataType::I64,
                    &[BATCH, SEQUENCE],
                    &[(0, "batch_size"), (1, "sequence_length")],
                )?;
                Ok((name, spec))
            })
            .collect::<Result<Vec<_>>>()?;
        build(model, inputs, &output_names, |layer, tensors, state| {
            let [tokens, mask, types @ ..] = tensors else {
                return Err(SingeError::missing_input("token batch"));
            };
            // A model that reads no token types gets the ids in their place, which nothing reads.
            let types = types.first().unwrap_or(tokens);
            let (batch, placement) =
                TokenBatch::from_mask(tokens, types, &mask.cast(DataType::Bool)?)?;
            results(layer, &batch, state)?
                .iter()
                .zip(outputs)
                .map(|(result, &(_, values))| match values {
                    OutputGranularity::PerToken => placement.restore(result),
                    OutputGranularity::PerSequence => Ok(result.clone()),
                })
                .collect()
        })
    };
    let mut built = graph(&["input_ids", "attention_mask", "token_type_ids"])?;
    if !reads(&built, "token_type_ids") {
        built = graph(&["input_ids", "attention_mask"])?;
    }
    Ok((model.state().program(&built)?, model.state().clone()))
}

/// An input of `data_type` and `shape` whose `axes` are dynamic, or of [`ExportOptions::input_shape`] with every axis fixed when that is set.
fn input_spec(
    options: &ExportOptions,
    data_type: DataType,
    shape: &[i64],
    axes: &[(usize, &str)],
) -> Result<GraphInputSpec> {
    if let Some(fixed) = &options.input_shape {
        if fixed.len() != shape.len() {
            return Err(Error::unsupported(format!(
                "an input shape of {} axes for an input of {}",
                fixed.len(),
                shape.len()
            )));
        }

        return Ok(GraphInputSpec::new(ValueSpec::new(
            data_type,
            Shape::create(fixed.clone())?,
        )));
    }

    axes.iter().try_fold(
        GraphInputSpec::new(ValueSpec::new(data_type, Shape::create(shape.to_vec())?)),
        |spec, &(axis, name)| Ok(spec.with_dimension(axis, name, Some(1), None)?),
    )
}

/// Whether any operation or output of `graph` reads its input `name`.
fn reads(graph: &Graph, name: &str) -> bool {
    let mut live = graph
        .output_values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    for operation in graph.operations().iter().rev() {
        if operation.result_values().any(|value| live.contains(&value)) {
            live.extend(operation.inputs().iter().copied());
        }
    }
    graph
        .input_values()
        .any(|(value, input)| input == name && live.contains(&value))
}

/// An image model over `pixel_values`, `[batch_size, 3, H, W]`, at the size `source`'s processor gives every image.
fn image<L: Layer>(
    source: &Source,
    model: &Model<L>,
    options: &ExportOptions,
    outputs: &[&str],
    results: impl FnOnce(&L, &Tensor, &ModelState) -> SingeResult<Vec<Tensor>>,
) -> Result<(GraphProgram, ModelState)> {
    let spec = pixel_spec(source, options, &[(BATCH, Some("batch_size"))])?;
    let graph = build(
        model,
        vec![("pixel_values", spec)],
        outputs,
        |layer, tensors, state| results(layer, &tensors[0], state),
    )?;
    Ok((model.state().program(&graph)?, model.state().clone()))
}

fn clip_spec(
    source: &Source,
    options: &ExportOptions,
    frames: Option<usize>,
) -> Result<GraphInputSpec> {
    let (frames, axis) = match frames {
        Some(frames) => (frames, None),
        None => (
            video_classification::frame_count(source)?,
            Some("num_frames"),
        ),
    };
    let frames = i64::try_from(frames).map_err(|_| SingeError::out_of_range("frames"))?;
    pixel_spec(
        source,
        options,
        &[(BATCH, Some("batch_size")), (frames, axis)],
    )
}

fn pixel_spec(
    source: &Source,
    options: &ExportOptions,
    leading: &[(i64, Option<&str>)],
) -> Result<GraphInputSpec> {
    let processor = ImagePreprocessor::load(source)?;
    let (size, is_resized) = match image_size(&processor) {
        Ok(size) => (size, false),
        Err(_) => (nominal_size(processor.resize)?, true),
    };
    let mut shape = leading.iter().map(|&(size, _)| size).collect::<Vec<_>>();
    let mut axes = leading
        .iter()
        .enumerate()
        .filter_map(|(axis, &(_, name))| Some((axis, name?)))
        .collect::<Vec<_>>();
    if is_resized {
        axes.extend([(shape.len() + 1, "height"), (shape.len() + 2, "width")]);
    }

    shape.extend([3, size.height, size.width]);
    input_spec(options, options.data_type, &shape, &axes)
}

fn contrastive(
    options: &ExportOptions,
    model: &ContrastiveEncoder,
    input: (&str, GraphInputSpec),
    outputs: &[&str],
) -> Result<(GraphProgram, ModelState)> {
    if options.input_shape.is_some() {
        return Err(Error::unsupported(
            "a fixed input shape for a model of texts and another input",
        ));
    }

    let tokens = || {
        input_spec(
            options,
            DataType::I64,
            &[BATCH, SEQUENCE],
            &[(0, "text_batch_size"), (1, "sequence_length")],
        )
    };
    let state = model.inputs().state();
    let meta = state.to(Device::Meta, None)?;
    let graph = Graph::build(
        vec![
            ("input_ids", tokens()?),
            ("attention_mask", tokens()?),
            input,
        ],
        meta.capture_bindings()?,
        |tensors| {
            let [tokens, mask, input] = tensors else {
                return Err(SingeError::missing_input("texts and another input"));
            };
            // Every text is one segment, as a contrastive model's processor gives it.
            let types = tokens.mul(&capture::scalar(tokens.device(), 0_i64)?)?;
            let (batch, _) = TokenBatch::from_mask(tokens, &types, &mask.cast(DataType::Bool)?)?;
            Ok(model.outputs(input, &batch, &meta)?.to_vec())
        },
    )?
    .with_output_names(outputs.iter().copied())?;
    Ok((state.program(&graph)?, state.clone()))
}

/// The size a model whose processor keeps each image's aspect ratio builds at, which its `height` and `width` axes vary from: the square of the shorter side it resizes to.
fn nominal_size(resize: Option<Resize>) -> Result<Spatial2dI64> {
    let round = |side: i64, multiple: i64| side / multiple * multiple;
    match resize {
        Some(
            Resize::ShortestEdge(side)
            | Resize::Longest(side)
            | Resize::LongestEven { edge: side, .. }
            | Resize::LongestMultiple { edge: side, .. },
        ) => Ok(Spatial2d::square(side)),
        Some(Resize::Bounded {
            shortest, multiple, ..
        }) => Ok(Spatial2d::square(round(shortest, multiple.max(1)))),
        Some(
            Resize::Fitted { height, width, .. }
            | Resize::Thumbnail { height, width }
            | Resize::Exact { height, width },
        ) => Ok(Spatial2d::new(height, width)),
        Some(Resize::Patches { patch, max_patches }) => Ok(Spatial2d::square(
            (max_patches as f64).sqrt() as i64 * patch,
        )),
        None => Err(Error::unsupported(
            "exporting an image model whose processor does not resize",
        )),
    }
}

/// A model of one input, `name`, whose forward gives its one output.
fn single<L: Layer>(
    model: &Model<L>,
    name: &str,
    spec: GraphInputSpec,
    outputs: &[&str],
) -> Result<(GraphProgram, ModelState)> {
    let graph = build(
        model,
        vec![(name, spec)],
        outputs,
        |layer, tensors, state| forward(layer, &tensors[0], state),
    )?;
    Ok((model.state().program(&graph)?, model.state().clone()))
}
