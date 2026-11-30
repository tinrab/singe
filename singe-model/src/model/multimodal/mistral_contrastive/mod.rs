mod transformers;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use singe::{
    DataType, Device, Error as SingeError, Result as SingeResult, Shape, Tensor,
    graph::capture,
    nn::{
        Activation, DenseAttentionInput, GatedMlp, Layer, LayerNorm, Linear, Model, ModelState,
        PreNormBlock, RmsNorm, RotaryAngles, RotaryLayout, SelfAttention, StateKey, TokenBatch,
    },
};

use crate::{
    assembly::{
        DecoderConfig, GroupedDecoder, PreNormEncoderBlock, PreNormEncoderConfig, causal,
        grouped_decoder, pre_norm_encoder_block,
    },
    error::Result,
    format::Loader,
    head::{
        Boxed, ContrastiveEncoder, HeadLoader, ImageEncoder, PooledLayer, TextEncoder, VideoEncoder,
    },
    model::ModelEntry,
    schema::Schema,
    source::Format,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MistralVisionConfig {
    pub width: i64,
    pub heads: i64,
    pub inner: i64,
    pub layers: i64,
    pub eps: f32,
    pub channels: i64,
    pub patch_size: i64,
    pub merge_size: i64,
    pub theta: f64,
    pub pre_norm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MistralTemporalConfig {
    pub heads: i64,
    pub inner: i64,
    pub layers: i64,
    pub eps: f32,
    pub theta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MistralContrastiveConfig {
    pub text: DecoderConfig,
    pub eos: i64,
    pub vision: MistralVisionConfig,
    pub temporal: Option<MistralTemporalConfig>,
    pub projection: i64,
    pub frames_per_clip: usize,
}

type VisionBlock = PreNormBlock<SelfAttention, GatedMlp, RmsNorm>;

const PAST_END: f64 = 1e9;

fn rotary_angles(
    device: Device,
    data_type: DataType,
    dimensions: [i64; 2],
    angles: &[f32],
    layout: RotaryLayout,
) -> SingeResult<RotaryAngles> {
    let literal = |values: Vec<f32>| {
        capture::literal(device, |device| {
            Tensor::from_vec(device, Shape::create(dimensions)?, values.clone())
        })?
        .cast(data_type)
    };
    RotaryAngles::create(
        &literal(angles.iter().map(|angle| angle.cos()).collect())?,
        &literal(angles.iter().map(|angle| angle.sin()).collect())?,
        layout,
    )
}

fn unit(vectors: &Tensor) -> SingeResult<Tensor> {
    let vectors = vectors.cast(DataType::F32)?;
    let norms = vectors
        .mul(&vectors)?
        .sum(&[-1], true)?
        .sqrt()?
        .clamp(1e-12, f32::MAX)?;
    vectors.div(&norms)
}

#[derive(Debug, Clone)]
struct VisionTower {
    config: MistralVisionConfig,
    patches: Linear,
    pre_norm: Option<RmsNorm>,
    blocks: Vec<VisionBlock>,
    merge_norm: RmsNorm,
    merger: Linear,
    pool_norm: RmsNorm,
    projection: Linear,
}

impl VisionTower {
    fn create(
        schema: &mut Schema<'_>,
        config: &MistralVisionConfig,
        projection: i64,
    ) -> SingeResult<Self> {
        let width = config.width;
        let patch_features = config.channels * config.patch_size * config.patch_size;
        let blocks = (0..config.layers)
            .map(|layer| {
                let mut schema = schema.scope(format!("blocks.{layer}"));
                let [query, key, value, output] = schema
                    .scope("attention")
                    .attention_projections(width, [false; 4])?;
                Ok(PreNormBlock::new(
                    schema.rms_norm("attention_norm", width, config.eps)?,
                    SelfAttention::create(query, key, value, output, config.heads, width)?,
                    schema.rms_norm("feed_forward_norm", width, config.eps)?,
                    schema.gated_mlp(
                        "feed_forward",
                        [width, config.inner, width],
                        Activation::Silu,
                        false,
                    )?,
                ))
            })
            .collect::<SingeResult<Vec<_>>>()?;
        let merged = width * config.merge_size * config.merge_size;
        Ok(Self {
            config: *config,
            patches: schema.linear("embeddings.patches", patch_features, width, false)?,
            pre_norm: config
                .pre_norm
                .then(|| schema.rms_norm("pre_norm", width, config.eps))
                .transpose()?,
            blocks,
            merge_norm: schema.rms_norm("merge_norm", width, config.eps)?,
            merger: schema.linear("merger", merged, width, false)?,
            pool_norm: schema.rms_norm("pool_norm", width, config.eps)?,
            projection: schema.linear("projection", width, projection, false)?,
        })
    }

    fn grid(&self, pixels: &Tensor) -> SingeResult<[i64; 4]> {
        let &[batch, _, height, width] = pixels.shape().dimensions() else {
            return Err(SingeError::invalid_argument("images, [B, 3, H, W]"));
        };
        let unit = self.config.patch_size * self.config.merge_size;
        if height % unit != 0 || width % unit != 0 {
            return Err(SingeError::invalid_argument(
                "an image whose sides are whole merged patches",
            ));
        }

        let patch = self.config.patch_size;
        Ok([batch, height / patch, width / patch, self.config.width])
    }

    fn angles(&self, hidden: &Tensor, rows: i64, columns: i64) -> SingeResult<RotaryAngles> {
        let head_dim = self.config.width / self.config.heads;
        let frequencies = (0..head_dim / 2)
            .map(|index| {
                1.0 / (self.config.theta as f32).powf((2 * index) as f32 / head_dim as f32)
            })
            .collect::<Vec<_>>();
        let (row_frequencies, column_frequencies): (Vec<_>, Vec<_>) =
            frequencies.chunks(2).map(|pair| (pair[0], pair[1])).unzip();
        let mut angles =
            Vec::with_capacity(usize::try_from(rows * columns * head_dim / 2).unwrap_or(0));
        for row in 0..rows {
            for column in 0..columns {
                angles.extend(
                    row_frequencies
                        .iter()
                        .map(|frequency| row as f32 * frequency),
                );
                angles.extend(
                    column_frequencies
                        .iter()
                        .map(|frequency| column as f32 * frequency),
                );
            }
        }

        rotary_angles(
            hidden.device(),
            hidden.data_type(),
            [rows * columns, head_dim / 2],
            &angles,
            RotaryLayout::Interleaved,
        )
    }

    fn merged(&self, pixels: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        let [batch, rows, columns, width] = self.grid(pixels)?;
        let config = &self.config;
        let (channels, patch, merge) = (config.channels, config.patch_size, config.merge_size);
        let mut hidden = pixels
            .reshape([batch, channels, rows, patch, columns, patch])?
            .permute(&[0, 2, 4, 1, 3, 5])?
            .reshape([batch, rows * columns, channels * patch * patch])?
            .apply(&self.patches, state)?;
        if let Some(norm) = &self.pre_norm {
            hidden = hidden.apply(norm, state)?;
        }

        let angles = self.angles(&hidden, rows, columns)?;
        for block in &self.blocks {
            hidden = block.forward(
                &DenseAttentionInput {
                    hidden: &hidden,
                    angles: Some(&angles),
                    key_lengths: None,
                    mask: None,
                },
                state,
            )?;
        }

        // Each block's features in `F.unfold`'s order: the feature, then the block's row, then its column.
        hidden
            .apply(&self.merge_norm, state)?
            .reshape([batch, rows / merge, merge, columns / merge, merge, width])?
            .permute(&[0, 1, 3, 5, 2, 4])?
            .reshape([
                batch,
                (rows / merge) * (columns / merge),
                width * merge * merge,
            ])?
            .apply(&self.merger, state)
    }

    fn pooled(&self, hidden: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        unit(
            &hidden
                .apply(&self.pool_norm, state)?
                .max_reduce(&[1], false)?
                .apply(&self.projection, state)?,
        )
    }
}

#[derive(Debug, Clone)]
struct TemporalEncoder {
    config: MistralTemporalConfig,
    width: i64,
    blocks: Vec<PreNormEncoderBlock>,
    norm: LayerNorm,
}

impl TemporalEncoder {
    fn create(
        schema: &mut Schema<'_>,
        config: &MistralTemporalConfig,
        width: i64,
    ) -> SingeResult<Self> {
        let spec = PreNormEncoderConfig {
            width,
            heads: config.heads,
            inner: config.inner,
            activation: Activation::GeluExact,
            eps: config.eps,
            projection_biases: [true; 4],
            causal: false,
            layer_scale: false,
        };
        Ok(Self {
            config: *config,
            width,
            blocks: (0..config.layers)
                .map(|layer| {
                    pre_norm_encoder_block(&mut schema.scope(format!("blocks.{layer}")), &spec)
                })
                .collect::<SingeResult<Vec<_>>>()?,
            norm: schema.layer_norm("norm", width, config.eps)?,
        })
    }

    fn angles(
        &self,
        hidden: &Tensor,
        [frames, rows, columns]: [i64; 3],
    ) -> SingeResult<RotaryAngles> {
        let half = self.width / self.config.heads / 2;
        let (row_count, column_count) = (half / 3, half / 3);
        let frame_count = half - row_count - column_count;
        let theta = self.config.theta as f32;
        let frequencies = |count: i64| {
            (0..count)
                .map(|index| theta.powf(-(index as f32) / count.max(1) as f32))
                .collect::<Vec<_>>()
        };
        let (frame_frequencies, row_frequencies, column_frequencies) = (
            frequencies(frame_count),
            frequencies(row_count),
            frequencies(column_count),
        );
        let mut angles =
            Vec::with_capacity(usize::try_from(frames * rows * columns * half).unwrap_or(0));
        for frame in 0..frames {
            for row in 0..rows {
                for column in 0..columns {
                    for (place, frequencies) in [
                        (frame, &frame_frequencies),
                        (row, &row_frequencies),
                        (column, &column_frequencies),
                    ] {
                        angles.extend(frequencies.iter().map(|frequency| place as f32 * frequency));
                    }
                }
            }
        }

        rotary_angles(
            hidden.device(),
            hidden.data_type(),
            [frames * rows * columns, half],
            &angles,
            RotaryLayout::HalfSplit,
        )
    }

    fn encode(
        &self,
        merged: &Tensor,
        [batch, frames, rows, columns]: [i64; 4],
        state: &ModelState,
    ) -> SingeResult<Tensor> {
        let mut hidden = merged.reshape([batch, frames * rows * columns, self.width])?;
        let angles = self.angles(&hidden, [frames, rows, columns])?;
        for block in &self.blocks {
            hidden = block.forward(
                &DenseAttentionInput {
                    hidden: &hidden,
                    angles: Some(&angles),
                    key_lengths: None,
                    mask: None,
                },
                state,
            )?;
        }
        hidden.apply(&self.norm, state)
    }
}

#[derive(Debug, Clone)]
struct TextTower {
    decoder: Arc<GroupedDecoder>,
    projection: Linear,
    eos: i64,
}

impl TextTower {
    fn create(schema: &mut Schema<'_>, config: &MistralContrastiveConfig) -> SingeResult<Self> {
        Ok(Self {
            decoder: Arc::new(grouped_decoder(schema, &config.text, causal())?),
            projection: schema.linear("projection", config.text.width, config.projection, false)?,
            eos: config.eos,
        })
    }
}

impl Layer<TokenBatch> for TextTower {
    fn forward(&self, input: &TokenBatch, state: &ModelState) -> SingeResult<Tensor> {
        let tokens = input.tokens();
        let device = tokens.device();
        let hidden = self.decoder.encode(tokens, &input.key_lengths()?, state)?;
        let positions = Tensor::range(device, 0, tokens.dimension(1)?)?
            .cast(DataType::F32)?
            .unsqueeze(0)?;
        let is_eos = tokens
            .equal(&capture::scalar(device, self.eos)?)?
            .cast(DataType::F32)?;
        // Each row's first end of sequence is the largest of the negated positions that hold one.
        // Other positions move past every position, so they never win.
        let first = positions
            .add(&is_eos.mul_scalar(-PAST_END)?.add_scalar(PAST_END)?)?
            .mul_scalar(-1.0)?
            .max_reduce(&[1], true)?
            .mul_scalar(-1.0)?;
        let selected = positions
            .equal(&first)?
            .cast(hidden.data_type())?
            .unsqueeze(2)?;
        unit(
            &hidden
                .mul(&selected)?
                .sum(&[1], false)?
                .apply(&self.projection, state)?,
        )
    }
}

#[derive(Debug, Clone)]
struct ImageLayers(VisionTower);

impl Layer for ImageLayers {
    fn forward(&self, input: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        self.0.merged(input, state)
    }
}

impl PooledLayer for ImageLayers {
    fn pooled(&self, hidden: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        self.0.pooled(hidden, state)
    }
}

#[derive(Debug, Clone)]
struct ImageVectors(VisionTower);

impl Layer for ImageVectors {
    fn forward(&self, input: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        self.0.pooled(&self.0.merged(input, state)?, state)
    }
}

#[derive(Debug, Clone)]
struct VideoLayers {
    vision: VisionTower,
    temporal: TemporalEncoder,
}

impl Layer for VideoLayers {
    fn forward(&self, input: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        let &[batch, frames, channels, height, width] = input.shape().dimensions() else {
            return Err(SingeError::invalid_argument("clips, [B, T, 3, H, W]"));
        };
        let pixels = input.reshape([batch * frames, channels, height, width])?;
        let [_, rows, columns, _] = self.vision.grid(&pixels)?;
        let merge = self.vision.config.merge_size;
        let merged = self.vision.merged(&pixels, state)?;
        self.temporal.encode(
            &merged,
            [batch, frames, rows / merge, columns / merge],
            state,
        )
    }
}

impl PooledLayer for VideoLayers {
    fn pooled(&self, hidden: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        self.vision.pooled(hidden, state)
    }
}

#[derive(Debug, Clone)]
struct VideoVectors(VideoLayers);

impl Layer for VideoVectors {
    fn forward(&self, input: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        self.0.pooled(&self.0.forward(input, state)?, state)
    }
}

#[derive(Debug, Clone, Copy)]
struct Parts {
    text: bool,
    vision: bool,
    temporal: bool,
}

#[derive(Debug, Clone)]
struct MistralContrastiveLayers {
    text: Option<TextTower>,
    vision: Option<VisionTower>,
    temporal: Option<TemporalEncoder>,
    logit_scale: Option<StateKey>,
}

impl MistralContrastiveLayers {
    fn create(
        schema: &mut Schema<'_>,
        config: &MistralContrastiveConfig,
        parts: Parts,
    ) -> SingeResult<Self> {
        let width = config.vision.width;
        Ok(Self {
            text: parts
                .text
                .then(|| TextTower::create(&mut schema.scope("text"), config))
                .transpose()?,
            vision: parts
                .vision
                .then(|| {
                    VisionTower::create(
                        &mut schema.scope("vision"),
                        &config.vision,
                        config.projection,
                    )
                })
                .transpose()?,
            temporal: config
                .temporal
                .filter(|_| parts.temporal)
                .map(|temporal| {
                    TemporalEncoder::create(&mut schema.scope("temporal"), &temporal, width)
                })
                .transpose()?,
            logit_scale: (parts.text && parts.vision)
                .then(|| schema.parameter("logit_scale", [1]))
                .transpose()?,
        })
    }

    fn vision(&self) -> SingeResult<VisionTower> {
        self.vision
            .clone()
            .ok_or_else(|| SingeError::missing_input("the vision tower"))
    }

    fn video(&self) -> SingeResult<Option<VideoLayers>> {
        let Some(temporal) = self.temporal.clone() else {
            return Ok(None);
        };
        Ok(Some(VideoLayers {
            vision: self.vision()?,
            temporal,
        }))
    }
}

fn load_layers(
    loader: &mut Loader<'_>,
    parts: Parts,
) -> Result<(MistralContrastiveConfig, Model<MistralContrastiveLayers>)> {
    let config: MistralContrastiveConfig = loader.config(transformers::config)?;
    let model = Schema::model(loader.options().data_type, |schema| {
        MistralContrastiveLayers::create(schema, &config, parts)
    })?;
    let model = loader.load_whole(&model, &transformers::rules(&config, parts))?;
    Ok((config, model))
}

fn boxed<L: Layer + 'static>(
    layer: L,
    model: &Model<MistralContrastiveLayers>,
) -> Model<Boxed<dyn Layer>> {
    Model::new(Boxed::<dyn Layer>(Box::new(layer)), model.state().clone())
}

pub fn load_contrastive(loader: &mut Loader<'_>) -> Result<ContrastiveEncoder> {
    let (config, model) = load_layers(
        loader,
        Parts {
            text: true,
            vision: true,
            temporal: true,
        },
    )?;
    let layers = model.layer();
    let text = layers
        .text
        .clone()
        .ok_or_else(|| SingeError::missing_input("the text tower"))?;
    let logit_scale = layers
        .logit_scale
        .clone()
        .ok_or_else(|| SingeError::missing_input("the logit scale"))?;
    let encoder = ContrastiveEncoder::new(
        boxed(ImageVectors(layers.vision()?), &model),
        Model::new(
            Boxed::<dyn Layer<TokenBatch>>(Box::new(text)),
            model.state().clone(),
        ),
        logit_scale,
    );
    Ok(match layers.video()? {
        Some(video) => {
            encoder.with_videos(boxed(VideoVectors(video), &model), config.frames_per_clip)
        }
        None => encoder,
    })
}

pub fn load_image_encoder(loader: &mut Loader<'_>) -> Result<ImageEncoder> {
    let (_, model) = load_layers(
        loader,
        Parts {
            text: false,
            vision: true,
            temporal: false,
        },
    )?;
    Ok(Model::new(
        Boxed::<dyn PooledLayer>(Box::new(ImageLayers(model.layer().vision()?))),
        model.state().clone(),
    ))
}

pub fn load_video_encoder(loader: &mut Loader<'_>) -> Result<VideoEncoder> {
    let (config, model) = load_layers(
        loader,
        Parts {
            text: false,
            vision: true,
            temporal: true,
        },
    )?;
    let video = model
        .layer()
        .video()?
        .ok_or_else(|| SingeError::missing_input("the temporal encoder"))?;
    Ok(VideoEncoder::new(
        Model::new(
            Boxed::<dyn PooledLayer>(Box::new(video)),
            model.state().clone(),
        ),
        Some(config.frames_per_clip),
    ))
}

pub fn load_text_encoder(loader: &mut Loader<'_>) -> Result<TextEncoder> {
    let (_, model) = load_layers(
        loader,
        Parts {
            text: true,
            vision: false,
            temporal: false,
        },
    )?;
    let text = model
        .layer()
        .text
        .clone()
        .ok_or_else(|| SingeError::missing_input("the text tower"))?;
    Ok(Model::new(
        Boxed::<dyn Layer<TokenBatch>>(Box::new(text)),
        model.state().clone(),
    ))
}

pub(crate) const MODEL: ModelEntry = ModelEntry {
    name: "mistral_contrastive",
    formats: &[(Format::Transformers, &["mistral_contrastive"])],
    loaders: &[
        HeadLoader::ZeroShotImageClassification(load_contrastive),
        HeadLoader::ImageEncoder(load_image_encoder),
        HeadLoader::VideoFeatureExtraction(load_video_encoder),
        HeadLoader::TextEncoder(load_text_encoder),
    ],
};
