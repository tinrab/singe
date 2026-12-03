//! What decoder definitions share: the parts of a causal model under Singe's names, and the rules that import Llama-family checkpoints into them.
//!
//! A causal model's state is `embeddings.tokens`, `blocks.N`, `norm`, and `head`, and a block's is `attention_norm`, `attention` (`query`, `key`, `value`, `output`, and `query_norm` and `key_norm` when heads are normed), `feed_forward_norm`, and `feed_forward` (`gate`, `up`, `down`).

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};
use singe::{
    DataType, Device, Error as SingeError, Result as SingeResult,
    nn::{
        Activation, CacheSize, CausalLm, CausalLmParts, DecodeCache, Decoder, DecodingLayer,
        Embedding, GatedMlp, GgmlWeight, GroupedQueryAttention, GroupedQueryLayers, HeadProjection,
        KvCache, KvCacheSpec, Layer, Linear, LinearParallel, LinearWeight, LogitHead,
        MultiTokenPrediction, PreNormBlock, RotaryFrequencies, RotaryLayout, RotarySpec,
        StageInput, StageOutput, VocabularyPart,
    },
    tensor::AttentionOptions,
};

use crate::{
    format::{RuleSet, join},
    quantization::{LayerQuantization, QuantizationScheme},
    schema::{Part, Schema, SchemaNorm},
    utility::to_usize,
};

/// A decoder's sizes and settings, from which its attention, cache, and rotary table derive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate setting of a model"
)]
pub struct DecoderConfig {
    pub vocab_size: i64,
    pub width: i64,
    pub inner: Option<i64>,
    pub layers: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    /// The leading features of each head the rotation turns.
    pub rotary_dim: i64,
    pub eps: f32,
    pub activation: Activation,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub tied: bool,
    /// Whether queries and keys are normed per head, as Qwen3's are.
    pub head_norms: bool,
    pub frequencies: RotaryFrequencies,
    pub rotary_layout: RotaryLayout,
    /// How the blocks' linear layers store their weights, or `None` for dense ones or ones stored each its own way.
    #[serde(default)]
    pub quantization: Option<QuantizationScheme>,
    /// How each linear layer of the blocks that stores its weight its own way does, by its full name such as `blocks.3.attention.value`, as a GGUF file's do; the blocks' other layers follow `quantization`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub quantized_layers: BTreeMap<String, QuantizationScheme>,
}

impl DecoderConfig {
    /// Returns how the blocks' linear layers store their weights.
    #[must_use]
    pub fn layer_quantization(&self) -> LayerQuantization {
        match self.quantization {
            Some(scheme) => LayerQuantization::Every(scheme),
            None if self.quantized_layers.is_empty() => LayerQuantization::Dense,
            None => LayerQuantization::Named(Arc::new(self.quantized_layers.clone())),
        }
    }

    #[must_use]
    pub const fn rotary(&self) -> RotarySpec {
        RotarySpec {
            head_dim: self.rotary_dim,
            frequencies: self.frequencies,
            layout: self.rotary_layout,
        }
    }

    #[must_use]
    pub const fn attention_spec(&self) -> GroupedAttentionSpec {
        GroupedAttentionSpec {
            width: self.width,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            bias: self.attention_bias,
            output_bias: self.attention_bias,
            head_norms: if self.head_norms {
                HeadNormKind::Rms(self.eps)
            } else {
                HeadNormKind::Omitted
            },
            output_gate: false,
        }
    }

    #[must_use]
    pub const fn kv_cache(&self) -> KvCacheSpec {
        KvCacheSpec {
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
        }
    }
}

/// The decoder most Llama-family models are: grouped-query attention and a gated feed-forward layer.
pub type GroupedDecoder = Decoder<GroupedQueryAttention>;

/// Builds a [`GroupedDecoder`] on [`Device::Meta`].
pub fn grouped_decoder(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    options: AttentionOptions,
) -> SingeResult<GroupedDecoder> {
    let cache = KvCacheSpec {
        kv_heads: schema.kv_part(config.kv_heads)?.length,
        ..config.kv_cache()
    };
    causal_lm(
        schema,
        config,
        CausalLmSpec::new(Some(config.rotary()), |_| cache),
        |schema, _| {
            pre_norm_block(schema, config, |schema| {
                grouped_attention(schema, config, options)
            })
        },
    )
}

/// Registers `feed_forward`'s `gate`, `up`, and `down`.
///
/// # Errors
///
/// Returns an error if `config.inner` is `None`.
pub fn gated_mlp(schema: &mut Schema<'_>, config: &DecoderConfig) -> SingeResult<GatedMlp> {
    let width = config.width;
    let inner = config
        .inner
        .ok_or_else(|| SingeError::missing_input("a dense feed-forward layer's width"))?;
    schema.gated_mlp(
        "feed_forward",
        [width, inner, width],
        config.activation,
        config.mlp_bias,
    )
}

/// Registers a block with `attention_norm`, `attention`, `feed_forward_norm`, and a gated `feed_forward`.
pub fn pre_norm_block<A, N: SchemaNorm>(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    attention: impl FnOnce(&mut Schema<'_>) -> SingeResult<A>,
) -> SingeResult<PreNormBlock<A, GatedMlp, N>> {
    pre_norm_block_with(schema, config, attention, |schema| {
        gated_mlp(schema, config)
    })
}

/// Registers a block as [`pre_norm_block`] does, whose feed-forward layer is what `feed_forward` registers.
pub fn pre_norm_block_with<A, F, N: SchemaNorm>(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    attention: impl FnOnce(&mut Schema<'_>) -> SingeResult<A>,
    feed_forward: impl FnOnce(&mut Schema<'_>) -> SingeResult<F>,
) -> SingeResult<PreNormBlock<A, F, N>> {
    let attention_norm = N::register(schema, "attention_norm", config.width, config.eps)?;
    let attention = attention(&mut schema.scope("attention"))?;
    let feed_forward_norm = N::register(schema, "feed_forward_norm", config.width, config.eps)?;
    let feed_forward = feed_forward(schema)?;
    Ok(PreNormBlock::new(
        attention_norm,
        attention,
        feed_forward_norm,
        feed_forward,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeadNormKind {
    Omitted,
    Rms(f32),
    OffsetRms(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupedAttentionSpec {
    pub width: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    /// Whether the query, key, and value projections have a bias.
    pub bias: bool,
    pub output_bias: bool,
    pub head_norms: HeadNormKind,
    pub output_gate: bool,
}

impl GroupedAttentionSpec {
    #[must_use]
    pub const fn multi_head(width: i64, heads: i64, bias: bool) -> Self {
        Self {
            width,
            heads,
            kv_heads: heads,
            head_dim: width / heads,
            bias,
            output_bias: bias,
            head_norms: HeadNormKind::Omitted,
            output_gate: false,
        }
    }
}

pub fn grouped_attention_layers(
    schema: &mut Schema<'_>,
    spec: &GroupedAttentionSpec,
) -> SingeResult<GroupedQueryLayers> {
    let GroupedAttentionSpec {
        width,
        heads,
        kv_heads,
        head_dim,
        bias,
        output_bias,
        head_norms,
        output_gate,
    } = *spec;
    // Each rank keeps whole heads: its share of the query heads, and the key and value heads they read.
    let query_heads = schema.part(heads, "query heads")?;
    let kv_part = schema.kv_part(kv_heads)?;
    let mut head = |name: &str,
                    norm: Option<&str>,
                    part: Part,
                    features_per_head: i64|
     -> SingeResult<HeadProjection> {
        let linear = schema.column_linear(name, width, part.scaled(features_per_head), bias)?;
        let projection = HeadProjection::new(linear, part.length, head_dim);
        Ok(match (norm, head_norms) {
            (Some(norm), HeadNormKind::Rms(eps)) => {
                projection.with_norm(schema.rms_norm(norm, head_dim, eps)?)
            }
            (Some(norm), HeadNormKind::OffsetRms(eps)) => {
                projection.with_norm(schema.offset_rms_norm(norm, head_dim, eps)?)
            }
            _ => projection,
        })
    };
    let query = if output_gate {
        head("query", Some("query_norm"), query_heads, 2 * head_dim)?.with_output_gate()
    } else {
        head("query", Some("query_norm"), query_heads, head_dim)?
    };
    let key = head("key", Some("key_norm"), kv_part, head_dim)?;
    let value = head("value", None, kv_part, head_dim)?;
    let output = schema.row_linear("output", query_heads.scaled(head_dim), width, output_bias)?;
    let layers = GroupedQueryLayers {
        query,
        key,
        value,
        output,
    };
    schema.join_rows(&layers.siblings())?;
    Ok(layers)
}

pub fn split_attention(
    schema: &Schema<'_>,
    spec: &GroupedAttentionSpec,
) -> SingeResult<Option<KvCacheSpec>> {
    let ranks = schema.ranks()?;
    if spec.heads % ranks != 0 || (spec.kv_heads % ranks != 0 && ranks % spec.kv_heads != 0) {
        return Ok(None);
    }

    Ok(Some(KvCacheSpec {
        kv_heads: schema.kv_part(spec.kv_heads)?.length,
        head_dim: spec.head_dim,
    }))
}

pub fn grouped_attention(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    options: AttentionOptions,
) -> SingeResult<GroupedQueryAttention> {
    GroupedQueryAttention::create(
        grouped_attention_layers(schema, &config.attention_spec())?,
        options,
    )
}

/// Returns the attention options decoders use: causal, and otherwise the defaults.
#[must_use]
pub fn causal() -> AttentionOptions {
    AttentionOptions {
        causal: true,
        ..AttentionOptions::default()
    }
}

pub type DraftLayer<'a, B, N> =
    &'a dyn Fn(&mut Schema<'_>) -> SingeResult<MultiTokenPrediction<B, N>>;

/// What a causal model takes beside its blocks: its rotary table if it rotates, each block's cache by index, scales of its embeddings and logits, a cap of its logits, and a draft layer.
pub struct CausalLmSpec<'a, C, B: DecodingLayer, N> {
    pub rotary: Option<RotarySpec>,
    pub cache: C,
    pub embedding_scale: Option<f32>,
    pub logit_scale: Option<f32>,
    pub logit_cap: Option<f32>,
    pub draft: Option<DraftLayer<'a, B, N>>,
}

impl<C, B: DecodingLayer, N> CausalLmSpec<'_, C, B, N>
where
    C: Fn(usize) -> <B::Cache as DecodeCache>::Spec,
{
    pub const fn new(rotary: Option<RotarySpec>, cache: C) -> Self {
        Self {
            rotary,
            cache,
            embedding_scale: None,
            logit_scale: None,
            logit_cap: None,
            draft: None,
        }
    }
}

/// Builds a causal model on [`Device::Meta`]: `embeddings.tokens`, `blocks.N` from `block`, `norm`, and `head`, tied to the embeddings when the config says so, and the spec's draft layer when it has one.
/// A pipeline stage builds only its range of the blocks, the embeddings if it is the first, and the norm and head if it is the last.
pub fn causal_lm<B, N, C>(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    spec: CausalLmSpec<'_, C, B, N>,
    block: impl Fn(&mut Schema<'_>, usize) -> SingeResult<B>,
) -> SingeResult<CausalLm<B, N>>
where
    B: DecodingLayer,
    N: SchemaNorm + Layer,
    C: Fn(usize) -> <B::Cache as DecodeCache>::Spec,
{
    let table = [config.vocab_size, config.width];
    let vocabulary = schema.part(config.vocab_size, "vocabulary tokens")?;
    let split = schema.rank().filter(|_| !vocabulary.is_whole());
    let received = schema.received(config.width);
    let sent = schema.sent(config.width);
    if (split.is_some() || received.is_some() || sent.is_some()) && spec.draft.is_some() {
        return Err(SingeError::unsupported_operation(
            "a draft layer split over ranks",
        ));
    }

    let quantization = config.layer_quantization();
    // A GGUF file's tables keep their blocks, and a head tied to such embeddings reads the same blocks.
    let ggml_format = |name: &str| match quantization.scheme(name) {
        Some(QuantizationScheme::Ggml { format }) => Some(format),
        _ => None,
    };
    let embedding_format = ggml_format("embeddings.tokens");
    let head_format = if config.tied {
        embedding_format
    } else {
        ggml_format("head")
    };
    // The last pipeline stage of a model whose head is its embedding table holds the table too.
    let embedding = if received.is_none() || (sent.is_none() && config.tied) {
        Some(match embedding_format {
            Some(format) => {
                schema.split_blocks("embeddings.tokens.weight", table, format, 0, vocabulary)?
            }
            None => schema.split_parameter("embeddings.tokens.weight", table, 0, vocabulary)?,
        })
    } else {
        schema.elsewhere("embeddings.tokens");
        None
    };
    let layers = schema.stage_layers("blocks", config.layers)?;
    let indices = to_usize(layers.start, "first layer")?..to_usize(layers.end, "last layer")?;
    let blocks = layers
        .zip(indices.clone())
        .map(|(layer, index)| {
            block(
                &mut schema.quantized_scope(format!("blocks.{layer}"), quantization.clone()),
                index,
            )
        })
        .collect::<SingeResult<Vec<_>>>()?;
    let caches = indices.map(spec.cache).collect();
    let output = if let Some(link) = sent {
        schema.elsewhere("norm");
        schema.elsewhere("head");
        StageOutput::Sent(link)
    } else {
        let norm = N::register(schema, "norm", config.width, config.eps)?;
        let head = match (&embedding, head_format) {
            (Some(embedding), _) if config.tied => schema.tie("head.weight", embedding)?,
            (_, Some(format)) => {
                schema.split_blocks("head.weight", table, format, 0, vocabulary)?
            }
            _ => schema.split_parameter("head.weight", table, 0, vocabulary)?,
        };
        let head = match head_format {
            Some(format) => LinearWeight::Ggml(GgmlWeight {
                blocks: head,
                format,
            }),
            None => LinearWeight::Dense(head),
        };
        let head = Linear::new(head, None);
        let head = match split {
            Some(rank) => head.with_parallel(LinearParallel::Gather(rank.group)),
            None => head,
        };
        StageOutput::Head(LogitHead { norm, head })
    };
    let input = match (received, embedding) {
        (Some(link), _) => StageInput::Received(link),
        (None, Some(embedding)) => {
            let embedding = match embedding_format {
                Some(format) => Embedding::ggml(embedding, format, schema.data_type()),
                None => Embedding::new(embedding),
            };
            StageInput::Embedded(match split {
                Some(rank) => embedding.with_part(VocabularyPart {
                    group: rank.group,
                    start: vocabulary.start,
                    length: vocabulary.length,
                }),
                None => embedding,
            })
        }
        (None, None) => {
            return Err(SingeError::missing_input(
                "the embedding table on a pipeline stage that holds it",
            ));
        }
    };

    let model = CausalLm::new(CausalLmParts {
        input,
        embedding_scale: spec.embedding_scale,
        logit_scale: spec.logit_scale,
        logit_cap: spec.logit_cap,
        rotary: spec.rotary,
        blocks,
        output,
        caches,
    });
    match spec.draft {
        Some(draft) => Ok(model.with_draft_layer(draft(schema)?)),
        None => Ok(model),
    }
}

/// Imports what `from` matches to `to` multiplied by `scale` in `F32`, as a constant multiplier of a layer's output folds into its weight.
#[must_use]
pub fn rename_scaled(from: &str, to: &str, scale: f32) -> RuleSet {
    RuleSet::new().derive(from, to, move |weight| {
        weight.cast(DataType::F32)?.mul_scalar(scale)
    })
}

/// Imports a Llama-family checkpoint whose decoder lies under `model` (`model`, or `model.language_model` in a model that also reads images or audio) into [`causal_lm`]'s names.
/// Rules for a model's other weights go before these, since the first rule that matches a name decides it.
#[must_use]
pub fn llama_rules(model: &str) -> RuleSet {
    let layers = join(model, "layers.*");
    RuleSet::new()
        .rename(&join(model, "embed_tokens"), "embeddings.tokens")
        .then(llama_block_rules(&layers, "blocks.*"))
        // Older checkpoints store the rotary frequencies, which the rotary table computes.
        .skip(&join(&layers, "self_attn.rotary_emb"))
        .rename(&join(model, "norm"), "norm")
        .rename("lm_head", "head")
}

#[must_use]
pub fn llama_block_rules(from: &str, to: &str) -> RuleSet {
    RuleSet::new().rename_each(
        from,
        to,
        &[
            ("input_layernorm", "attention_norm"),
            ("self_attn.q_proj", "attention.query"),
            ("self_attn.k_proj", "attention.key"),
            ("self_attn.v_proj", "attention.value"),
            ("self_attn.o_proj", "attention.output"),
            ("self_attn.q_norm", "attention.query_norm"),
            ("self_attn.k_norm", "attention.key_norm"),
            ("post_attention_layernorm", "feed_forward_norm"),
            ("mlp.gate_proj", "feed_forward.gate"),
            ("mlp.up_proj", "feed_forward.up"),
            ("mlp.down_proj", "feed_forward.down"),
        ],
    )
}

/// Creates caches for `blocks` blocks of keys and values, for a hand-written [`DecoderModel`](singe::nn::DecoderModel).
pub fn kv_caches(
    blocks: usize,
    data_type: DataType,
    device: Device,
    size: CacheSize,
    spec: KvCacheSpec,
) -> SingeResult<Vec<KvCache>> {
    (0..blocks)
        .map(|_| KvCache::create(device, data_type, size, spec))
        .collect()
}
