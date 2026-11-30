use std::collections::BTreeMap;

use serde::Deserialize;
use singe::nn::{Activation, RotaryFrequencies, RotaryLayout};

use crate::{
    assembly::{DecoderConfig, llama_block_rules},
    error::Result,
    format::RuleSet,
    model::multimodal::mistral_contrastive::{
        MistralContrastiveConfig, MistralTemporalConfig, MistralVisionConfig, Parts,
    },
    source::Source,
};

const FRAMES_PER_CLIP: usize = 16;

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Fields {
    eos_token_id: i64,
    #[serde(default = "is_true")]
    ln_pre: bool,
    num_channels: i64,
    patch_size: i64,
    projection_dim: i64,
    spatial_merge_size: i64,
    temporal_mlp_ratio: Option<f64>,
    temporal_num_attention_heads: Option<i64>,
    temporal_num_hidden_layers: Option<i64>,
    #[serde(default = "temporal_theta")]
    temporal_rope_theta: f64,
    text_dim: i64,
    text_head_dim: i64,
    text_intermediate_size: i64,
    text_norm_eps: f32,
    text_num_attention_heads: i64,
    text_num_hidden_layers: i64,
    text_rope_theta: f64,
    text_vocab_size: i64,
    vision_dim: i64,
    vision_intermediate_size: i64,
    vision_norm_eps: f32,
    vision_num_attention_heads: i64,
    vision_num_hidden_layers: i64,
    vision_rope_theta: f64,
}

const fn is_true() -> bool {
    true
}

const fn temporal_theta() -> f64 {
    10_000.0
}

pub(crate) fn config(source: &Source) -> Result<MistralContrastiveConfig> {
    let fields: Fields = source.json("config.json")?;
    let temporal = match (
        fields.temporal_num_hidden_layers,
        fields.temporal_num_attention_heads,
    ) {
        (Some(layers), Some(heads)) if layers > 0 => Some(MistralTemporalConfig {
            heads,
            inner: (fields.vision_dim as f64 * fields.temporal_mlp_ratio.unwrap_or(4.0)) as i64,
            layers,
            eps: 1e-5,
            theta: fields.temporal_rope_theta,
        }),
        _ => None,
    };
    Ok(MistralContrastiveConfig {
        text: DecoderConfig {
            vocab_size: fields.text_vocab_size,
            width: fields.text_dim,
            inner: Some(fields.text_intermediate_size),
            layers: fields.text_num_hidden_layers,
            heads: fields.text_num_attention_heads,
            kv_heads: fields.text_num_attention_heads,
            head_dim: fields.text_head_dim,
            rotary_dim: fields.text_head_dim,
            eps: fields.text_norm_eps,
            activation: Activation::Silu,
            attention_bias: false,
            mlp_bias: false,
            tied: true,
            head_norms: false,
            frequencies: RotaryFrequencies::new(fields.text_rope_theta),
            rotary_layout: RotaryLayout::Interleaved,
            quantization: None,
            quantized_layers: BTreeMap::new(),
        },
        eos: fields.eos_token_id,
        vision: MistralVisionConfig {
            width: fields.vision_dim,
            heads: fields.vision_num_attention_heads,
            inner: fields.vision_intermediate_size,
            layers: fields.vision_num_hidden_layers,
            eps: fields.vision_norm_eps,
            channels: fields.num_channels,
            patch_size: fields.patch_size,
            merge_size: fields.spatial_merge_size,
            theta: fields.vision_rope_theta,
            pre_norm: fields.ln_pre,
        },
        temporal,
        projection: fields.projection_dim,
        frames_per_clip: FRAMES_PER_CLIP,
    })
}

pub(crate) fn rules(config: &MistralContrastiveConfig, parts: Parts) -> RuleSet {
    let mut rules = RuleSet::new();
    if parts.text {
        rules = rules
            .rename("text_model.embed_tokens", "text.embeddings.tokens")
            .then(llama_block_rules("text_model.layers.*", "text.blocks.*"))
            .rename("text_model.norm", "text.norm")
            .rename("text_model.text_projection", "text.projection");
    } else {
        rules = rules.skip("text_model");
    }

    if parts.vision {
        let patch_features =
            config.vision.channels * config.vision.patch_size * config.vision.patch_size;
        let width = config.vision.width;
        rules = rules
            .derive(
                "vision_model.patch_conv.weight",
                "vision.embeddings.patches.weight",
                move |weight| weight.reshape([width, patch_features]),
            )
            .rename("vision_model.ln_pre", "vision.pre_norm")
            .then(llama_block_rules(
                "vision_model.layers.*",
                "vision.blocks.*",
            ))
            .rename("vision_model.pre_mm_projector_norm", "vision.merge_norm")
            .rename("vision_model.patch_merger.merging_layer", "vision.merger")
            .rename("vision_model.contrastive_pre_norm", "vision.pool_norm")
            .rename("vision_model.visual_projection", "vision.projection");
    } else {
        rules = rules.skip("vision_model");
    }

    if parts.temporal && config.temporal.is_some() {
        rules = rules
            .rename_each(
                "temporal_encoder.blocks.*",
                "temporal.blocks.*",
                &[
                    ("norm1", "attention_norm"),
                    ("q_proj", "attention.query"),
                    ("k_proj", "attention.key"),
                    ("v_proj", "attention.value"),
                    ("out_proj", "attention.output"),
                    ("norm2", "feed_forward_norm"),
                    ("mlp.c_fc", "feed_forward.up"),
                    ("mlp.c_proj", "feed_forward.down"),
                ],
            )
            .rename("temporal_encoder.norm", "temporal.norm");
    } else {
        rules = rules.skip("temporal_encoder");
    }

    if parts.text && parts.vision {
        rules.rename("logit_scale", "logit_scale")
    } else {
        rules.skip("logit_scale")
    }
}
