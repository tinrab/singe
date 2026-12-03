//! Reads a `transformers` Granite-4.0-H config and imports its checkpoint, folding the residual multiplier into each branch's output projection; a mixture of experts scales its routing weights by it instead, so its experts stay as stored.

use serde::Deserialize;
use singe::nn::Mamba2Spec;

use crate::{
    assembly::{ExpertRouting, ExpertsConfig, llama_rules, rename_scaled},
    error::{Error, Result},
    format::{
        RuleSet,
        transformers::{DecoderDefaults, DecoderFields, LayerType, default_true},
    },
    model::text::granite_moe_hybrid::GraniteMoeHybridConfig,
    source::Source,
};

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Fields {
    #[serde(flatten)]
    decoder: DecoderFields,
    shared_intermediate_size: i64,
    #[serde(default)]
    num_local_experts: i64,
    #[serde(default)]
    num_experts_per_tok: i64,
    position_embedding_type: Option<String>,
    attention_multiplier: f32,
    embedding_multiplier: f32,
    logits_scaling: f32,
    residual_multiplier: f32,
    mamba_n_heads: i64,
    mamba_d_head: i64,
    mamba_n_groups: i64,
    mamba_d_state: i64,
    mamba_d_conv: i64,
    #[serde(default)]
    mamba_proj_bias: bool,
    #[serde(default = "default_true")]
    mamba_conv_bias: bool,
}

pub(crate) fn config(source: &Source) -> Result<GraniteMoeHybridConfig> {
    let fields: Fields = source.json("config.json")?;
    let experts = if fields.num_local_experts > 0 {
        Some(ExpertsConfig {
            count: fields.num_local_experts,
            top_k: fields.num_experts_per_tok,
            inner: fields.decoder.intermediate_size.ok_or_else(|| {
                Error::invalid("granite-4.0-h experts without `intermediate_size`")
            })?,
            shared_inner: fields.shared_intermediate_size,
            // The residual multiplier scales the routing weights, not the down rows, so the experts stay as stored and can be read from the checkpoint as a layer misses them.
            routing: ExpertRouting::Softmax {
                shared_gate: false,
                scale: f64::from(fields.residual_multiplier),
            },
        })
    } else {
        None
    };
    let mut decoder = fields.decoder.config(DecoderDefaults {
        tied: true,
        head_dim: None,
    })?;
    decoder.inner = Some(fields.shared_intermediate_size);
    let attention_layers = fields
        .decoder
        .layer_types(|_| LayerType::LinearAttention)?
        .into_iter()
        .enumerate()
        .filter_map(|(index, layer)| (layer == LayerType::FullAttention).then_some(index))
        .collect();
    Ok(GraniteMoeHybridConfig {
        decoder,
        mixer: Mamba2Spec {
            heads: fields.mamba_n_heads,
            head_dim: fields.mamba_d_head,
            groups: fields.mamba_n_groups,
            state: fields.mamba_d_state,
            kernel: fields.mamba_d_conv,
        },
        experts,
        attention_layers,
        rotary: fields
            .position_embedding_type
            .is_some_and(|kind| kind == "rope"),
        mixer_bias: fields.mamba_proj_bias,
        convolution_bias: fields.mamba_conv_bias,
        attention_scale: fields.attention_multiplier,
        embedding_scale: fields.embedding_multiplier,
        logit_scale: fields.logits_scaling.recip(),
        residual_scale: fields.residual_multiplier,
    })
}

pub(crate) fn rules(residual_scale: f32, experts: bool) -> RuleSet {
    let layers = "model.layers.*";
    let shared = if experts {
        "blocks.*.feed_forward.shared"
    } else {
        "blocks.*.feed_forward"
    };
    let (shared_gate, shared_up) = (
        format!("{shared}.gate.weight"),
        format!("{shared}.up.weight"),
    );
    let moe = format!("{layers}.block_sparse_moe");
    RuleSet::new()
        .rename(
            &format!("{moe}.router.layer.weight"),
            "blocks.*.feed_forward.router.weight",
        )
        .rename(
            &format!("{moe}.input_linear.weight"),
            "blocks.*.feed_forward.experts.gate_up.weight",
        )
        .rename(
            &format!("{moe}.output_linear.weight"),
            "blocks.*.feed_forward.experts.down.weight",
        )
        .then(rename_scaled(
            &format!("{layers}.self_attn.o_proj.weight"),
            "blocks.*.attention.output.weight",
            residual_scale,
        ))
        .then(rename_scaled(
            &format!("{layers}.mamba.out_proj.weight"),
            "blocks.*.mixer.output.weight",
            residual_scale,
        ))
        .then(rename_scaled(
            &format!("{layers}.shared_mlp.output_linear.weight"),
            &format!("{shared}.down.weight"),
            residual_scale,
        ))
        .split(
            &format!("{layers}.shared_mlp.input_linear.weight"),
            0,
            &[shared_gate.as_str(), shared_up.as_str()],
        )
        .rename_each(
            &format!("{layers}.mamba"),
            "blocks.*.mixer",
            &[
                ("in_proj", "input"),
                ("conv1d", "convolution"),
                ("dt_bias", "step_bias"),
                ("A_log", "decay_log"),
                ("D", "skip"),
                ("norm", "norm"),
            ],
        )
        .then(llama_rules("model"))
}
