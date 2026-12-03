//! Qwen3.5's text decoder: blocks of gated full attention or gated delta nets, a gated feed-forward layer or a mixture of experts, norms that scale by one plus their weight, and a multi-token-prediction draft layer.
//!
//! A block is `attention_norm`, `attention` or `delta_net`, `feed_forward_norm`, and `feed_forward`; the draft layer is `draft`.

use singe::{
    Result as SingeResult,
    nn::{
        Decoder, DecoderFeedForward, GatedDeltaNet, GatedDeltaNetLayers, GatedDeltaNetSpec,
        GroupedQueryAttention, HybridCacheSpec, HybridLayer, KvCacheSpec, Model,
        MultiTokenPrediction, OffsetRmsNorm, PreNormBlock,
    },
};

use crate::{
    assembly::{
        CausalLmSpec, DecoderConfig, DraftLayer, GroupedAttentionSpec, HeadNormKind, causal,
        causal_lm, gated_mlp, grouped_attention_layers, mixture_of_experts, split_attention,
    },
    model::text::qwen3_5::{Draft, Qwen35TextConfig},
    schema::Schema,
};

/// A layer of Qwen3.5: gated full attention, or a gated delta net.
pub type Qwen35Layer = HybridLayer<GroupedQueryAttention, GatedDeltaNet>;

pub type Qwen35Block = PreNormBlock<Qwen35Layer, DecoderFeedForward, OffsetRmsNorm>;

pub type Qwen35Layers = Decoder<Qwen35Layer, DecoderFeedForward, OffsetRmsNorm>;

pub type Qwen35 = Model<Qwen35Layers>;

fn gated_attention_spec(config: &DecoderConfig) -> GroupedAttentionSpec {
    GroupedAttentionSpec {
        head_norms: HeadNormKind::OffsetRms(config.eps),
        output_gate: true,
        ..config.attention_spec()
    }
}

/// Registers `query`, which gives each head its query and output gate, `key`, `value`, `output`, and the offset norms `query_norm` and `key_norm`, split by heads when the ranks divide them.
fn gated_attention(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
) -> SingeResult<GroupedQueryAttention> {
    let spec = gated_attention_spec(config);
    let split = split_attention(schema, &spec)?.is_some();
    GroupedQueryAttention::create(
        grouped_attention_layers(&mut schema.split_when(split), &spec)?,
        causal(),
    )
}

fn attention_cache(schema: &Schema<'_>, config: &DecoderConfig) -> SingeResult<KvCacheSpec> {
    Ok(split_attention(schema, &gated_attention_spec(config))?.unwrap_or_else(|| config.kv_cache()))
}

fn split_delta_net(
    schema: &Schema<'_>,
    net: GatedDeltaNetSpec,
) -> SingeResult<Option<GatedDeltaNetSpec>> {
    let ranks = schema.ranks()?;
    Ok((net.key_heads % ranks == 0).then(|| GatedDeltaNetSpec {
        key_heads: net.key_heads / ranks,
        value_heads: net.value_heads / ranks,
        ..net
    }))
}

/// Registers the delta net's projections `qkv`, `gate`, `strength`, and `decay`, its `convolution`, `decay_log`, `decay_bias`, the gated `norm`, and `output`, split by key heads and the value heads that read them when the ranks divide the key heads.
fn delta_net(
    schema: &mut Schema<'_>,
    config: &DecoderConfig,
    net: GatedDeltaNetSpec,
) -> SingeResult<GatedDeltaNet> {
    let rank_spec = split_delta_net(schema, net)?;
    let mut schema = schema.split_when(rank_spec.is_some());
    let width = config.width;
    let key_heads = schema.part(net.key_heads, "delta net key heads")?;
    let value_heads = schema.part(net.value_heads, "delta net value heads")?;
    // Queries, keys, and values lie side by side, so a rank keeps its heads of each.
    let channels = [
        key_heads.scaled(net.key_dim),
        key_heads.scaled(net.key_dim),
        value_heads.scaled(net.value_dim),
    ];
    let values = value_heads.scaled(net.value_dim);
    let layers = GatedDeltaNetLayers {
        qkv: schema.segmented_linear("qkv", width, &channels, false)?,
        gate: schema.column_linear("gate", width, values, false)?,
        strength: schema.column_linear("strength", width, value_heads, false)?,
        decay: schema.column_linear("decay", width, value_heads, false)?,
        convolution: schema.segmented_parameter(
            "convolution.weight",
            [net.channels(), 1, net.kernel],
            0,
            &channels,
        )?,
        decay_log: schema.split_parameter("decay_log", [net.value_heads], 0, value_heads)?,
        decay_bias: schema.split_parameter("decay_bias", [net.value_heads], 0, value_heads)?,
        norm: schema.rms_norm("norm", net.value_dim, config.eps)?,
        output: schema.row_linear("output", values, width, false)?,
    };
    GatedDeltaNet::create(layers, rank_spec.unwrap_or(net))
}

/// Registers block `index`, or with `None`, the draft layer's block, which is full attention.
fn block(
    schema: &mut Schema<'_>,
    config: &Qwen35TextConfig,
    index: Option<usize>,
) -> SingeResult<Qwen35Block> {
    let decoder = &config.decoder;
    let attention_norm = schema.offset_rms_norm("attention_norm", decoder.width, decoder.eps)?;
    let layer = if index.is_none_or(|index| config.is_full_attention(index)) {
        HybridLayer::Attention(gated_attention(&mut schema.scope("attention"), decoder)?)
    } else {
        HybridLayer::State(delta_net(
            &mut schema.scope("delta_net"),
            decoder,
            config.delta_net,
        )?)
    };
    let feed_forward_norm =
        schema.offset_rms_norm("feed_forward_norm", decoder.width, decoder.eps)?;
    let feed_forward = match &config.experts {
        Some(experts) => DecoderFeedForward::Moe(mixture_of_experts(
            schema,
            experts,
            decoder.width,
            decoder.activation,
        )?),
        None => DecoderFeedForward::Dense(gated_mlp(schema, decoder)?),
    };
    Ok(PreNormBlock::new(
        attention_norm,
        layer,
        feed_forward_norm,
        feed_forward,
    ))
}

/// Registers `draft`: the norms of the next token's embedding and of the hidden state, the `projection` of both, a `block`, and its `norm`.
fn draft_layer(
    schema: &mut Schema<'_>,
    config: &Qwen35TextConfig,
) -> SingeResult<MultiTokenPrediction<Qwen35Block, OffsetRmsNorm>> {
    let decoder = &config.decoder;
    let (width, eps) = (decoder.width, decoder.eps);
    let mut draft = schema.scope("draft");
    Ok(MultiTokenPrediction {
        embedding_norm: draft.offset_rms_norm("embedding_norm", width, eps)?,
        hidden_norm: draft.offset_rms_norm("hidden_norm", width, eps)?,
        projection: draft.linear("projection", 2 * width, width, false)?,
        block: block(&mut draft.scope("block"), config, None)?,
        cache: HybridCacheSpec::Attention(attention_cache(&draft, decoder)?),
        norm: draft.offset_rms_norm("norm", width, eps)?,
        width,
    })
}

pub(crate) fn decoder(
    schema: &mut Schema<'_>,
    config: &Qwen35TextConfig,
    draft: Draft,
) -> SingeResult<Qwen35Layers> {
    let decoder = &config.decoder;
    let attention = attention_cache(schema, decoder)?;
    let state = split_delta_net(schema, config.delta_net)?
        .unwrap_or(config.delta_net)
        .cache();
    let layer: DraftLayer<'_, Qwen35Block, OffsetRmsNorm> = &|schema| draft_layer(schema, config);
    let spec: CausalLmSpec<'_, _, Qwen35Block, OffsetRmsNorm> =
        CausalLmSpec::new(Some(decoder.rotary()), |index| {
            if config.is_full_attention(index) {
                HybridCacheSpec::Attention(attention)
            } else {
                HybridCacheSpec::State(state)
            }
        });
    let spec = match draft {
        Draft::Omitted => spec,
        Draft::Included => CausalLmSpec {
            draft: Some(layer),
            ..spec
        },
    };
    causal_lm(schema, decoder, spec, |schema, index| {
        block(schema, config, Some(index))
    })
}
