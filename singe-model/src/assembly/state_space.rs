//! Mamba-2's mixer as the hybrid decoders register it, Falcon-H1's beside attention and Granite-4.0-H's in place of it.

use singe::{
    Result as SingeResult,
    nn::{GatedNorm, Mamba2Layers, Mamba2Mixer, Mamba2Spec},
};

use crate::schema::{Part, Schema};

/// Which optional layers a Mamba-2 mixer has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Layout {
    /// Whether the input and output projections have biases.
    pub projection_bias: bool,
    pub convolution_bias: bool,
    /// Whether the mixer norms its gated output, over groups of features.
    pub norm: bool,
}

pub fn split_mamba2(schema: &Schema<'_>, spec: Mamba2Spec) -> SingeResult<Option<Mamba2Spec>> {
    let ranks = schema.ranks()?;
    if spec.heads % ranks != 0 || (spec.groups != 1 && spec.groups % ranks != 0) {
        return Ok(None);
    }

    Ok(Some(Mamba2Spec {
        heads: spec.heads / ranks,
        groups: if spec.groups == 1 {
            1
        } else {
            spec.groups / ranks
        },
        ..spec
    }))
}

/// Registers a mixer over `width` features: its `input`, `convolution`, `step_bias`, `decay_log`, `skip`, its gated `norm` if the layout has one, and `output`.
/// When the ranks divide its heads, and its groups unless it has one, each rank keeps its heads, its groups or the one group, and their channels.
pub fn mamba2_mixer(
    schema: &mut Schema<'_>,
    width: i64,
    spec: Mamba2Spec,
    eps: f32,
    layout: Mamba2Layout,
) -> SingeResult<Mamba2Mixer> {
    let rank_spec = split_mamba2(schema, spec)?;
    let mut schema = schema.split_when(rank_spec.is_some());
    let heads = schema.part(spec.heads, "mamba2 heads")?;
    let groups = if spec.groups == 1 {
        Part::whole(1)
    } else {
        schema.part(spec.groups, "mamba2 groups")?
    };
    let inner = heads.scaled(spec.head_dim);
    let shared = groups.scaled(spec.state);
    // The convolution reads `x`, `B`, and `C` side by side, and the input projection writes the gate `z` before them and `dt` after.
    let channels = [inner, shared, shared];
    // One group spans every rank's heads, so its norm sums squares across ranks.
    let norm_rank = schema
        .rank()
        .filter(|_| spec.groups == 1 && !heads.is_whole());
    let norm = layout
        .norm
        .then(|| -> SingeResult<GatedNorm> {
            Ok(GatedNorm {
                weight: schema.split_parameter("norm.weight", [spec.inner()], 0, inner)?,
                groups: groups.length,
                eps,
                rank: norm_rank,
            })
        })
        .transpose()?;
    let layers = Mamba2Layers {
        input: schema.segmented_linear(
            "input",
            width,
            &[inner, inner, shared, shared, heads],
            layout.projection_bias,
        )?,
        convolution: schema.segmented_parameter(
            "convolution.weight",
            [spec.channels(), 1, spec.kernel],
            0,
            &channels,
        )?,
        convolution_bias: layout
            .convolution_bias
            .then(|| {
                schema.segmented_parameter("convolution.bias", [spec.channels()], 0, &channels)
            })
            .transpose()?,
        step_bias: schema.split_parameter("step_bias", [spec.heads], 0, heads)?,
        decay_log: schema.split_parameter("decay_log", [spec.heads], 0, heads)?,
        skip: schema.split_parameter("skip", [spec.heads], 0, heads)?,
        norm,
        output: schema.row_linear("output", inner, width, layout.projection_bias)?,
    };
    Mamba2Mixer::create(layers, rank_spec.unwrap_or(spec))
}
