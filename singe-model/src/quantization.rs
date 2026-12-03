//! Quantized linear weights: how Singe stores them, and how a `transformers` checkpoint's `quantization_config` or a GGUF file's blocks become that layout.
//!
//! The decoders that build on [`crate::format::transformers::DecoderFields`] read:
//!
//! - `fp8` (`transformers`' fine-grained FP8), with `F8E4M3` weights and a scale per block;
//! - compressed-tensors' `float-quantized` FP8, per tensor, channel or block;
//! - compressed-tensors' `pack-quantized` 4-bit integers, symmetric or asymmetric, per group or channel, without a `group` activation order;
//! - `AutoAWQ`'s `gemm` 4-bit integers with zero points, and symmetric 4-bit GPTQ without activation order;
//! - GGUF files of the `llama`, `qwen2` and `qwen3` architectures with `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K` and `Q6_K` tensors, which covers llama.cpp's `Q8_0`, `Q4_K_M` and `Q5_K_M` files, read through [`crate::format::gguf`].
//!
//! Activations stay in the load type, so the results are those of a dense model of the dequantized weights.
//! Embeddings and the output head load dense, except a GGUF file's, which keep their blocks: the embedding decodes the rows it selects, and the head multiplies by its blocks as a quantized linear does.
//!
//! Singe stores a quantized linear `{name}` as `{name}.weight`, its values `[out, in]`, or `[out, in / 2]` with two 4-bit values per byte along the input features, the low nibble first; `{name}.weight_scale`, an `F32` scale per group of input features of each output, `[out, in / group]`; and for asymmetric integers `{name}.weight_zero_point`, an `I8` zero point of the scale's shape.
//! A weight is `(value - zero_point) * scale`.
//! A GGUF file's quantized linear keeps its `U8` rows of blocks as `{name}.weight`, which `dequantize_ggml` decodes as the product reads them.
//!
//! A dense checkpoint loads quantized when [`crate::LoadOptions::quantize`] names a [`Quantize`]: each linear weight of the decoder blocks is rounded on the device as it loads, each group's largest magnitude mapped to the format's largest value, as vLLM's online quantization does.

use std::{
    collections::{BTreeMap, BTreeSet},
    str::FromStr,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use singe::{
    DataType, Error as SingeError, Result as SingeResult, Shape, Tensor,
    backend::registry::GgmlFormat,
    graph::capture,
    nn::{Checkpoint, Derivation, LoadPlan, StatePiece, TensorSource, checkpoint::gguf::GgmlType},
};

use crate::{
    error::{Error, Result},
    format::gguf,
};

/// Whether a quantized weight has a zero point per group, and of which type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZeroPoint {
    /// No zero point: the values are centered.
    #[default]
    None,
    /// An `I8` zero point, as asymmetric integer checkpoints store one.
    Integer,
}

/// How a model stores a quantized linear weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "values")]
pub enum QuantizationScheme {
    /// `F8E4M3` values with a scale per `group` input features, or per output feature without a group.
    Fp8 { group: Option<i64> },
    /// `I8` values with a scale per `group` input features, or per output feature without a group.
    Int8 {
        group: Option<i64>,
        #[serde(default)]
        zero_point: ZeroPoint,
    },
    /// Signed 4-bit values packed two per `I8` byte, with a scale per `group` input features, or per output feature without a group.
    Int4 {
        group: Option<i64>,
        #[serde(default)]
        zero_point: ZeroPoint,
    },
    /// `U8` rows of llama.cpp's blocks, each holding its weights' scales, as a GGUF file stores them.
    Ggml { format: GgmlFormat },
}

impl QuantizationScheme {
    /// Returns the input features each scale covers, or `None` for one scale per output feature.
    #[must_use]
    pub const fn group(self) -> Option<i64> {
        match self {
            Self::Fp8 { group } | Self::Int8 { group, .. } | Self::Int4 { group, .. } => group,
            Self::Ggml { .. } => None,
        }
    }

    /// Returns whether the weight has a zero point per group, and of which type.
    #[must_use]
    pub const fn zero_point(self) -> ZeroPoint {
        match self {
            Self::Fp8 { .. } | Self::Ggml { .. } => ZeroPoint::None,
            Self::Int8 { zero_point, .. } | Self::Int4 { zero_point, .. } => zero_point,
        }
    }

    /// Returns the number of groups each output feature's `input` features split into, one when they are fewer than a group.
    ///
    /// # Errors
    ///
    /// Returns an error if the group size does not divide `input`.
    pub fn groups(self, input: i64) -> SingeResult<i64> {
        let group = self.group().filter(|&group| group < input).unwrap_or(input);
        if group <= 0 || input % group != 0 {
            return Err(SingeError::invalid_argument(format!(
                "quantization groups of {group} do not divide {input} input features"
            )));
        }
        Ok(input / group)
    }

    /// Returns how Singe stores a linear weight a GGUF file stores as `ggml_type`, or `None` for a plain type, which stays dense, or one stored in blocks it does not decode.
    #[must_use]
    pub const fn of_ggml(ggml_type: GgmlType) -> Option<Self> {
        match ggml_type.block_format() {
            Some(format) => Some(Self::Ggml { format }),
            None => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantize {
    Fp8,
    Int8,
    Int4,
}

impl Quantize {
    #[must_use]
    pub const fn scheme(self) -> QuantizationScheme {
        match self {
            Self::Fp8 => QuantizationScheme::Fp8 { group: None },
            Self::Int8 => QuantizationScheme::Int8 {
                group: None,
                zero_point: ZeroPoint::None,
            },
            Self::Int4 => QuantizationScheme::Int4 {
                group: Some(128),
                zero_point: ZeroPoint::None,
            },
        }
    }
}

impl FromStr for Quantize {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "fp8" => Ok(Self::Fp8),
            "int8" => Ok(Self::Int8),
            "int4" => Ok(Self::Int4),
            other => Err(Error::unsupported(format!(
                "quantizing to `{other}`, where Singe rounds to fp8, int8 or int4"
            ))),
        }
    }
}

pub(crate) fn quantize_decoders(config: &mut Value, scheme: QuantizationScheme) -> Result<()> {
    match config {
        Value::Object(fields) => {
            let dense = fields.get("quantization").is_some_and(Value::is_null)
                && fields
                    .get("quantized_layers")
                    .and_then(Value::as_object)
                    .is_none_or(serde_json::Map::is_empty);
            if dense {
                fields.insert(
                    "quantization".to_owned(),
                    serde_json::to_value(scheme)
                        .map_err(Error::json_value("record the quantization"))?,
                );
            }

            fields
                .values_mut()
                .try_for_each(|value| quantize_decoders(value, scheme))
        }
        Value::Array(values) => values
            .iter_mut()
            .try_for_each(|value| quantize_decoders(value, scheme)),
        _ => Ok(()),
    }
}

pub(crate) fn rounded_plan(
    mut plan: LoadPlan,
    scheme: QuantizationScheme,
    is_quantized: impl Fn(&str) -> bool,
) -> Result<LoadPlan> {
    for target in plan.targets() {
        let Some(layer) = target.strip_suffix(".weight") else {
            continue;
        };
        if !is_quantized(layer) {
            continue;
        }

        let scale = format!("{layer}.weight_scale");
        let weight = match plan.remove(&target) {
            Some(TensorSource::Stored(name)) => {
                Derivation::new(vec![name], |inputs| Ok(inputs[0].clone()))
            }
            Some(TensorSource::Pieces(pieces)) => {
                let (names, experts) = expert_rows(&target, pieces)?;
                Derivation::new(names, move |inputs| assembled(inputs, &experts))
            }
            Some(TensorSource::Derived(derivation)) => derivation,
            None => return Err(Error::invalid(format!("quantized tensor `{target}`"))),
        };
        plan.insert(
            target.clone(),
            TensorSource::Derived(
                weight
                    .clone()
                    .then(move |weight| by_rows(&weight, |rows| rounded(rows, scheme))),
            ),
        )?;
        plan.insert(
            scale,
            TensorSource::Derived(
                weight.then(move |weight| by_rows(&weight, |rows| scales(rows, scheme))),
            ),
        )?;
    }
    Ok(plan)
}

fn assembled(inputs: &[Tensor], experts: &[Vec<usize>]) -> SingeResult<Tensor> {
    let experts = experts
        .iter()
        .map(|pieces| {
            let rows = pieces
                .iter()
                .map(|&piece| {
                    let piece = &inputs[piece];
                    match piece.shape().dimensions() {
                        &[1, rows, columns] => piece.reshape([rows, columns]),
                        _ => Ok(piece.clone()),
                    }
                })
                .collect::<SingeResult<Vec<_>>>()?;
            Tensor::concat(&rows, 0)
        })
        .collect::<SingeResult<Vec<_>>>()?;
    Tensor::stack(&experts, 0)
}

fn expert_rows(target: &str, pieces: Vec<StatePiece>) -> Result<(Vec<String>, Vec<Vec<usize>>)> {
    let mut placed = BTreeMap::<i64, Vec<(i64, usize)>>::new();
    for (index, piece) in pieces.iter().enumerate() {
        let &[expert, row, 0] = piece.origin.as_slice() else {
            return Err(Error::unsupported(format!(
                "rounding `{target}` from pieces other than whole rows of an expert"
            )));
        };
        placed.entry(expert).or_default().push((row, index));
    }

    let mut experts = Vec::with_capacity(placed.len());
    for (position, (expert, mut rows)) in placed.into_iter().enumerate() {
        if usize::try_from(expert).ok() != Some(position) {
            return Err(Error::unsupported(format!(
                "rounding `{target}` without expert {position}"
            )));
        }

        rows.sort_unstable();
        experts.push(rows.into_iter().map(|(_, index)| index).collect());
    }

    let names = pieces.into_iter().map(|piece| piece.name).collect();
    Ok((names, experts))
}

fn by_rows(weight: &Tensor, round: impl Fn(&Tensor) -> SingeResult<Tensor>) -> SingeResult<Tensor> {
    let dimensions = weight.shape().dimensions();
    let Some((&columns, leading)) = dimensions.split_last() else {
        return Err(SingeError::invalid_argument("rounding a scalar weight"));
    };
    if leading.len() <= 1 {
        return round(weight);
    }

    let result = round(&weight.reshape([leading.iter().product(), columns])?)?;
    let width = result.shape().dimensions().last().copied().unwrap_or(1);
    result.reshape(leading.iter().copied().chain([width]).collect::<Vec<_>>())
}

fn largest(scheme: QuantizationScheme) -> SingeResult<f64> {
    match scheme {
        QuantizationScheme::Fp8 { .. } => Ok(448.0),
        QuantizationScheme::Int8 { .. } => Ok(127.0),
        QuantizationScheme::Int4 { .. } => Ok(7.0),
        QuantizationScheme::Ggml { .. } => {
            Err(SingeError::invalid_argument("rounding to ggml blocks"))
        }
    }
}

fn grouped_scale(weight: &Tensor, scheme: QuantizationScheme) -> SingeResult<(Tensor, Tensor)> {
    let &[rows, columns] = weight.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "rounding a weight of rank other than two",
        ));
    };
    let groups = scheme.groups(columns)?;
    let grouped = weight
        .cast(DataType::F32)?
        .reshape([rows, groups, columns / groups])?;
    // `quantize_with` takes only positive scales, so a group of zeros gets a tiny one.
    let scale = grouped
        .abs()?
        .max_reduce(&[2], false)?
        .clamp(1e-30, f32::MAX)?
        .div_scalar(largest(scheme)?)?;
    Ok((grouped, scale))
}

fn scales(weight: &Tensor, scheme: QuantizationScheme) -> SingeResult<Tensor> {
    grouped_scale(weight, scheme).map(|(_, scale)| scale)
}

fn rounded(weight: &Tensor, scheme: QuantizationScheme) -> SingeResult<Tensor> {
    let (grouped, scale) = grouped_scale(weight, scheme)?;
    let dimensions = weight.shape().dimensions();
    if matches!(scheme, QuantizationScheme::Fp8 { .. }) {
        return grouped
            .div(&scale.unsqueeze(2)?)?
            .reshape(dimensions)?
            .cast(DataType::F8E4M3);
    }

    let device = weight.device();
    let width = grouped.shape().dimensions()[2];
    let zero_point = Tensor::zeroed_on(device, DataType::I64, scale.shape().clone())?;
    let values = grouped.reshape(dimensions)?.quantize_with(
        &scale,
        &zero_point,
        Some(1),
        Some(width),
        DataType::I8,
    )?;
    match scheme {
        QuantizationScheme::Int4 { .. } => signed_pairs(
            &values
                .cast(DataType::I32)?
                .add(&capture::scalar(device, 8_i32)?)?,
        ),
        _ => Ok(values),
    }
}

/// How the linear layers of a part of a model store their weights.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LayerQuantization {
    /// Every weight is dense.
    #[default]
    Dense,
    /// Every weight is quantized alike.
    Every(QuantizationScheme),
    /// The weights the map names, by their layers' full names such as `blocks.3.attention.value`, are quantized as it says; the others are dense.
    Named(Arc<BTreeMap<String, QuantizationScheme>>),
}

impl LayerQuantization {
    /// Returns how the linear layer `name`, its full name, stores its weight, or `None` for a dense one.
    #[must_use]
    pub fn scheme(&self, name: &str) -> Option<QuantizationScheme> {
        match self {
            Self::Dense => None,
            Self::Every(scheme) => Some(*scheme),
            Self::Named(layers) => layers.get(name).copied(),
        }
    }
}

/// How a block-scaled FP8 checkpoint lays out a scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatStrategy {
    Tensor,
    Channel,
    /// One scale per block of `[rows, columns]`.
    Block([i64; 2]),
}

/// How a `transformers` checkpoint or a GGUF file stores its quantized linear weights, as its `quantization_config` says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StoredQuantization {
    /// `transformers`' fine-grained FP8: `weight` in `F8E4M3` and `weight_scale_inv`, which multiplies despite its name, per block.
    FineGrainedFp8 { block: [i64; 2] },
    /// compressed-tensors' `float-quantized`: `weight` in `F8E4M3` and `weight_scale`.
    CompressedFloat(FloatStrategy),
    /// compressed-tensors' `pack-quantized` with 4 bits: `weight_packed`, eight values offset by 8 per `I32` along the input features, `weight_scale` per group, `weight_shape`, and when asymmetric `weight_zero_point`, offset and packed alike along the output features.
    CompressedPacked { group: Option<i64>, symmetric: bool },
    /// `AutoAWQ`'s `gemm` version: `qweight`, eight 4-bit values per `I32` along the output features in the order of [`AWQ_ORDER`], `[in, out / 8]`; `qzeros` packed alike, `[groups, out / 8]`; and `scales`, `[groups, out]`.
    Awq { group: Option<i64> },
    /// Symmetric GPTQ without activation order: `qweight`, eight 4-bit values per `I32` along the input features, `[in / 8, out]`, whose zero is 8; `scales`, `[groups, out]`; and `qzeros` and `g_idx`, which that leaves unread.
    Gptq { group: Option<i64> },
    /// A GGUF file's blocks: the ggml type of each tensor stored in blocks, by the name the importer gives it; for Llama, the heads of the query and key projections, whose rows llama.cpp interleaves; and the linear layers the model keeps quantized, by Singe's names, whose blocks the others dequantize.
    Gguf {
        types: BTreeMap<String, GgmlType>,
        heads: Option<[i64; 2]>,
        quantized: BTreeSet<String>,
    },
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value.get(name).filter(|value| !value.is_null())
}

fn text<'a>(value: &'a Value, name: &str) -> Option<&'a str> {
    field(value, name).and_then(Value::as_str)
}

fn pair(value: &Value, name: &str) -> Result<Option<[i64; 2]>> {
    let Some(list) = field(value, name) else {
        return Ok(None);
    };
    match list.as_array().map(Vec::as_slice) {
        Some([rows, columns]) => match (rows.as_i64(), columns.as_i64()) {
            (Some(rows), Some(columns)) if rows > 0 && columns > 0 => Ok(Some([rows, columns])),
            _ => Err(Error::unsupported(format!("`{name}` of {list}"))),
        },
        _ => Err(Error::unsupported(format!("`{name}` of {list}"))),
    }
}

/// Refuses modules left unquantized other than those that load dense anyway: the output head, and the encoders and projector in front of a multimodal model's decoder, by name or by a `re:` pattern of their prefix.
fn refuse_skipped(config: &Value, name: &str) -> Result<()> {
    const DENSE: &[&str] = &["audio_tower", "vision_tower", "multi_modal_projector"];

    let is_dense = |module: &str| {
        let module = module.strip_prefix("re:").unwrap_or(module);
        let module = module.strip_prefix("model.").unwrap_or(module);
        module.ends_with("lm_head") || DENSE.iter().any(|part| module.starts_with(part))
    };
    let skipped = field(config, name)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|module| !module.as_str().is_some_and(is_dense))
        .collect::<Vec<_>>();
    if skipped.is_empty() {
        Ok(())
    } else {
        Err(Error::unsupported(format!(
            "quantized checkpoints that leave {skipped:?} unquantized"
        )))
    }
}

impl StoredQuantization {
    /// Reads a `quantization_config`, or returns `None` for `BitNet`'s, which its model reads itself.
    ///
    /// # Errors
    ///
    /// Returns an error naming the method or setting Singe does not read.
    pub(crate) fn read(config: &Value) -> Result<Option<Self>> {
        let method = text(config, "quant_method").unwrap_or("none");
        match method {
            "bitnet" => Ok(None),
            "fp8" => {
                if text(config, "fmt").is_some_and(|format| format != "e4m3") {
                    return Err(Error::unsupported(
                        "fp8 checkpoints in a format other than e4m3",
                    ));
                }

                refuse_skipped(config, "modules_to_not_convert")?;
                let block = pair(config, "weight_block_size")?.ok_or_else(|| {
                    Error::unsupported("fp8 checkpoints without `weight_block_size`")
                })?;
                Ok(Some(Self::FineGrainedFp8 { block }))
            }
            "compressed-tensors" => Self::compressed(config).map(Some),
            "awq" | "gptq" => Self::packed(method, config).map(Some),
            "gguf" => {
                let types = field(config, "types")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .map(|(name, kind)| {
                        let kind = kind.as_str().unwrap_or_default();
                        GgmlType::from_name(kind)
                            .map(|kind| (name.clone(), kind))
                            .ok_or_else(|| Error::unsupported(format!("ggml type `{kind}`")))
                    })
                    .collect::<Result<_>>()?;
                Ok(Some(Self::Gguf {
                    types,
                    heads: pair(config, "permuted_heads")?,
                    quantized: BTreeSet::new(),
                }))
            }
            other => Err(Error::unsupported(format!(
                "checkpoints quantized with `{other}`"
            ))),
        }
    }

    /// Reads `AutoAWQ`'s and GPTQ's configs, which share `bits` and `group_size`, refusing what Singe does not convert: other than 4 bits, AWQ other than its `gemm` version or without zero points, and GPTQ with activation order, asymmetric zero points, or a quantized output head.
    fn packed(method: &str, config: &Value) -> Result<Self> {
        let bits = field(config, "bits")
            .or_else(|| field(config, "w_bit"))
            .and_then(Value::as_i64);
        if bits != Some(4) {
            return Err(Error::unsupported(format!(
                "{method} checkpoints of {bits:?} bits"
            )));
        }

        let group = match field(config, "group_size")
            .or_else(|| field(config, "q_group_size"))
            .and_then(Value::as_i64)
        {
            Some(-1) => None,
            Some(group) if group > 0 => Some(group),
            other => {
                return Err(Error::unsupported(format!(
                    "{method} checkpoints with a group size of {other:?}"
                )));
            }
        };
        if method == "awq" {
            refuse_skipped(config, "modules_to_not_convert")?;
            if text(config, "version").is_some_and(|version| !version.eq_ignore_ascii_case("gemm"))
            {
                return Err(Error::unsupported(
                    "awq checkpoints of a version other than `gemm`",
                ));
            }

            if field(config, "zero_point").and_then(Value::as_bool) == Some(false) {
                return Err(Error::unsupported("awq checkpoints without zero points"));
            }
            return Ok(Self::Awq { group });
        }

        for (setting, refused) in [
            ("desc_act", "activation order"),
            ("lm_head", "a quantized output head"),
        ] {
            if field(config, setting).and_then(Value::as_bool) == Some(true) {
                return Err(Error::unsupported(format!(
                    "gptq checkpoints with {refused}"
                )));
            }
        }

        if field(config, "sym").and_then(Value::as_bool) == Some(false) {
            return Err(Error::unsupported(
                "gptq checkpoints with asymmetric zero points",
            ));
        }
        Ok(Self::Gptq { group })
    }

    fn compressed(config: &Value) -> Result<Self> {
        refuse_skipped(config, "ignore")?;
        if field(config, "kv_cache_scheme").is_some() {
            return Err(Error::unsupported(
                "compressed-tensors with a quantized cache",
            ));
        }

        let groups = field(config, "config_groups")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::unsupported("compressed-tensors without `config_groups`"))?;
        let [group] = groups.values().collect::<Vec<_>>()[..] else {
            return Err(Error::unsupported(format!(
                "compressed-tensors with {} config groups",
                groups.len()
            )));
        };
        let targets = field(group, "targets").and_then(Value::as_array);
        if targets.is_none_or(|targets| targets.iter().any(|target| target != "Linear")) {
            return Err(Error::unsupported(
                "compressed-tensors groups that target other than `Linear`",
            ));
        }

        let weights = field(group, "weights")
            .ok_or_else(|| Error::unsupported("compressed-tensors without weight quantization"))?;
        let bits = field(weights, "num_bits").and_then(Value::as_i64);
        let kind = text(weights, "type");
        let strategy = text(weights, "strategy").unwrap_or("tensor");
        let group_size = field(weights, "group_size").and_then(Value::as_i64);
        let format = text(group, "format").or_else(|| text(config, "format"));
        match (format, kind, bits) {
            (Some("float-quantized"), Some("float"), Some(8)) => {
                let strategy = match strategy {
                    "tensor" => FloatStrategy::Tensor,
                    "channel" => FloatStrategy::Channel,
                    "block" => FloatStrategy::Block(pair(weights, "block_structure")?.ok_or_else(
                        || Error::unsupported("compressed-tensors blocks without a structure"),
                    )?),
                    other => {
                        return Err(Error::unsupported(format!(
                            "float-quantized weights with the `{other}` strategy"
                        )));
                    }
                };
                Ok(Self::CompressedFloat(strategy))
            }
            (Some("pack-quantized"), Some("int"), Some(4)) => {
                // `weight` order only quantizes in order of activation; `group` order stores a permutation Singe does not apply.
                if let Some(order) = text(weights, "actorder")
                    && order != "weight"
                {
                    return Err(Error::unsupported(format!(
                        "pack-quantized weights in `{order}` activation order"
                    )));
                }

                let group = match strategy {
                    "group" => Some(group_size.ok_or_else(|| {
                        Error::unsupported("grouped pack-quantized weights without a group size")
                    })?),
                    "channel" => None,
                    other => {
                        return Err(Error::unsupported(format!(
                            "pack-quantized weights with the `{other}` strategy"
                        )));
                    }
                };
                Ok(Self::CompressedPacked {
                    group,
                    symmetric: field(weights, "symmetric")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                })
            }
            _ => Err(Error::unsupported(format!(
                "compressed-tensors format {format:?} of {bits:?}-bit {kind:?} weights"
            ))),
        }
    }

    /// Returns how Singe stores every quantized linear weight, or `None` when each stores its own way, as [`StoredQuantization::layers`] gives.
    pub(crate) const fn scheme(&self) -> Option<QuantizationScheme> {
        Some(match *self {
            Self::FineGrainedFp8 {
                block: [_, columns],
            }
            | Self::CompressedFloat(FloatStrategy::Block([_, columns])) => {
                QuantizationScheme::Fp8 {
                    group: Some(columns),
                }
            }
            Self::CompressedFloat(FloatStrategy::Tensor | FloatStrategy::Channel) => {
                QuantizationScheme::Fp8 { group: None }
            }
            Self::CompressedPacked { group, symmetric } => QuantizationScheme::Int4 {
                group,
                zero_point: if symmetric {
                    ZeroPoint::None
                } else {
                    ZeroPoint::Integer
                },
            },
            Self::Awq { group } => QuantizationScheme::Int4 {
                group,
                zero_point: ZeroPoint::Integer,
            },
            Self::Gptq { group } => QuantizationScheme::Int4 {
                group,
                zero_point: ZeroPoint::None,
            },
            Self::Gguf { .. } => return None,
        })
    }

    /// Returns how Singe stores each weight that stores its own way, by its stored name without `.weight`: the linear weights of the decoder blocks, the token embeddings, and the output head.
    pub(crate) fn layers(&self) -> BTreeMap<String, QuantizationScheme> {
        /// The tables outside the blocks that keep a GGUF file's blocks.
        const TABLES: &[&str] = &["model.embed_tokens.weight", "lm_head.weight"];

        let Self::Gguf { types, .. } = self else {
            return BTreeMap::new();
        };
        types
            .iter()
            .filter(|(name, _)| name.contains(".layers.") || TABLES.contains(&name.as_str()))
            .filter_map(|(name, &kind)| {
                Some((
                    name.strip_suffix(".weight")?.to_owned(),
                    QuantizationScheme::of_ggml(kind)?,
                ))
            })
            .collect()
    }

    /// Rewrites `plan`, whose targets the model's rules gave Singe's layer names with the stored suffixes, into Singe's quantized layout.
    ///
    /// # Errors
    ///
    /// Returns an error if a quantized tensor's source is not a stored tensor, or a stored shape does not fit the format.
    pub(crate) fn rewrite(
        &self,
        mut plan: LoadPlan,
        checkpoint: &Checkpoint<'_>,
    ) -> Result<LoadPlan> {
        if let Self::Gguf {
            types,
            heads,
            quantized,
        } = self
        {
            return gguf_rewrite(plan, types, *heads, quantized);
        }

        for target in plan.targets() {
            let Some((layer, suffix)) = target.rsplit_once('.') else {
                continue;
            };
            let weight = format!("{layer}.weight");
            let scale = format!("{layer}.weight_scale");
            match (self, suffix) {
                (Self::FineGrainedFp8 { block }, "weight_scale_inv") => {
                    let strategy = FloatStrategy::Block(*block);
                    expand_scale(&mut plan, checkpoint, &target, &weight, scale, strategy)?;
                }
                (Self::CompressedFloat(strategy), "weight_scale") => {
                    expand_scale(&mut plan, checkpoint, &target, &weight, scale, *strategy)?;
                }
                (Self::CompressedPacked { .. }, "weight_packed") => {
                    convert(&mut plan, &target, weight, unpacked_values)?;
                }
                (Self::CompressedPacked { .. }, "weight_zero_point") => {
                    convert(&mut plan, &target, target.clone(), unpacked_zero_points)?;
                }
                (Self::Awq { .. }, "qweight") => {
                    convert(&mut plan, &target, weight, awq_values)?;
                }
                (Self::Gptq { .. }, "qweight") => {
                    convert(&mut plan, &target, weight, gptq_values)?;
                }
                (Self::Awq { .. }, "qzeros") => {
                    let zero_point = format!("{layer}.weight_zero_point");
                    convert(&mut plan, &target, zero_point, awq_zero_points)?;
                }
                (Self::Awq { .. } | Self::Gptq { .. }, "scales") => {
                    convert(&mut plan, &target, scale, |scale| {
                        scale.transpose(0, 1)?.contiguous()?.cast(DataType::F32)
                    })?;
                }
                // The values' shape is the layer's, which the model knows; a symmetric GPTQ checkpoint's zeros are all 8, and without activation order its `g_idx` is each input feature's group in order.
                (Self::CompressedPacked { .. }, "weight_shape")
                | (Self::Gptq { .. }, "qzeros" | "g_idx") => {
                    plan.remove(&target);
                }
                _ => {}
            }
        }
        Ok(plan)
    }
}

/// Takes `target`'s source out of `plan`, which must be one stored tensor, and returns that tensor's name.
fn stored(plan: &mut LoadPlan, target: &str) -> Result<String> {
    match plan.remove(target) {
        Some(TensorSource::Stored(name)) => Ok(name),
        _ => Err(Error::unsupported(format!(
            "quantized tensor `{target}` derived from other tensors"
        ))),
    }
}

/// Returns the output features of the layer whose values `plan` reads, unchanged, into `weight`.
fn rows(checkpoint: &Checkpoint<'_>, weight: &str, plan: &LoadPlan) -> Result<i64> {
    let Some(TensorSource::Stored(name)) = plan.source(weight) else {
        return Err(Error::invalid(format!(
            "a quantization scale without its stored weight `{weight}`"
        )));
    };
    checkpoint
        .get_shape(name)?
        .dimensions()
        .first()
        .copied()
        .ok_or_else(|| Error::invalid(format!("quantized weight `{weight}` of rank zero")))
}

/// Replaces `target`'s stored source in `plan` with `convert` of that tensor, under the name `name`.
fn convert(
    plan: &mut LoadPlan,
    target: &str,
    name: String,
    convert: impl Fn(&Tensor) -> SingeResult<Tensor> + Send + Sync + 'static,
) -> Result<()> {
    let stored = stored(plan, target)?;
    plan.insert(name, derived(stored, convert))?;
    Ok(())
}

/// Replaces the FP8 scale at `target` in `plan` with one scale per group of input features of each output of the layer whose values `plan` reads into `weight`, under the name `name`.
fn expand_scale(
    plan: &mut LoadPlan,
    checkpoint: &Checkpoint<'_>,
    target: &str,
    weight: &str,
    name: String,
    strategy: FloatStrategy,
) -> Result<()> {
    let rows = rows(checkpoint, weight, plan)?;
    convert(plan, target, name, move |scale| {
        expanded_scale(scale, strategy, rows)
    })
}

fn derived(
    name: String,
    derive: impl Fn(&Tensor) -> SingeResult<Tensor> + Send + Sync + 'static,
) -> TensorSource {
    TensorSource::Derived(Derivation::new(vec![name], move |inputs| {
        derive(&inputs[0])
    }))
}

/// Returns a stored FP8 scale as one scale per group of input features of each of `rows` outputs, `[rows, groups]`.
fn expanded_scale(scale: &Tensor, strategy: FloatStrategy, rows: i64) -> SingeResult<Tensor> {
    match strategy {
        FloatStrategy::Tensor => scale
            .reshape([1, 1])?
            .expand(Shape::create([rows, 1])?)?
            .contiguous(),
        FloatStrategy::Channel => scale.reshape([rows, 1]),
        FloatStrategy::Block([block, _]) => scale
            .repeat_interleave(block, 0)?
            .narrow(0, 0, rows)?
            .contiguous(),
    }
}

/// The 4-bit field of an AWQ word that holds each of its eight values in order (`awq_dequantize_torch` in vLLM's `tests/kernels/quantization/test_awq_triton.py`).
const AWQ_ORDER: &[i32] = &[0, 4, 1, 5, 2, 6, 3, 7];

/// Returns the eight 4-bit fields of each `I32` of `words`, low bits first, as `I32` values from 0 to 15 along a new last axis.
fn nibbles(words: &Tensor) -> SingeResult<Tensor> {
    nibbles_in(words, &[0, 1, 2, 3, 4, 5, 6, 7])
}

/// Returns the 4-bit fields `order` names of each `I32` of `words`, as [`nibbles`] does.
fn nibbles_in(words: &Tensor, order: &[i32]) -> SingeResult<Tensor> {
    let device = words.device();
    let mask = capture::scalar(device, 15_i32)?;
    let fields = order
        .iter()
        .map(|&index| {
            words
                .bitwise_right_shift(&capture::scalar(device, 4 * index)?)?
                .bitwise_and(&mask)
        })
        .collect::<SingeResult<Vec<_>>>()?;
    Tensor::stack(&fields, -1)
}

/// Packs `values`, `I32` `[rows, columns]` from 0 to 15 offset by 8, into signed 4-bit values two per `I8` byte, `[rows, columns / 2]`, the low nibble first.
fn signed_pairs(values: &Tensor) -> SingeResult<Tensor> {
    let &[rows, columns] = values.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "4-bit values of rank other than two",
        ));
    };
    let device = values.device();
    let pairs = values.reshape([rows, columns / 2, 2])?;
    let (low, high) = (pairs.narrow(2, 0, 1)?, pairs.narrow(2, 1, 1)?);
    // A low field `u` is the signed nibble of `u - 8` with its top bit flipped, and the high one's signed value is the byte's upper half.
    let low = low.bitwise_xor(&capture::scalar(device, 8_i32)?)?;
    let high = high
        .sub(&capture::scalar(device, 8_i32)?)?
        .mul(&capture::scalar(device, 16_i32)?)?;
    high.add(&low)?
        .reshape([rows, columns / 2])?
        .cast(DataType::I8)
}

/// Converts AWQ's `qweight`, `I32` `[in, out / 8]`, into signed 4-bit values offset by 8, packed two per `I8` byte along the input features, `[out, in / 2]`.
fn awq_values(packed: &Tensor) -> SingeResult<Tensor> {
    let &[input, words] = packed.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "awq values of rank other than two",
        ));
    };
    let values = nibbles_in(packed, AWQ_ORDER)?
        .reshape([input, 8 * words])?
        .transpose(0, 1)?
        .contiguous()?;
    signed_pairs(&values)
}

/// Converts AWQ's `qzeros`, `I32` `[groups, out / 8]`, into `I8` zero points offset by 8 like the values, `[out, groups]`.
fn awq_zero_points(packed: &Tensor) -> SingeResult<Tensor> {
    let &[groups, words] = packed.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "awq zero points of rank other than two",
        ));
    };
    nibbles_in(packed, AWQ_ORDER)?
        .reshape([groups, 8 * words])?
        .transpose(0, 1)?
        .sub(&capture::scalar(packed.device(), 8_i32)?)?
        .cast(DataType::I8)
}

/// Converts GPTQ's `qweight`, `I32` `[in / 8, out]` with input feature `8r + i` in bits `4i` of row `r`, into signed 4-bit values offset by its zero of 8, packed two per `I8` byte along the input features, `[out, in / 2]`.
fn gptq_values(packed: &Tensor) -> SingeResult<Tensor> {
    let &[words, output] = packed.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "gptq values of rank other than two",
        ));
    };
    let values = nibbles(packed)?.permute(&[1, 0, 2])?.contiguous()?;
    signed_pairs(&values.reshape([output, 8 * words])?)
}

/// Converts compressed-tensors' packed values, `I32` `[out, in / 8]` offset by 8, into signed 4-bit values packed two per `I8` byte, `[out, in / 2]`, the low nibble first.
fn unpacked_values(packed: &Tensor) -> SingeResult<Tensor> {
    let &[rows, words] = packed.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "packed values of rank other than two",
        ));
    };
    signed_pairs(&nibbles(packed)?.reshape([rows, 8 * words])?)
}

/// Converts compressed-tensors' packed zero points, `I32` `[out / 8, groups]` offset by 8 and packed along the outputs, into `I8` `[out, groups]`.
fn unpacked_zero_points(packed: &Tensor) -> SingeResult<Tensor> {
    let &[words, groups] = packed.shape().dimensions() else {
        return Err(SingeError::invalid_argument(
            "packed zero points of rank other than two",
        ));
    };
    nibbles(packed)?
        .transpose(1, 2)?
        .reshape([8 * words, groups])?
        .sub(&capture::scalar(packed.device(), 8_i32)?)?
        .cast(DataType::I8)
}

/// Rewrites `plan` for a GGUF file: each block tensor of a layer in `quantized` stays its `U8` rows of blocks, each other one becomes its dequantized weights, and the query and key rows of a model with `heads` return to `transformers`' order.
fn gguf_rewrite(
    mut plan: LoadPlan,
    types: &BTreeMap<String, GgmlType>,
    heads: Option<[i64; 2]>,
    quantized: &BTreeSet<String>,
) -> Result<LoadPlan> {
    for target in plan.targets() {
        let Some(TensorSource::Stored(name)) = plan.source(&target) else {
            continue;
        };
        let name = name.clone();
        let permuted = heads.and_then(|heads| gguf::permuted_heads(&name, heads));
        let kept = target
            .strip_suffix(".weight")
            .is_some_and(|layer| quantized.contains(layer));
        let decoded = match types.get(&name) {
            Some(kind) if !kept => Some(kind.block_format().ok_or_else(|| {
                Error::unsupported(format!("`{name}` in ggml type {}", kind.name()))
            })?),
            _ => None,
        };
        if permuted.is_none() && decoded.is_none() {
            continue;
        }

        plan.remove(&target);
        plan.insert(
            target,
            derived(name, move |tensor| {
                let tensor = match permuted {
                    Some(heads) => gguf::deinterleaved(tensor, heads)?,
                    None => tensor.clone(),
                };
                match decoded {
                    Some(format) => tensor.dequantize_ggml(format, DataType::F32),
                    None => Ok(tensor),
                }
            }),
        )?;
    }
    Ok(plan)
}
