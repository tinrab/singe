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
//! Embeddings and the output head load dense.
//!
//! Singe stores a quantized linear `{name}` as `{name}.weight`, its values `[out, in]`, or `[out, in / 2]` with two 4-bit values per byte along the input features, the low nibble first; `{name}.weight_scale`, an `F32` scale per group of input features of each output, `[out, in / group]`; and for asymmetric integers `{name}.weight_zero_point`, a zero point of the scale's shape, `I8`, or `F32` for the formats that store a minimum per group, as GGUF's K-quants do.
//! A weight is `(value - zero_point) * scale`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use singe::{
    DataType, Device, Error as SingeError, Result as SingeResult, Shape, Tensor,
    graph::capture,
    nn::{
        Checkpoint, Derivation, LoadPlan, TensorSource,
        checkpoint::gguf::{GgmlBlocks, GgmlType},
    },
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
    /// An `F32` zero point, a group's minimum over its scale, for the formats that store a minimum per group.
    Float,
}

/// How a model stores a quantized linear weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "values")]
pub enum QuantizationScheme {
    /// `F8E4M3` values with a scale per `group` input features, or per output feature without a group.
    Fp8 { group: Option<i64> },
    /// `I8` values, signed, or unsigned below 64 with a floating zero point, with a scale per `group` input features, or per output feature without a group.
    Int8 {
        group: Option<i64>,
        #[serde(default)]
        zero_point: ZeroPoint,
    },
    /// 4-bit values packed two per byte, signed in an `I8` byte, or unsigned in a `U8` byte with a floating zero point, with a scale per `group` input features, or per output feature without a group.
    Int4 {
        group: Option<i64>,
        #[serde(default)]
        zero_point: ZeroPoint,
    },
}

impl QuantizationScheme {
    /// Returns the input features each scale covers, or `None` for one scale per output feature.
    #[must_use]
    pub const fn group(self) -> Option<i64> {
        match self {
            Self::Fp8 { group } | Self::Int8 { group, .. } | Self::Int4 { group, .. } => group,
        }
    }

    /// Returns whether the weight has a zero point per group, and of which type.
    #[must_use]
    pub const fn zero_point(self) -> ZeroPoint {
        match self {
            Self::Fp8 { .. } => ZeroPoint::None,
            Self::Int8 { zero_point, .. } | Self::Int4 { zero_point, .. } => zero_point,
        }
    }

    /// Returns the number of groups each output feature's `input` features split into.
    ///
    /// # Errors
    ///
    /// Returns an error if the group size does not divide `input`.
    pub fn groups(self, input: i64) -> SingeResult<i64> {
        let group = self.group().unwrap_or(input);
        if group <= 0 || input % group != 0 {
            return Err(SingeError::invalid_argument(format!(
                "quantization groups of {group} do not divide {input} input features"
            )));
        }
        Ok(input / group)
    }

    /// Returns how Singe stores a linear weight a GGUF file stores as `ggml_type`, or `None` for a floating type, which stays dense.
    #[must_use]
    pub const fn of_ggml(ggml_type: GgmlType) -> Option<Self> {
        Some(match ggml_type {
            GgmlType::Q8_0 | GgmlType::Q5_0 => Self::Int8 {
                group: Some(32),
                zero_point: ZeroPoint::None,
            },
            GgmlType::Q6K => Self::Int8 {
                group: Some(16),
                zero_point: ZeroPoint::None,
            },
            GgmlType::Q5_1 | GgmlType::Q5K => Self::Int8 {
                group: Some(32),
                zero_point: ZeroPoint::Float,
            },
            GgmlType::Q4_0 => Self::Int4 {
                group: Some(32),
                zero_point: ZeroPoint::None,
            },
            GgmlType::Q4_1 | GgmlType::Q4K => Self::Int4 {
                group: Some(32),
                zero_point: ZeroPoint::Float,
            },
            _ => return None,
        })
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

/// Refuses modules left unquantized other than the output head, which the decoders keep in the activation type anyway.
fn refuse_skipped(config: &Value, name: &str) -> Result<()> {
    let skipped = field(config, name)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|module| module.as_str() != Some("lm_head"))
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

    /// Returns how Singe stores each linear weight of the decoder blocks that stores its own way, by its stored name without `.weight`.
    pub(crate) fn layers(&self) -> BTreeMap<String, QuantizationScheme> {
        let Self::Gguf { types, .. } = self else {
            return BTreeMap::new();
        };
        types
            .iter()
            .filter(|(name, _)| name.contains(".layers."))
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

/// Rewrites `plan` for a GGUF file: each block tensor a layer in `quantized` reads becomes its values, scales, and zero points, each other one its dequantized weights, and the query and key rows of a model with `heads` return to `transformers`' order.
fn gguf_rewrite(
    mut plan: LoadPlan,
    types: &BTreeMap<String, GgmlType>,
    heads: Option<[i64; 2]>,
    quantized: &BTreeSet<String>,
) -> Result<LoadPlan> {
    /// The parts of a quantized layer, each a derivation of the same blocks.
    const PARTS: &[(&str, BlockPart)] = &[
        ("weight", Blocks::values),
        ("weight_scale", |blocks, _, device| blocks.scales(device)),
        ("weight_zero_point", |blocks, _, device| {
            blocks.zero_points(device)
        }),
    ];

    for target in plan.targets() {
        let Some(TensorSource::Stored(name)) = plan.source(&target) else {
            continue;
        };
        let name = name.clone();
        let permuted = heads.and_then(|heads| gguf::permuted_heads(&name, heads));
        let Some(&kind) = types.get(&name) else {
            if let Some(heads) = permuted {
                plan.remove(&target);
                plan.insert(
                    target,
                    derived(name, move |tensor| gguf::deinterleaved(tensor, heads)),
                )?;
            }

            continue;
        };

        plan.remove(&target);
        let layer = target
            .strip_suffix(".weight")
            .filter(|layer| quantized.contains(*layer));
        let (Some(layer), Some(scheme)) = (layer, QuantizationScheme::of_ggml(kind)) else {
            plan.insert(
                target,
                derived(name, move |tensor| {
                    Blocks::read(tensor, kind, permuted)?.dequantized(tensor.device())
                }),
            )?;
            continue;
        };

        let parts = if scheme.zero_point() == ZeroPoint::None {
            &PARTS[..2]
        } else {
            PARTS
        };
        let decoded = DecodedBlocks::new(kind, permuted, parts.len());
        for &(suffix, part) in parts {
            let decoded = decoded.clone();
            plan.insert(
                format!("{layer}.{suffix}"),
                derived(name.clone(), move |tensor| {
                    part(&*decoded.get(tensor)?, scheme, tensor.device())
                }),
            )?;
        }
    }
    Ok(plan)
}

/// A GGUF block tensor that several derivations read, taken apart once by the first and kept until the last has read it.
#[derive(Clone)]
struct DecodedBlocks {
    kind: GgmlType,
    permuted: Option<i64>,
    kept: Arc<Mutex<(Option<Arc<Blocks>>, usize)>>,
}

impl DecodedBlocks {
    fn new(kind: GgmlType, permuted: Option<i64>, readers: usize) -> Self {
        Self {
            kind,
            permuted,
            kept: Arc::new(Mutex::new((None, readers))),
        }
    }

    fn get(&self, tensor: &Tensor) -> SingeResult<Arc<Blocks>> {
        let mut kept = self
            .kept
            .lock()
            .map_err(|_| SingeError::invalid_argument("decoded ggml blocks poisoned"))?;
        let blocks = match &kept.0 {
            Some(blocks) => Arc::clone(blocks),
            None => Arc::new(Blocks::read(tensor, self.kind, self.permuted)?),
        };
        kept.1 = kept.1.saturating_sub(1);
        kept.0 = (kept.1 > 0).then(|| Arc::clone(&blocks));
        drop(kept);
        Ok(blocks)
    }
}

/// Reads one stored tensor of a quantized linear layer from its decoded blocks.
type BlockPart = fn(&Blocks, QuantizationScheme, Device) -> SingeResult<Tensor>;

/// A GGUF block tensor `[rows, row bytes]` taken apart into `rows` rows of `columns` weights.
struct Blocks {
    rows: usize,
    columns: usize,
    decoded: GgmlBlocks,
}

impl Blocks {
    /// Reads `tensor`, the blocks of `kind`, onto the host and takes them apart, in `transformers`' row order for a projection of `permuted` heads.
    fn read(tensor: &Tensor, kind: GgmlType, permuted: Option<i64>) -> SingeResult<Self> {
        let &[rows, _] = tensor.shape().dimensions() else {
            return Err(SingeError::invalid_argument(
                "ggml blocks of rank other than two",
            ));
        };
        let rows = usize::try_from(rows).map_err(|_| SingeError::out_of_range("ggml rows"))?;
        let bytes = tensor.to_vec::<u8>()?;
        let mut blocks = kind.split(&bytes)?;
        let columns = blocks.values.len() / rows.max(1);
        if let Some(heads) = permuted {
            let heads = usize::try_from(heads).map_err(|_| SingeError::out_of_range("heads"))?;
            let order = gguf::deinterleaved_rows(rows, heads);
            let groups = columns / blocks.group;
            blocks.values = gathered(&blocks.values, &order, columns);
            blocks.scales = gathered(&blocks.scales, &order, groups);
            blocks.zero_points = blocks
                .zero_points
                .map(|points| gathered(&points, &order, groups));
        }
        Ok(Self {
            rows,
            columns,
            decoded: blocks,
        })
    }

    fn groups(&self) -> usize {
        self.columns / self.decoded.group
    }

    fn shape(&self, columns: usize) -> SingeResult<Shape> {
        let dimension =
            |size: usize| i64::try_from(size).map_err(|_| SingeError::out_of_range("ggml shape"));
        Shape::create([dimension(self.rows)?, dimension(columns)?])
    }

    /// Returns the values as `scheme` stores them: `I8`, or 4-bit pairs in one byte, the low nibble first, `I8` for signed values and `U8` for those with a zero point.
    fn values(&self, scheme: QuantizationScheme, device: Device) -> SingeResult<Tensor> {
        let shape = |columns| self.shape(columns);
        match scheme {
            QuantizationScheme::Int4 { zero_point, .. } => {
                let pairs = self
                    .decoded
                    .values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[low, high]| (low.cast_unsigned() & 0xF) | (high.cast_unsigned() << 4));
                if zero_point == ZeroPoint::None {
                    let packed = pairs.map(u8::cast_signed).collect::<Vec<_>>();
                    Tensor::from_vec(device, shape(self.columns / 2)?, packed)
                } else {
                    let packed = pairs.collect::<Vec<_>>();
                    Tensor::from_vec(device, shape(self.columns / 2)?, packed)
                }
            }
            _ => Tensor::from_vec(device, shape(self.columns)?, self.decoded.values.clone()),
        }
    }

    fn scales(&self, device: Device) -> SingeResult<Tensor> {
        Tensor::from_vec(
            device,
            self.shape(self.groups())?,
            self.decoded.scales.clone(),
        )
    }

    fn zero_points(&self, device: Device) -> SingeResult<Tensor> {
        let points = self.decoded.zero_points.clone().ok_or_else(|| {
            SingeError::invalid_argument("zero points of ggml blocks without minimums")
        })?;
        Tensor::from_vec(device, self.shape(self.groups())?, points)
    }

    fn dequantized(&self, device: Device) -> SingeResult<Tensor> {
        let blocks = &self.decoded;
        let weights = blocks
            .values
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                let group = index / blocks.group;
                let zero_point = blocks
                    .zero_points
                    .as_ref()
                    .map_or(0.0, |points| points[group]);
                (f32::from(value) - zero_point) * blocks.scales[group]
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(device, self.shape(self.columns)?, weights)
    }
}

/// Returns `values`, rows of `width`, in the row order `order` gives.
fn gathered<T: Copy>(values: &[T], order: &[usize], width: usize) -> Vec<T> {
    order
        .iter()
        .flat_map(|&row| &values[row * width..(row + 1) * width])
        .copied()
        .collect()
}
