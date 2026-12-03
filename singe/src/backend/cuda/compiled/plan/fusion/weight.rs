//! The dequantized weights generated matmuls and grouped matmuls compute as they load them, and which matmuls run as generated kernels.

use std::{
    collections::{HashMap, HashSet},
    hash::BuildHasher,
};

use crate::{
    backend::{
        cuda::{
            compiled::plan::lowering::{CudaGraphProvider, LoweringPlan},
            provider_selection::{KernelChoice, Operand, matmul_kernel},
            tuning::{TunedChoice, TunedWay, TuningRecordSet, weight_key},
        },
        kernel_lowering::WordView,
        registry::{
            GgmlQuantizationAttributes, Operation, OperationAttributes, PackedFormat,
            QuantizationAttributes,
        },
        spec,
    },
    data_type::DataType,
    error::Result,
    graph::ir::{Graph, ValueId},
};

/// How a fused weight's stored tensors give its values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightDecoding {
    /// Values, a scale, and an optional zero point, as `dequantize` reads them.
    Affine {
        quantized: ValueId,
        scale: ValueId,
        zero_point: Option<ValueId>,
        attributes: QuantizationAttributes,
    },
    /// Rows of blocks, as `dequantize_ggml` reads them; with `words`, the kernel reads them a second time through that view.
    Ggml {
        blocks: ValueId,
        attributes: GgmlQuantizationAttributes,
        words: Option<WordView>,
    },
}

/// A matmul's right operand computed by a dequantization the kernel performs as it reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DequantizedWeight {
    pub decoding: WeightDecoding,
    /// The type a cast converts the dequantized weight to before the product.
    pub rounded: Option<DataType>,
    pub transposed: bool,
    /// The dequantization, cast, and transpose, which the fused matmul replaces.
    members: Vec<ValueId>,
}

impl DequantizedWeight {
    /// Returns the dequantization and the casts and transposes after it, which the fused matmul replaces.
    #[must_use]
    pub fn members(&self) -> &[ValueId] {
        &self.members
    }

    #[must_use]
    pub fn members_with(&self, matmul: ValueId) -> Vec<ValueId> {
        self.members.iter().copied().chain([matmul]).collect()
    }

    /// Returns the stored tensors the dequantization reads, in the order the fused kernel takes them.
    #[must_use]
    pub fn inputs(&self) -> Vec<ValueId> {
        match self.decoding {
            WeightDecoding::Affine {
                quantized,
                scale,
                zero_point,
                ..
            } => [quantized, scale].into_iter().chain(zero_point).collect(),
            WeightDecoding::Ggml { blocks, words, .. } => {
                let views = if words.is_some() { 2 } else { 1 };
                vec![blocks; views]
            }
        }
    }
}

/// Returns the matmuls of `ir` whose right operand a dequantization feeds alone and that run as generated kernels reading it compressed, with their weights; the members are nodes lowering skips.
///
/// # Errors
///
/// Returns an error if the graph's metadata is missing.
pub fn dequantized_weights<S: BuildHasher, T: BuildHasher>(
    ir: &Graph,
    execution_order: &[ValueId],
    users: &HashMap<ValueId, Vec<ValueId>, S>,
    graph_outputs: &HashSet<ValueId, T>,
    lowering_plan: &LoweringPlan,
    library_matmuls: Option<&HashSet<ValueId>>,
    records: Option<&TuningRecordSet>,
    tensor_cores: bool,
) -> Result<HashMap<ValueId, DequantizedWeight>> {
    let mut weights = HashMap::new();
    for (matmul, weight) in fusible_weights(ir, execution_order, users, graph_outputs)? {
        let fused = fused(
            ir,
            matmul,
            &weight,
            lowering_plan,
            library_matmuls,
            records,
            tensor_cores,
        )?;
        if fused {
            weights.insert(matmul, weight);
        }
    }
    Ok(weights)
}

pub fn fusible_weights<S: BuildHasher, T: BuildHasher>(
    ir: &Graph,
    execution_order: &[ValueId],
    users: &HashMap<ValueId, Vec<ValueId>, S>,
    graph_outputs: &HashSet<ValueId, T>,
) -> Result<Vec<(ValueId, DequantizedWeight)>> {
    chained_weights(
        ir,
        execution_order,
        users,
        graph_outputs,
        Operation::MatMul,
        2,
    )
}

pub fn grouped_weights<S: BuildHasher, T: BuildHasher>(
    ir: &Graph,
    execution_order: &[ValueId],
    users: &HashMap<ValueId, Vec<ValueId>, S>,
    graph_outputs: &HashSet<ValueId, T>,
) -> Result<Vec<(ValueId, DequantizedWeight)>> {
    let weights = chained_weights(
        ir,
        execution_order,
        users,
        graph_outputs,
        Operation::GroupedMatMul,
        3,
    )?;
    Ok(weights
        .into_iter()
        .filter(|(_, weight)| {
            let WeightDecoding::Affine { attributes, .. } = weight.decoding else {
                return false;
            };
            let decoded = weight
                .rounded
                .or(attributes.data_type)
                .unwrap_or(DataType::F32);
            weight.transposed
                && attributes.block_size.is_some()
                && matches!(attributes.packed, None | Some(PackedFormat::Int4))
                && matches!(decoded, DataType::F32 | DataType::F16 | DataType::Bf16)
        })
        .collect())
}

fn chained_weights<S: BuildHasher, T: BuildHasher>(
    ir: &Graph,
    execution_order: &[ValueId],
    users: &HashMap<ValueId, Vec<ValueId>, S>,
    graph_outputs: &HashSet<ValueId, T>,
    product: Operation,
    rank: i64,
) -> Result<Vec<(ValueId, DequantizedWeight)>> {
    let mut weights = Vec::new();
    for &id in execution_order {
        let Ok(operation) = ir.required_operation_for_value(id) else {
            continue;
        };
        let Some(decoding) = decoding(
            ir,
            operation.opcode(),
            operation.attributes(),
            operation.inputs(),
            rank,
        )?
        else {
            continue;
        };
        let Some((matmul, weight)) =
            weight_matmul(ir, users, graph_outputs, id, decoding, product, rank)?
        else {
            continue;
        };
        // Blocks run along the contraction: the input features of a weight the matmul reads transposed.
        let along_contraction = match &weight.decoding {
            WeightDecoding::Affine { attributes, .. } => {
                attributes.block_size.is_none()
                    || attributes.axis.map(|axis| axis.rem_euclid(rank))
                        == Some(rank - 2 + i64::from(weight.transposed))
            }
            WeightDecoding::Ggml { .. } => weight.transposed,
        };
        if along_contraction {
            weights.push((matmul, weight));
        }
    }
    Ok(weights)
}

/// Returns how a dequantization of `inputs` decodes a weight of `rank` axes the fused kernel can read, or `None` for another operation or one it cannot.
fn decoding(
    ir: &Graph,
    opcode: Option<Operation>,
    attributes: &OperationAttributes,
    inputs: &[ValueId],
    rank: i64,
) -> Result<Option<WeightDecoding>> {
    match (opcode, inputs) {
        (Some(Operation::Dequantize), &[quantized, scale, ref zero_point @ ..]) => {
            let Some(&attributes) = attributes.quantization() else {
                return Ok(None);
            };
            let zero_point = zero_point.first().copied();
            let zero_point_type = zero_point
                .map(|zero_point| ir.required_value_data_type(zero_point))
                .transpose()?;
            if ir.required_value_shape(quantized)?.rank() != rank
                || !spec::can_dequantize(
                    ir.required_value_data_type(quantized)?,
                    attributes.packed.is_some(),
                    zero_point.is_some(),
                )
                || !spec::is_dequantized_type(ir.required_value_data_type(scale)?)
                || zero_point_type.is_some_and(|data_type| !spec::is_zero_point_type(data_type))
            {
                return Ok(None);
            }

            Ok(Some(WeightDecoding::Affine {
                quantized,
                scale,
                zero_point,
                attributes,
            }))
        }
        (Some(Operation::DequantizeGgml), &[blocks]) => {
            let Some(&attributes) = attributes.ggml_quantization() else {
                return Ok(None);
            };
            if rank != 2 || ir.required_value_shape(blocks)?.rank() != 2 {
                return Ok(None);
            }

            let words = WordView::get(attributes.format, ir.required_value_layout(blocks)?);
            Ok(Some(WeightDecoding::Ggml {
                blocks,
                attributes,
                words,
            }))
        }
        _ => Ok(None),
    }
}

/// Follows dequantization `id`'s only reader through at most one cast and one transpose of the last two of `rank` axes to the `product` whose second operand they compute, and returns that product and the weight `decoding` gives it.
fn weight_matmul<S: BuildHasher, T: BuildHasher>(
    ir: &Graph,
    users: &HashMap<ValueId, Vec<ValueId>, S>,
    graph_outputs: &HashSet<ValueId, T>,
    id: ValueId,
    decoding: WeightDecoding,
    product: Operation,
    rank: i64,
) -> Result<Option<(ValueId, DequantizedWeight)>> {
    let mut members = vec![id];
    let (mut rounded, mut transposed) = (None, false);
    let mut current = id;
    loop {
        let (&[reader], false) = (
            users.get(&current).map_or(&[][..], Vec::as_slice),
            graph_outputs.contains(&current),
        ) else {
            return Ok(None);
        };
        let next = ir.required_operation_for_value(reader)?;
        match (next.opcode(), next.attributes()) {
            (Some(Operation::Cast), &OperationAttributes::Cast(data_type)) if rounded.is_none() => {
                rounded = Some(data_type);
            }
            (Some(Operation::Transpose), attributes) if !transposed => {
                let Some(transpose) = attributes.transpose() else {
                    return Ok(None);
                };
                let mut dims = [transpose.dim0, transpose.dim1].map(|dim| dim.rem_euclid(rank));
                dims.sort_unstable();
                if dims != [rank - 2, rank - 1] {
                    return Ok(None);
                }

                transposed = true;
            }
            (Some(opcode), _) if opcode == product && next.inputs().get(1) == Some(&current) => {
                return Ok(Some((
                    reader,
                    DequantizedWeight {
                        decoding,
                        rounded,
                        transposed,
                        members,
                    },
                )));
            }
            _ => return Ok(None),
        }

        members.push(reader);
        current = reader;
    }
}

/// The most rows a quantized matmul of single-precision factors reads its weight compressed for without tuning, as llama.cpp's and transformers' GEMV paths take a decode step of up to 8 rows.
const FUSED_ROWS: i64 = 8;

/// The most rows a quantized matmul of half-precision factors reads its weight compressed for without tuning on a GPU with tensor cores: up to 8 as dot products, then on tensor cores.
const FUSED_MMA_ROWS: i64 = 32;

/// Whether matmul `id` of dequantized `weight` runs fused, reading the weight compressed: a program's choice, else a tuning record of the weight, else a step of up to `FUSED_ROWS` rows, or `FUSED_MMA_ROWS` in half precision where the GPU has `tensor_cores`, whose product costs less than dequantizing the whole weight first.
fn fused(
    ir: &Graph,
    id: ValueId,
    weight: &DequantizedWeight,
    lowering_plan: &LoweringPlan,
    library_matmuls: Option<&HashSet<ValueId>>,
    records: Option<&TuningRecordSet>,
    tensor_cores: bool,
) -> Result<bool> {
    if !lowering_plan.should_try_provider(id, CudaGraphProvider::Kernel) {
        return Ok(false);
    }

    if let Some(library_matmuls) = library_matmuls {
        return Ok(!library_matmuls.contains(&id));
    }

    let records = records.filter(|records| !records.is_empty());
    if let Some(records) = records {
        let key = weight_key(ir, &weight.members_with(id))?;
        if records.get(&key) == Some(TunedChoice::Way(TunedWay::Generated)) {
            records.note_used();
            return Ok(true);
        }
    }

    let operation = ir.required_operation_for_value(id)?;
    let rows = match operation.inputs().first() {
        Some(&lhs) => {
            let shape = ir.required_value_shape(lhs)?;
            let dimensions = shape.dimensions();
            dimensions[..dimensions.len().saturating_sub(1)]
                .iter()
                .product::<i64>()
        }
        None => return Ok(false),
    };
    let half = matches!(
        ir.required_value_data_type(id)?,
        DataType::F16 | DataType::Bf16
    );
    let limit = if half && tensor_cores {
        FUSED_MMA_ROWS
    } else {
        FUSED_ROWS
    };
    if rows <= limit {
        return Ok(true);
    }

    if records.is_some() {
        return Ok(false);
    }

    generated(ir, id, lowering_plan, None)
}

/// Returns whether matmul `id` runs as a generated kernel: the lowering policy allows no library for it, or provider tuning, measuring its operands now when it has not, chose the generated kernel over the libraries.
pub fn generated(
    ir: &Graph,
    id: ValueId,
    lowering_plan: &LoweringPlan,
    library_matmuls: Option<&HashSet<ValueId>>,
) -> Result<bool> {
    let operation = ir.required_operation_for_value(id)?;
    let &[lhs, rhs] = operation.inputs() else {
        return Ok(false);
    };
    if !lowering_plan.should_try_provider(id, CudaGraphProvider::Kernel) {
        return Ok(false);
    }

    // A program decides which matmuls its libraries run before it plans fusion.
    if let Some(library_matmuls) = library_matmuls {
        return Ok(!library_matmuls.contains(&id));
    }

    if ![
        CudaGraphProvider::Cublas,
        CudaGraphProvider::CublasLt,
        CudaGraphProvider::CudnnBackend,
    ]
    .iter()
    .any(|&provider| lowering_plan.should_try_provider(id, provider))
    {
        return Ok(true);
    }

    let operand = |value: ValueId| -> Result<Operand<'_>> {
        Ok(Operand {
            data_type: ir.required_value_data_type(value)?,
            layout: ir.required_value_layout(value)?,
        })
    };
    let (lhs, rhs) = (operand(lhs)?, operand(rhs)?);
    if lhs.data_type != rhs.data_type {
        return Ok(false);
    }
    Ok(matmul_kernel(lhs, rhs) == KernelChoice::General)
}
