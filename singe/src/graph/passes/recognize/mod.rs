pub mod attention;

use std::{collections::HashMap, f64::consts};

use crate::{
    backend::registry::{LayerNormalizationAttributes, Operation, OperationAttributes},
    data_type::DataType,
    error::{Error, Result},
    graph::{
        Graph,
        ir::ValueId,
        node::{Node, NodeKind, NodeRef},
        passes::{fold::constant_input, remap::remapped_node},
    },
    scalar::Scalar,
};

// Rewrites primitive spellings of row operations and activations as the operations, so imported and ported models reach their kernels:
// - `x · rsqrt(mean(x², -1) + ε)` and `x / sqrt(mean(x², -1) + ε)` become `rms_norm(x)`;
// - the same of `x − mean(x, -1)` becomes `layer_norm(x)`;
// - `exp(a) / sum(exp(a), d)` becomes `softmax(a, d)`, and `a − log(sum(exp(a), d))` becomes `log_softmax(a, d)`, where `a` is `x` or `x − max(x, d)`;
// - `0.5 · x · (1 + erf(x / √2))` becomes `gelu_exact(x)`, its tanh approximation `gelu(x)`, and `x · sigmoid(x)` becomes `silu(x)`.
// Weights and biases stay separate multiplications and additions, which fusion runs in the row kernel's epilogue.
// The matched intermediates stay, and the dead-node pruning after the passes removes those nothing else reads.
pub fn recognize_operations(graph: &Graph) -> Result<(Graph, Vec<(ValueId, ValueId)>)> {
    let mut id_map = HashMap::with_capacity(graph.node_count());
    let mut nodes = Vec::with_capacity(graph.node_count());
    let mut changed = false;
    for index in 0..graph.node_count() {
        let id = ValueId::new(index);
        let node = graph.required_node(id)?;
        let new_id = match recognized(graph, id, &node) {
            Some(operation) => {
                changed = true;
                let input = id_map
                    .get(&operation.input())
                    .copied()
                    .ok_or_else(|| Error::missing_node("recognize operations"))?;
                push(&mut nodes, node.with_kind(operation.kind(input, &node)))
            }
            None => push(&mut nodes, remapped_node(&node, &id_map)?),
        };
        id_map.insert(id, new_id);
    }

    if !changed {
        return Ok((graph.clone(), Vec::new()));
    }

    let remapped = graph.remapped_node_pairs(&id_map)?;
    Ok((Graph::from_retained_nodes(graph, &id_map, nodes)?, remapped))
}

fn push(nodes: &mut Vec<Node>, node: Node) -> ValueId {
    nodes.push(node);
    ValueId::new(nodes.len() - 1)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Recognized {
    RmsNorm { input: ValueId, eps: f32 },
    LayerNorm { input: ValueId, eps: f32 },
    Softmax { input: ValueId, dim: i64 },
    LogSoftmax { input: ValueId, dim: i64 },
    Gelu { input: ValueId },
    GeluExact { input: ValueId },
    Silu { input: ValueId },
}

impl Recognized {
    const fn input(self) -> ValueId {
        match self {
            Self::RmsNorm { input, .. }
            | Self::LayerNorm { input, .. }
            | Self::Softmax { input, .. }
            | Self::LogSoftmax { input, .. }
            | Self::Gelu { input }
            | Self::GeluExact { input }
            | Self::Silu { input } => input,
        }
    }

    fn kind(self, input: ValueId, node: &NodeRef<'_>) -> NodeKind {
        let (operation, attributes) = match self {
            Self::RmsNorm { eps, .. } | Self::LayerNorm { eps, .. } => (
                if matches!(self, Self::RmsNorm { .. }) {
                    Operation::RmsNorm
                } else {
                    Operation::LayerNorm
                },
                OperationAttributes::LayerNormalization(LayerNormalizationAttributes {
                    normalized_shape: node
                        .output_shape()
                        .dimensions()
                        .last()
                        .copied()
                        .into_iter()
                        .collect(),
                    has_weight: false,
                    has_bias: false,
                    eps,
                }),
            ),
            Self::Softmax { dim, .. } => (Operation::Softmax, OperationAttributes::Dimension(dim)),
            Self::LogSoftmax { dim, .. } => {
                (Operation::LogSoftmax, OperationAttributes::Dimension(dim))
            }
            Self::Gelu { .. } => (Operation::Gelu, OperationAttributes::None),
            Self::GeluExact { .. } => (Operation::GeluExact, OperationAttributes::None),
            Self::Silu { .. } => (Operation::Silu, OperationAttributes::None),
        };
        NodeKind::operation_invocation(operation, attributes, vec![input])
    }
}

// The operation `node` spells, when its input has the node's floating-point type and shape.
fn recognized(graph: &Graph, id: ValueId, node: &NodeRef<'_>) -> Option<Recognized> {
    if !node.output_data_type().is_float() || node.output_shape().rank() == 0 {
        return None;
    }

    let operation = normalization(graph, node)
        .or_else(|| softmax(graph, node))
        .or_else(|| silu(graph, node))
        .or_else(|| gelu(graph, id))?;
    let input = graph.node(operation.input())?;
    (input.output_data_type() == node.output_data_type()
        && input.output_shape() == node.output_shape())
    .then_some(operation)
}

// `x · rsqrt(v + ε)`, `x · (1 / sqrt(v + ε))`, or `x / sqrt(v + ε)` with `v = mean(x², -1)`, which is layer norm of `y` when `x = y − mean(y, -1)`.
fn normalization(graph: &Graph, node: &NodeRef<'_>) -> Option<Recognized> {
    let [left, right] = binary(graph, node)?;
    let (input, variance) = match node.operation()? {
        Operation::Mul => [(left, right), (right, left)]
            .into_iter()
            .find_map(|(input, scale)| Some((input, inverse_root(graph, scale)?)))?,
        Operation::Div => (left, root(graph, right)?),
        _ => return None,
    };
    let (variance, eps) = added_scalar(graph, variance)?;
    let squared = last_axis_mean(graph, variance)?;
    if square_of(graph, squared)? != input {
        return None;
    }

    let eps = f32_value(eps)?;
    let centered = graph.node(input)?;
    if centered.operation() == Some(Operation::Sub)
        && let Some([value, mean]) = binary(graph, &centered)
        && last_axis_mean(graph, mean) == Some(value)
    {
        return Some(Recognized::LayerNorm { input: value, eps });
    }
    Some(Recognized::RmsNorm { input, eps })
}

// `exp(a) / sum(exp(a), d)` or `a − log(sum(exp(a), d))`, reading through `a = x − max(x, d)`.
fn softmax(graph: &Graph, node: &NodeRef<'_>) -> Option<Recognized> {
    let [left, right] = binary(graph, node)?;
    match node.operation()? {
        Operation::Div => {
            let (exponentials, dim) = kept_sum(graph, right)?;
            if exponentials != left {
                return None;
            }

            let shifted = unary(graph, left, Operation::Exp)?;
            let input = unshifted(graph, shifted, dim);
            Some(Recognized::Softmax { input, dim })
        }
        Operation::Sub => {
            let (exponentials, dim) = kept_sum(graph, unary(graph, right, Operation::Log)?)?;
            if unary(graph, exponentials, Operation::Exp)? != left {
                return None;
            }

            let input = unshifted(graph, left, dim);
            Some(Recognized::LogSoftmax { input, dim })
        }
        _ => None,
    }
}

// `x · sigmoid(x)`, in either order.
fn silu(graph: &Graph, node: &NodeRef<'_>) -> Option<Recognized> {
    if node.operation()? != Operation::Mul {
        return None;
    }

    let [left, right] = binary(graph, node)?;
    [(left, right), (right, left)]
        .into_iter()
        .find_map(|(input, gate)| {
            (unary(graph, gate, Operation::Sigmoid)? == input).then_some(Recognized::Silu { input })
        })
}

// `0.5 · x · (1 + erf(x / √2))` or `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))`, with the factors in any order and grouping.
fn gelu(graph: &Graph, id: ValueId) -> Option<Recognized> {
    let mut factors = Vec::new();
    product(graph, id, None, PRODUCT_DEPTH, &mut factors)?;
    factors.iter().find_map(|&term| {
        let (input, exact) = gelu_term(graph, term)?;
        // A second pass keeps `x` whole, should `x` itself be a product.
        let mut rest = Vec::new();
        let scale = product(graph, id, Some(input), PRODUCT_DEPTH, &mut rest)?;
        let position = rest.iter().position(|&factor| factor == term)?;
        rest.remove(position);
        (rest == [input] && is_close(scale, 0.5)).then_some(if exact {
            Recognized::GeluExact { input }
        } else {
            Recognized::Gelu { input }
        })
    })
}

// `x` and whether the error function, not its tanh approximation, spells the term, when `id` is `1 + erf(x / √2)` or `1 + tanh(√(2/π) · (x + 0.044715 · x³))`.
fn gelu_term(graph: &Graph, id: ValueId) -> Option<(ValueId, bool)> {
    let (inner, one) = added_scalar(graph, id)?;
    if !is_close(one, 1.0) {
        return None;
    }

    if let Some(argument) = unary(graph, inner, Operation::Erf) {
        let (input, scale) = scaled(graph, argument);
        return is_close(scale, consts::FRAC_1_SQRT_2).then_some((input, true));
    }

    let (sum, scale) = scaled(graph, unary(graph, inner, Operation::Tanh)?);
    if !is_close(scale, (2.0 / consts::PI).sqrt()) {
        return None;
    }

    let node = graph.node(sum)?;
    if node.operation()? != Operation::Add {
        return None;
    }

    let [left, right] = binary(graph, &node)?;
    [(left, right), (right, left)]
        .into_iter()
        .find_map(|(input, cubic)| {
            let mut factors = Vec::new();
            let scale = product(graph, cubic, Some(input), PRODUCT_DEPTH, &mut factors)?;
            let cubed = match *factors.as_slice() {
                [a, b, c] => a == input && b == input && c == input,
                [cube] => cube_of(graph, cube) == Some(input),
                _ => false,
            };
            (cubed && is_close(scale, 0.044_715)).then_some((input, false))
        })
}

// How many multiplications deep `product` looks.
const PRODUCT_DEPTH: usize = 3;

// The constant factor of `id` as a product through multiplications by scalars and one-element constants and divisions by constants, pushing its other factors to `factors`.
// `whole` stays one factor, and so does anything deeper than `depth` multiplications.
fn product(
    graph: &Graph,
    id: ValueId,
    whole: Option<ValueId>,
    depth: usize,
    factors: &mut Vec<ValueId>,
) -> Option<f64> {
    let node = graph.node(id)?;
    if Some(id) == whole || depth == 0 {
        factors.push(id);
        return Some(1.0);
    }

    if let Some((input, scalar)) = scalar_operation(graph, &node, Operation::Scale) {
        return Some(scalar_value(scalar)? * product(graph, input, whole, depth - 1, factors)?);
    }

    let Some([left, right]) = binary(graph, &node) else {
        factors.push(id);
        return Some(1.0);
    };
    match node.operation() {
        Some(Operation::Mul) => {
            let mut scale = 1.0;
            for operand in [left, right] {
                scale *= match constant_value(graph, operand) {
                    Some(value) => value,
                    None => product(graph, operand, whole, depth - 1, factors)?,
                };
            }
            Some(scale)
        }
        Some(Operation::Div) => {
            if let Some(divisor) = constant_value(graph, right) {
                Some(product(graph, left, whole, depth - 1, factors)? / divisor)
            } else {
                factors.push(id);
                Some(1.0)
            }
        }
        _ => {
            factors.push(id);
            Some(1.0)
        }
    }
}

// The factor and its constant scale when `id` is one value scaled by constants, and `id` itself with scale one otherwise.
fn scaled(graph: &Graph, id: ValueId) -> (ValueId, f64) {
    let mut factors = Vec::new();
    match product(graph, id, None, 1, &mut factors) {
        Some(scale) if factors.len() == 1 => (factors[0], scale),
        _ => (id, 1.0),
    }
}

// The base of `x³`, as a scalar power or a power of a constant.
fn cube_of(graph: &Graph, id: ValueId) -> Option<ValueId> {
    let node = graph.node(id)?;
    if let Some((base, exponent)) = scalar_operation(graph, &node, Operation::PowScalar) {
        return (scalar_value(exponent) == Some(3.0)).then_some(base);
    }

    let [base, exponent] = binary(graph, &node)?;
    (node.operation()? == Operation::Pow && constant_value(graph, exponent)? == 3.0).then_some(base)
}

// Whether `value` matches `expected` to the precision of a half-precision constant.
fn is_close(value: f64, expected: f64) -> bool {
    (value - expected).abs() <= 1e-3 * expected.abs()
}

// `x` when `shifted` is `x − max(x, dim)`, which the row kernels subtract themselves, and `shifted` otherwise.
fn unshifted(graph: &Graph, shifted: ValueId, dim: i64) -> ValueId {
    let subtracted = graph.node(shifted).and_then(|node| {
        if node.operation() != Some(Operation::Sub) {
            return None;
        }

        let [value, largest] = binary(graph, &node)?;
        let (input, dimensions, keepdim) = reduced(graph, largest, Operation::Max)?;
        let rank = node.output_shape().rank();
        (input == value && keepdim && normalized(&dimensions, rank)? == [dim]).then_some(value)
    });
    subtracted.unwrap_or(shifted)
}

// The summed input and its normalized axis, when `id` is a sum over one axis that keeps it.
fn kept_sum(graph: &Graph, id: ValueId) -> Option<(ValueId, i64)> {
    let (input, dimensions, keepdim) = reduced(graph, id, Operation::Sum)?;
    let rank = graph.node(input)?.output_shape().rank();
    let &[dim] = normalized(&dimensions, rank)?.as_slice() else {
        return None;
    };
    keepdim.then_some((input, dim))
}

// The averaged input, when `id` is a mean over the last axis that keeps it.
fn last_axis_mean(graph: &Graph, id: ValueId) -> Option<ValueId> {
    let (input, dimensions, keepdim) = reduced(graph, id, Operation::Mean)?;
    let rank = graph.node(input)?.output_shape().rank();
    (keepdim && normalized(&dimensions, rank)? == [rank - 1]).then_some(input)
}

fn reduced(graph: &Graph, id: ValueId, operation: Operation) -> Option<(ValueId, Vec<i64>, bool)> {
    let node = graph.node(id)?;
    if node.operation() != Some(operation) {
        return None;
    }

    let (input, dimensions, keepdim) = node.reduction_shape_inputs()?;
    Some((uncopied(graph, input), dimensions, keepdim))
}

// Nonnegative axes, sorted; an empty list names every axis.
fn normalized(dimensions: &[i64], rank: i64) -> Option<Vec<i64>> {
    if dimensions.is_empty() {
        return Some((0..rank).collect());
    }

    let mut axes = dimensions
        .iter()
        .map(|&dim| {
            let axis = if dim < 0 { dim + rank } else { dim };
            (0..rank).contains(&axis).then_some(axis)
        })
        .collect::<Option<Vec<_>>>()?;
    axes.sort_unstable();
    Some(axes)
}

// The radicand of `1 / sqrt(v)`, spelled `rsqrt(v)`, `reciprocal(sqrt(v))`, or a division of one by `sqrt(v)`.
fn inverse_root(graph: &Graph, id: ValueId) -> Option<ValueId> {
    if let Some(radicand) = unary(graph, id, Operation::Rsqrt) {
        return Some(radicand);
    }

    if let Some(root) = unary(graph, id, Operation::Reciprocal) {
        return self::root(graph, root);
    }

    let node = graph.node(id)?;
    if let Some((root, numerator)) = scalar_operation(graph, &node, Operation::RDivScalar) {
        return (scalar_value(numerator) == Some(1.0))
            .then(|| self::root(graph, root))
            .flatten();
    }

    if node.operation() == Some(Operation::Div) {
        let [numerator, root] = binary(graph, &node)?;
        return (constant_value(graph, numerator)? == 1.0)
            .then(|| self::root(graph, root))
            .flatten();
    }
    None
}

fn root(graph: &Graph, id: ValueId) -> Option<ValueId> {
    unary(graph, id, Operation::Sqrt)
}

// The base of `x · x`, `square(x)`, `x²` as a scalar power, or `x²` as a power of a constant.
fn square_of(graph: &Graph, id: ValueId) -> Option<ValueId> {
    if let Some(base) = unary(graph, id, Operation::Square) {
        return Some(base);
    }

    let node = graph.node(id)?;
    if let Some((base, exponent)) = scalar_operation(graph, &node, Operation::PowScalar) {
        return (scalar_value(exponent) == Some(2.0)).then_some(base);
    }

    let [left, right] = binary(graph, &node)?;
    match node.operation()? {
        Operation::Mul if left == right => Some(left),
        Operation::Pow if constant_value(graph, right)? == 2.0 => Some(left),
        _ => None,
    }
}

// The other operand and the scalar of `x + c`, as a scalar operation or an addition of a one-element constant.
fn added_scalar(graph: &Graph, id: ValueId) -> Option<(ValueId, f64)> {
    let node = graph.node(id)?;
    if let Some((input, scalar)) = scalar_operation(graph, &node, Operation::AddScalar) {
        return Some((input, scalar_value(scalar)?));
    }

    if node.operation() != Some(Operation::Add) {
        return None;
    }

    let [left, right] = binary(graph, &node)?;
    constant_value(graph, right)
        .map(|value| (left, value))
        .or_else(|| constant_value(graph, left).map(|value| (right, value)))
}

fn unary(graph: &Graph, id: ValueId, operation: Operation) -> Option<ValueId> {
    let node = graph.node(id)?;
    if node.operation() != Some(operation) {
        return None;
    }

    let &[input] = node.inputs() else {
        return None;
    };
    Some(uncopied(graph, input))
}

fn binary(graph: &Graph, node: &NodeRef<'_>) -> Option<[ValueId; 2]> {
    let &[left, right] = node.inputs() else {
        return None;
    };
    Some([uncopied(graph, left), uncopied(graph, right)])
}

fn scalar_operation(
    graph: &Graph,
    node: &NodeRef<'_>,
    operation: Operation,
) -> Option<(ValueId, Scalar)> {
    let (input, scalar) = node.scalar_operation(operation)?;
    Some((uncopied(graph, input), scalar))
}

// The value a chain of copies starts from, which matching reads through, since a copy changes only the layout.
fn uncopied(graph: &Graph, mut id: ValueId) -> ValueId {
    while let Some(node) = graph.node(id)
        && matches!(
            node.operation(),
            Some(Operation::Contiguous | Operation::Copy)
        )
        && let &[input] = node.inputs()
    {
        id = input;
    }
    id
}

// The value of a one-element constant.
fn constant_value(graph: &Graph, id: ValueId) -> Option<f64> {
    let tensor = constant_input(graph, id).ok()??;
    if tensor.shape().element_count() != 1 {
        return None;
    }
    tensor
        .cast(DataType::F64)
        .ok()?
        .to_vec::<f64>()
        .ok()?
        .first()
        .copied()
}

const fn scalar_value(scalar: Scalar) -> Option<f64> {
    match scalar {
        Scalar::Float(value) => Some(value),
        Scalar::Signed(value) => Some(value as f64),
        Scalar::Unsigned(value) => Some(value as f64),
        Scalar::Bool(_) => None,
    }
}

fn f32_value(value: f64) -> Option<f32> {
    (value.is_finite() && value > 0.0).then_some(value as f32)
}

#[cfg(test)]
mod tests;
