use std::collections::HashMap;

use crate::{
    backend::{
        registry::{Operation, OperationAttributes, ScaledDotProductAttentionAttributes},
        spec,
    },
    data_type::DataType,
    error::{Error, Result},
    graph::{
        Graph,
        ir::ValueId,
        node::{Node, NodeKind, NodeRef},
        passes::{
            recognize::{binary, constant_value, push, scaled, unary, uncopied},
            remap::remapped_node,
        },
    },
    shape::Shape,
};

// Rewrites attention spelled out as `softmax(c · q·kᵀ + m, -1)·v` as `scaled_dot_product_attention(q, k, v, m)` with scale `c`, as ONNX exporters write it:
// - `c` multiplies or divides the scores, or `q` and `kᵀ` separately, by constants, and is their product;
// - the additive mask `m` is optional, and a `[B, H, L, S]` broadcast of it becomes the operation's mask operand;
// - `kᵀ` is any value of the transposed shape, and `k` its transpose of the last two axes;
// - `where(isnan(p), 0, p)` between the softmax and the product, which zeroes the rows whose every key is hidden, guards the attention's output the same way.
// Keys and values repeated across query heads stay repeated, and `fold_grouped_query_attention` reads them after decomposition.
pub fn recognize_attention(graph: &Graph) -> Result<(Graph, Vec<(ValueId, ValueId)>)> {
    let mut id_map = HashMap::with_capacity(graph.node_count());
    let mut nodes = Vec::with_capacity(graph.node_count());
    let mut changed = false;
    for index in 0..graph.node_count() {
        let id = ValueId::new(index);
        let node = graph.required_node(id)?;
        let new_id = match attention(graph, &node) {
            Some(attention) => {
                changed = true;
                attention.push(&node, &id_map, &mut nodes)?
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

#[derive(Debug, Clone)]
struct Attention {
    query: ValueId,
    key: Key,
    value: ValueId,
    mask: Option<ValueId>,
    scale: f32,
    // The zero that replaces the output of rows whose every key is hidden, when the softmax is guarded.
    zero: Option<ValueId>,
}

#[derive(Debug, Clone)]
enum Key {
    // A value whose transpose of the last two axes the scores read.
    Plain(ValueId),
    // The transposed keys the scores read, and the keys' shape.
    Transposed(ValueId, Shape),
}

impl Attention {
    // Pushes the attention in place of the final product `node` and returns the id of its result.
    fn push(
        &self,
        node: &NodeRef<'_>,
        id_map: &HashMap<ValueId, ValueId>,
        nodes: &mut Vec<Node>,
    ) -> Result<ValueId> {
        let remap = |id: ValueId| {
            id_map
                .get(&id)
                .copied()
                .ok_or_else(|| Error::missing_node("recognize attention"))
        };
        let (data_type, device) = (node.output_data_type(), node.output_device());
        let key = match &self.key {
            Key::Plain(key) => remap(*key)?,
            Key::Transposed(transposed, shape) => push(
                nodes,
                Node::create_with_shape(
                    NodeKind::transpose(remap(*transposed)?, 2, 3),
                    None,
                    data_type,
                    shape.clone(),
                    device,
                ),
            ),
        };
        let mut inputs = vec![remap(self.query)?, key, remap(self.value)?];
        if let Some(mask) = self.mask {
            inputs.push(remap(mask)?);
        }

        let kind = NodeKind::operation_invocation(
            Operation::ScaledDotProductAttention,
            OperationAttributes::ScaledDotProductAttention(ScaledDotProductAttentionAttributes {
                scale: Some(self.scale),
                causal: false,
                window: None,
                softcap: None,
                masked: self.mask.is_some(),
                sinks: false,
                key_lengths: false,
            }),
            inputs,
        );
        let Some(zero) = self.zero else {
            return Ok(push(nodes, node.with_kind(kind)));
        };

        let shape = node.output_shape().clone();
        let attention = push(
            nodes,
            Node::create_with_shape(kind, None, data_type, shape.clone(), device),
        );
        let undefined = push(
            nodes,
            Node::create_with_shape(
                NodeKind::operation_invocation(
                    Operation::IsNan,
                    OperationAttributes::None,
                    vec![attention],
                ),
                None,
                DataType::Bool,
                shape,
                device,
            ),
        );
        Ok(push(
            nodes,
            node.with_kind(NodeKind::operation_invocation(
                Operation::Where,
                OperationAttributes::None,
                vec![undefined, remap(zero)?, attention],
            )),
        ))
    }
}

// The attention whose final product with the values is `node`, when its operands fit `scaled_dot_product_attention`.
fn attention(graph: &Graph, node: &NodeRef<'_>) -> Option<Attention> {
    if node.operation()? != Operation::MatMul || !node.output_data_type().is_float() {
        return None;
    }

    let [probabilities, value] = binary(graph, node)?;
    let (probabilities, zero) = unguarded(graph, probabilities);
    let softmax = graph.node(probabilities)?;
    let (scores, dim, _) = softmax.softmax_fold_inputs()?;
    let scores = uncopied(graph, scores);
    let rank = softmax.output_shape().rank();
    if softmax.operation()? != Operation::Softmax || rank != 4 || !(dim == -1 || dim == rank - 1) {
        return None;
    }

    let (scores, mask) = masked(graph, scores);
    let (product, outer) = scaled(graph, scores);
    let product = graph.node(product)?;
    if product.operation()? != Operation::MatMul {
        return None;
    }

    let [query, transposed] = binary(graph, &product)?;
    let (query, query_scale) = scaled(graph, query);
    let (transposed, key_scale) = scaled(graph, transposed);
    let transposed_node = graph.node(transposed)?;
    let (key, key_shape) = match transposed_node.transpose() {
        Some((key, dim0, dim1)) if is_last_two(dim0, dim1) => {
            let key = uncopied(graph, key);
            (Key::Plain(key), graph.node(key)?.output_shape().clone())
        }
        _ => {
            let &[batch, heads, width, length] = transposed_node.output_shape().dimensions() else {
                return None;
            };
            let shape = Shape::create([batch, heads, length, width]).ok()?;
            (Key::Transposed(transposed, shape.clone()), shape)
        }
    };

    let data_type = node.output_data_type();
    let operands = [Some(query), Some(transposed), Some(value), mask];
    if operands
        .into_iter()
        .flatten()
        .any(|id| graph.node(id).map(|node| node.output_data_type()) != Some(data_type))
    {
        return None;
    }

    let query_shape = graph.node(query)?.output_shape();
    let value_shape = graph.node(value)?.output_shape();
    let problem =
        spec::attention_problem(query_shape, &key_shape, value_shape, "recognized attention")
            .ok()?;
    if problem.output_shape != *node.output_shape() {
        return None;
    }

    if let Some(mask) = mask {
        spec::attention_mask_shape(
            &problem,
            graph.node(mask)?.output_shape(),
            "recognized attention",
        )
        .ok()?;
    }

    let scale = (outer * query_scale * key_scale) as f32;
    scale.is_normal().then_some(Attention {
        query,
        key,
        value,
        mask,
        scale,
        zero,
    })
}

// The probabilities and the zero of `where(isnan(p), 0, p)`, and `id` itself with no zero otherwise.
fn unguarded(graph: &Graph, id: ValueId) -> (ValueId, Option<ValueId>) {
    let guarded = graph.node(id).and_then(|node| {
        let (condition, zero, probabilities) = node.where_inputs()?;
        let probabilities = uncopied(graph, probabilities);
        (unary(graph, uncopied(graph, condition), Operation::IsNan)? == probabilities
            && constant_value(graph, zero)? == 0.0)
            .then_some((probabilities, Some(zero)))
    });
    guarded.unwrap_or((id, None))
}

// The scores and the mask of `scores + mask`, where the scores are a scaled product, and `id` itself with no mask otherwise.
fn masked(graph: &Graph, id: ValueId) -> (ValueId, Option<ValueId>) {
    let added = graph.node(id).and_then(|node| {
        if node.operation()? != Operation::Add {
            return None;
        }

        let [left, right] = binary(graph, &node)?;
        [(left, right), (right, left)]
            .into_iter()
            .find(|&(scores, _)| {
                graph
                    .node(scaled(graph, scores).0)
                    .is_some_and(|product| product.operation() == Some(Operation::MatMul))
                    && graph
                        .node(scores)
                        .is_some_and(|scores| scores.output_shape() == node.output_shape())
            })
            .map(|(scores, mask)| (scores, Some(mask)))
    });
    added.unwrap_or((id, None))
}

// Whether `dim0` and `dim1` name the last two of four dimensions, in either order.
fn is_last_two(dim0: i64, dim1: i64) -> bool {
    let normalized = |dim: i64| if dim < 0 { dim + 4 } else { dim };
    let mut axes = [normalized(dim0), normalized(dim1)];
    axes.sort_unstable();
    axes == [2, 3]
}
