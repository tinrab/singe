//! Several matmuls of one left side by different weights can run as one matmul by their weights joined, as vLLM's `qkv` and `gate_up` do, which shares the load of that left side.
//!
//! Only weights that are already adjacent rows of one tensor merge, as `ModelState::join_projection_rows` stores them: the joined matmul reads them in place, as eager layers do.

use std::{collections::HashMap, sync::Arc};

use crate::{
    backend::registry::{Operation, OperationAttributes},
    data_type::DataType,
    dispatch::call_one,
    error::{Error, Result},
    graph::{
        Graph,
        ir::ValueId,
        node::{Node, NodeRef},
        passes::{
            decompose::{Placement, push, splice_traced_on},
            remap::{prune_dead_nodes_with_map, remapped_node},
        },
    },
    layout::Layout,
    nn::joined_rows,
    storage::Storage,
    tensor::Tensor,
};

/// A matmul that may join others: its id, its weight's stored parts, and how many outputs that weight gives it.
struct Sibling {
    id: ValueId,
    parts: Vec<Tensor>,
    outputs: i64,
}

/// Matmuls of one left side whose weights' parts are adjacent rows of `joined`'s, which run as one, dequantizing the joined parts with `dequantize` when the weights are quantized.
struct SiblingGroup {
    left: ValueId,
    siblings: Vec<Sibling>,
    joined: Vec<Tensor>,
    dequantize: Option<Decoding>,
}

/// A dequantization of a weight's parts: the operation and its attributes.
type Decoding = (Operation, OperationAttributes);

/// A linear layer's weight: a tensor, or the parts a dequantization reads, such as values, a scale, and a zero point, or rows of blocks.
struct Weight {
    parts: Vec<Tensor>,
    data_type: DataType,
    dequantize: Option<Decoding>,
}

/// The value of a graph's constant or of state only preparing can change.
/// Other state stays apart, since a run may replace it or write it, and a joined weight would not see that.
fn known_value(graph: &Graph, node: &NodeRef<'_>) -> Option<Tensor> {
    if let Some(tensor) = node.constant_tensor(0) {
        return Some(tensor.clone());
    }

    let (name, ..) = node.input_metadata()?;
    if !graph.is_static_initializer(name)
        || graph.input_writes.iter().any(|written| written == name)
    {
        return None;
    }

    graph.initializers.get(name).cloned()
}

/// The weight a matmul's right side reads transposed, as a linear layer does, which is the only reading whose weights join by rows: a known tensor, or a dequantization of known ones by rows.
fn transposed_weight(graph: &Graph, right: ValueId) -> Result<Option<Weight>> {
    let node = graph.required_node(right)?;
    if node.operation() != Some(Operation::Transpose) {
        return Ok(None);
    }

    let [input] = node.inputs() else {
        return Ok(None);
    };
    let input = graph.required_node(*input)?;
    if let Some(weight) = known_value(graph, &input).filter(|weight| weight.shape().rank() == 2) {
        return Ok(Some(Weight {
            data_type: weight.data_type(),
            parts: vec![weight],
            dequantize: None,
        }));
    }

    // Parameters per tensor would not join by rows, and blocks hold their own.
    let joins = match (input.operation(), input.attributes()) {
        (Some(Operation::Dequantize), OperationAttributes::Quantization(attributes)) => {
            attributes.axis.is_some()
        }
        (Some(Operation::DequantizeGgml), OperationAttributes::GgmlQuantization(_)) => true,
        _ => false,
    };
    let Some(operation) = input.operation().filter(|_| joins) else {
        return Ok(None);
    };

    let Some(parts) = input
        .inputs()
        .iter()
        .map(|&part| Ok(known_value(graph, &graph.required_node(part)?)))
        .collect::<Result<Option<Vec<_>>>>()?
    else {
        return Ok(None);
    };
    if parts.iter().any(|part| part.shape().rank() != 2) {
        return Ok(None);
    }

    Ok(Some(Weight {
        parts,
        data_type: input.output_data_type(),
        dequantize: Some((operation, input.attributes())),
    }))
}

/// The groups whose weights are joined already.
/// Matmuls group by the tensor their weights view, so another matmul of the same left side, such as a router beside `gate_up`, leaves a group whole.
fn sibling_groups(graph: &Graph) -> Result<Vec<SiblingGroup>> {
    type Key = (
        ValueId,
        DataType,
        i64,
        Vec<*const Storage>,
        Option<Decoding>,
    );
    let mut groups = HashMap::<Key, Vec<Sibling>>::new();
    for id in graph.node_ids() {
        let node = graph.required_node(id)?;
        if node.operation() != Some(Operation::MatMul) {
            continue;
        }

        let &[left, right] = node.inputs() else {
            continue;
        };
        let Some(weight) = transposed_weight(graph, right)? else {
            continue;
        };
        let left_node = graph.required_node(left)?;
        let &[outputs, depth] = weight.parts[0].shape().dimensions() else {
            continue;
        };
        // A left side of one dimension gives a result with no axis of outputs to slice.
        if left_node.output_layout().shape().rank() < 2
            || left_node.output_data_type() != weight.data_type
            || weight
                .parts
                .iter()
                .any(|part| part.device() != left_node.output_device())
        {
            continue;
        }

        let storages = weight
            .parts
            .iter()
            .map(|part| Arc::as_ptr(part.storage()))
            .collect();
        groups
            .entry((left, weight.data_type, depth, storages, weight.dequantize))
            .or_default()
            .push(Sibling {
                id,
                parts: weight.parts,
                outputs,
            });
    }

    let mut groups = groups
        .into_iter()
        .filter(|(_, siblings)| siblings.len() > 1)
        .filter_map(|((left, .., dequantize), siblings)| {
            let joined = (0..siblings[0].parts.len())
                .map(|part| {
                    joined_rows(
                        &siblings
                            .iter()
                            .map(|sibling| &sibling.parts[part])
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Option<Vec<_>>>()?;
            Some(SiblingGroup {
                left,
                siblings,
                joined,
                dequantize,
            })
        })
        .collect::<Vec<_>>();
    // Which matmul comes first decides the order of what this adds, which must not depend on a map's.
    groups.sort_by_key(|group| group.siblings[0].id);
    Ok(groups)
}

/// Returns `graph` with each group of sibling matmuls whose weights are joined written as one matmul, and its results as views of that.
pub fn merge_sibling_projections(graph: &Graph) -> Result<(Graph, Vec<(ValueId, ValueId)>)> {
    let groups = sibling_groups(graph)?;
    if groups.is_empty() {
        return Ok((graph.clone(), Vec::new()));
    }

    let mut member = HashMap::new();
    for (index, group) in groups.iter().enumerate() {
        let mut first = 0;
        for sibling in &group.siblings {
            member.insert(sibling.id, (index, first, sibling.outputs));
            first += sibling.outputs;
        }
    }

    let mut merged = vec![None; groups.len()];
    let mut id_map = HashMap::with_capacity(graph.node_count());
    let mut nodes = Vec::with_capacity(graph.node_count());
    for id in graph.node_ids() {
        let node = graph.required_node(id)?;
        let new_id = if let Some(&(index, first, outputs)) = member.get(&id) {
            let group = &groups[index];
            let product = if let Some(product) = merged[index] {
                product
            } else {
                let product = merged_matmul(graph, group, &node, &id_map, &mut nodes)?;
                merged[index] = Some(product);
                product
            };
            let (data_type, layout) = node_metadata(&nodes, product)?;
            let axis = layout.shape().rank() - 1;
            let placement = Placement {
                device: node.output_device(),
                source_location: node.source_location(),
                contiguous: node.output_layout().is_contiguous(),
                follows_axes: false,
            };
            splice_traced_on(
                &[(data_type, layout, product)],
                &placement,
                &mut nodes,
                |inputs| Ok(vec![inputs[0].narrow(axis, first, outputs)?]),
            )?
            .0
        } else {
            push(&mut nodes, remapped_node(&node, &id_map)?)
        };
        id_map.insert(id, new_id);
    }

    let merged = Graph::from_retained_nodes(graph, &id_map, nodes)?;
    let mut remapped = graph.remapped_node_pairs(&id_map)?;
    let (pruned, moved) = prune_dead_nodes_with_map(&merged)?;
    let moved = moved.into_iter().collect::<HashMap<_, _>>();
    for (_, current) in &mut remapped {
        if let Some(&next) = moved.get(current) {
            *current = next;
        }
    }

    Ok((pruned, remapped))
}

fn node_metadata(nodes: &[Node], id: ValueId) -> Result<(DataType, Layout)> {
    let node = nodes
        .get(id.index())
        .ok_or_else(|| Error::missing_node("merged projection"))?
        .view();
    Ok((node.output_data_type(), node.output_layout().clone()))
}

fn merged_matmul(
    graph: &Graph,
    group: &SiblingGroup,
    first: &NodeRef<'_>,
    id_map: &HashMap<ValueId, ValueId>,
    nodes: &mut Vec<Node>,
) -> Result<ValueId> {
    let left = graph.required_node(group.left)?;
    let mut operands = vec![(
        left.output_data_type(),
        left.output_layout().clone(),
        Graph::remapped_node(group.left, id_map)?,
    )];
    for part in &group.joined {
        let merged = push(nodes, Node::constant_node(part.clone()));
        operands.push((part.data_type(), Layout::from_tensor(part), merged));
    }

    let placement = Placement {
        device: first.output_device(),
        source_location: first.source_location(),
        contiguous: false,
        follows_axes: false,
    };
    let dequantize = &group.dequantize;
    let (product, _) = splice_traced_on(&operands, &placement, nodes, |inputs| {
        let weight = match (dequantize, &inputs[1..]) {
            (None, [weight]) => (*weight).clone(),
            (Some((operation, attributes)), parts) => {
                call_one(*operation, attributes.clone(), parts)?
            }
            _ => return Err(Error::missing_input("merged projection weight")),
        };
        Ok(vec![inputs[0].matmul(&weight.transpose(0, 1)?)?])
    })?;
    Ok(product)
}
