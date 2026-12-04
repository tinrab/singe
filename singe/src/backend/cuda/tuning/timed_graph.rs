use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
};

use crate::{
    backend::{
        cuda::{
            LoweringPolicy,
            graph_binding::{InPlaceWritePlan, ScatterTarget},
            tuning::{
                records::TuningRecordSet,
                reference::{Evaluated, Expected, agrees, evaluate, held_tensor},
                report::{Attempt, CandidateFailure, FailureStage, SecondReference},
            },
        },
        registry::{Operation, OperationAttributes},
    },
    data_type::DataType,
    device::Device,
    dispatch::call,
    error::{Error, Result},
    graph::{
        Graph, GraphCompileOptions, GraphCudaOptions, NumericalPolicy,
        ir::{Graph as IrGraph, OperationNode, ValueId},
    },
    tensor::Tensor,
};

const WHOLE_GRAPH_TOLERANCE: f64 = 4.0;

const HOST_REFERENCE_BYTES: usize = 1 << 26;

pub struct TimedGraph {
    pub graph: Graph,
    pub inputs: HashMap<String, Tensor>,
    pub written: Vec<(String, Tensor)>,
    pub expected: Vec<Expected>,
    pub rounding: DataType,
    pub tolerance_scale: f64,
    pub second: Option<SecondInputs>,
    host: OnceCell<Graph>,
}

impl TimedGraph {
    pub fn host_graph(&self) -> Result<&Graph> {
        // Every candidate's export plans from the graph with its constants on the host, which is made once, since moving a model's weights takes seconds.
        if let Some(graph) = self.host.get() {
            return Ok(graph);
        }

        let graph = self.graph.placed_on(Device::Cpu)?;
        Ok(self.host.get_or_init(|| graph))
    }

    pub fn cuda_options(
        &self,
        policy: &LoweringPolicy,
        records: TuningRecordSet,
    ) -> GraphCudaOptions {
        GraphCudaOptions::new()
            .with_lowering_policy(policy.clone())
            .with_tuning_records(records)
            .with_inputs_in_place(
                self.inputs
                    .iter()
                    .map(|(name, tensor)| (name.clone(), tensor.clone())),
            )
    }
}

pub struct SecondInputs {
    pub values: Vec<(String, Tensor)>,
    pub expected: Vec<Expected>,
    pub reference: SecondReference,
}

fn coarsest(ir: &IrGraph, values: impl IntoIterator<Item = ValueId>) -> Result<DataType> {
    let policy = NumericalPolicy::current();
    // An F32 result of an operation the numerical policy lets round its inputs to TF32 rounds as F16 does, whose mantissa TF32 keeps.
    let rounds_to_tf32 = |value| {
        let opcode = ir
            .required_operation_for_value(value)
            .ok()
            .and_then(OperationNode::opcode);
        match opcode {
            Some(Operation::Conv2d | Operation::Conv3d) => policy.cudnn_precision.allows_tf32(),
            Some(Operation::MatMul | Operation::GroupedMatMul) => policy.precision.allows_tf32(),
            _ => false,
        }
    };
    let rank = |data_type| match data_type {
        DataType::Bf16 => 3,
        DataType::F16 => 2,
        DataType::F32 => 1,
        _ => 0,
    };
    let mut coarsest = DataType::F64;
    for value in values {
        let mut data_type = ir.required_value_data_type(value)?;
        if data_type == DataType::F32 && rounds_to_tf32(value) {
            data_type = DataType::F16;
        }
        if rank(data_type) > rank(coarsest) {
            coarsest = data_type;
        }
    }
    Ok(coarsest)
}

fn copied(tensor: &Tensor) -> Result<Tensor> {
    let copy = Tensor::zeroed_on(tensor.device(), tensor.data_type(), tensor.shape().clone())?;
    copy.assign(tensor)?;
    Ok(copy)
}

pub fn subgraph(
    ir: &IrGraph,
    evaluated: &Evaluated,
    members: &[ValueId],
    outputs: &[ValueId],
    in_place: &InPlaceWritePlan,
    device: Device,
) -> Result<TimedGraph> {
    let (nodes, included) = with_views(ir, members)?;
    let writes = in_place_writes(ir, outputs, in_place)?;
    let mut operands = Vec::new();
    let mut names = HashMap::new();
    let mut written = Vec::new();
    let mut written_values = Vec::new();
    for &id in &nodes {
        for &input in ir.required_operation_for_value(id)?.inputs() {
            if included.contains(&input) || names.contains_key(&input) {
                continue;
            }

            let tensor = evaluated
                .values
                .get(&input)
                .cloned()
                .or_else(|| held_tensor(ir, input).cloned())
                .ok_or_else(|| Error::missing_input("tuning subgraph"))?
                .to_device(device)?;
            let name = format!("input{}", input.index());
            let write = writes
                .iter()
                .find_map(|(&write, &base)| (base == input).then_some(write));
            let tensor = if let Some(write) = write {
                // Nothing writes the evaluated tensor, so it holds what a run starts from.
                written.push((name.clone(), tensor.clone()));
                written_values.push(write);
                copied(&tensor)?
            } else {
                tensor
            };
            names.insert(input, operands.len());
            operands.push((name, tensor));
        }
    }

    let kept = outputs
        .iter()
        .copied()
        .filter(|output| !writes.contains_key(output))
        .collect::<Vec<_>>();
    let graph = captured(ir, &nodes, &names, &writes, &kept, operands.clone())?;
    let expected = kept
        .iter()
        .chain(&written_values)
        .map(|&id| evaluated.expected(ir, id))
        .collect::<Result<Vec<_>>>()?;
    let mut touched = nodes.clone();
    for &id in &nodes {
        touched.extend_from_slice(ir.required_operation_for_value(id)?.inputs());
    }

    let mut timed = TimedGraph {
        graph,
        inputs: operands.into_iter().collect(),
        written,
        expected,
        rounding: coarsest(ir, touched)?,
        tolerance_scale: 1.0,
        second: None,
        host: OnceCell::new(),
    };
    timed.second = second_inputs(&timed, device)?;
    Ok(timed)
}

fn with_views(ir: &IrGraph, members: &[ValueId]) -> Result<(Vec<ValueId>, HashSet<ValueId>)> {
    // Views stay in the small graph, so its nodes read the layouts the whole graph's do.
    let mut nodes = Vec::new();
    let mut pending = members.to_vec();
    let mut included = HashSet::new();
    while let Some(id) = pending.pop() {
        if !included.insert(id) {
            continue;
        }

        nodes.push(id);
        for &input in ir.required_operation_for_value(id)?.inputs() {
            if ir.required_value_alias(input).ok().flatten().is_some() {
                pending.push(input);
            }
        }
    }

    nodes.sort_unstable_by_key(|id| id.index());
    Ok((nodes, included))
}

fn in_place_writes(
    ir: &IrGraph,
    outputs: &[ValueId],
    in_place: &InPlaceWritePlan,
) -> Result<HashMap<ValueId, ValueId>> {
    let mut writes = HashMap::new();
    for &id in outputs {
        let operation = ir.required_operation_for_value(id)?;
        let plain = operation.opcode() == Some(Operation::IndexPut)
            && matches!(operation.attributes(), OperationAttributes::IndexPut(attributes) if !attributes.accumulate);
        if plain && let Some(ScatterTarget::Input(base)) = in_place.target(id) {
            writes.insert(id, base);
        }
    }

    // A graph returns something, so a choice point of nothing but writes keeps them as results.
    if outputs.iter().all(|output| writes.contains_key(output)) {
        writes.clear();
    }
    Ok(writes)
}

fn captured(
    ir: &IrGraph,
    nodes: &[ValueId],
    names: &HashMap<ValueId, usize>,
    writes: &HashMap<ValueId, ValueId>,
    kept: &[ValueId],
    operands: Vec<(String, Tensor)>,
) -> Result<Graph> {
    let (graph, _) = Graph::capture(operands, |tensors| {
        let mut produced: HashMap<ValueId, Tensor> = HashMap::new();
        let mut seen = HashSet::new();
        for &id in nodes {
            let operation = ir.required_operation_for_value(id)?;
            if !seen.insert(operation.id()) {
                continue;
            }

            let opcode = operation
                .opcode()
                .ok_or_else(|| Error::missing_node("tuning subgraph"))?;
            let operands = operation
                .inputs()
                .iter()
                .map(|input| {
                    produced
                        .get(input)
                        .cloned()
                        .or_else(|| names.get(input).map(|&index| tensors[index].clone()))
                        .ok_or_else(|| Error::missing_input("tuning subgraph"))
                })
                .collect::<Result<Vec<_>>>()?;
            let references = operands.iter().collect::<Vec<_>>();
            let results = call(opcode, operation.attributes().clone(), &references)?;
            if let Some(base) = writes.get(&id) {
                tensors[names[base]].assign(&results[0])?;
            }
            for (result, tensor) in operation.result_values().zip(results) {
                produced.insert(result, tensor);
            }
        }
        kept.iter()
            .map(|id| {
                produced
                    .get(id)
                    .cloned()
                    .ok_or_else(|| Error::missing_output("tuning subgraph"))
            })
            .collect()
    })?;
    Ok(graph)
}

fn second_inputs(timed: &TimedGraph, device: Device) -> Result<Option<SecondInputs>> {
    // One set of inputs can hide a kernel's error, so every candidate is also judged on values of other signs and magnitudes, evaluated on the host when they fit, which shares no library with a candidate.
    let written = timed
        .written
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<HashSet<_>>();
    let mut names = timed
        .inputs
        .iter()
        .filter(|(name, tensor)| {
            !written.contains(name.as_str())
                && tensor.data_type().is_float()
                && tensor.element_count() > 0
        })
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(None);
    }

    names.sort_unstable();
    let mut values = Vec::with_capacity(names.len());
    for name in names {
        let first = &timed.inputs[&name];
        let second = first
            .cast(DataType::F32)?
            .mul_scalar(-1.5)?
            .add_scalar(0.125)?
            .cast(first.data_type())?;
        values.push((name, second));
    }

    // What a run starts from: the second values, and what each written input holds before a run.
    let mut inputs = timed.inputs.clone();
    for (name, second) in &values {
        inputs.insert(name.clone(), second.clone());
    }

    for (name, before) in &timed.written {
        inputs.insert(name.clone(), before.clone());
    }

    let compiled = timed
        .graph
        .compile_with_options(GraphCompileOptions::new())?;
    let ir = compiled.shared_ir();
    let order = compiled.value_order().to_vec();
    let bytes = inputs
        .values()
        .map(|tensor| tensor.element_count() * tensor.data_type().size_bytes())
        .sum::<usize>();
    // The host interprets half-precision rows and reductions point by point, recomputing a reduction for each element it feeds, which takes hours on a layer norm as wide as a model; such graphs are judged on the device.
    let full_precision = ir.values().iter().all(|value| {
        !value.data_type().is_float() || matches!(value.data_type(), DataType::F32 | DataType::F64)
    });
    let host = (bytes <= HOST_REFERENCE_BYTES && full_precision)
        .then(|| evaluate(&ir, &order, &inputs, Device::Cpu).ok())
        .flatten();
    let (evaluated, reference) = match host {
        Some(evaluated) => (evaluated, SecondReference::Host),
        None => (
            evaluate(&ir, &order, &inputs, device)?,
            SecondReference::Device,
        ),
    };
    let expected = ir
        .output_values_vec()
        .iter()
        .map(|&id| evaluated.expected(&ir, id))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(SecondInputs {
        values,
        expected,
        reference,
    }))
}

pub fn whole_graph(
    graph: &Graph,
    ir: &IrGraph,
    order: &[ValueId],
    evaluated: &Evaluated,
    inputs: &HashMap<String, Tensor>,
) -> Result<TimedGraph> {
    let outputs = ir.output_values_vec();
    let writes = ir.input_writes();
    let mut written = Vec::with_capacity(writes.len());
    for name in writes {
        let tensor = inputs
            .get(name)
            .ok_or_else(|| Error::missing_input("tuning whole graph"))?;
        written.push((name.clone(), tensor.to_device(Device::Cpu)?.copy()?));
    }

    let expected = outputs
        .iter()
        .map(|&id| evaluated.expected(ir, id))
        .collect::<Result<Vec<_>>>()?;
    Ok(TimedGraph {
        graph: graph.clone(),
        inputs: inputs.clone(),
        written,
        expected,
        rounding: coarsest(ir, order.iter().copied())?,
        // Rounding builds up through a whole graph, so a whole plan may sit further from the evaluated graph than one choice point's result.
        tolerance_scale: WHOLE_GRAPH_TOLERANCE,
        // A model's caches do not fit twice, and each choice point's candidates were judged on second inputs already.
        second: None,
        host: OnceCell::new(),
    })
}

pub fn restore_written(timed: &TimedGraph) -> Result<()> {
    for (name, before) in &timed.written {
        let target = timed
            .inputs
            .get(name)
            .ok_or_else(|| Error::missing_input("written tuning input"))?;
        target.assign(&before.to_device(target.device())?)?;
    }
    Ok(())
}

fn second_agrees(timed: &TimedGraph, run: impl FnOnce() -> Attempt<Vec<Tensor>>) -> Attempt<bool> {
    let Some(second) = &timed.second else {
        return Ok(true);
    };
    let failed = |error: &Error| CandidateFailure::from_error(FailureStage::Run, error);
    let mut firsts = Vec::with_capacity(second.values.len());
    for (name, values) in &second.values {
        let target = timed.inputs.get(name).ok_or_else(|| {
            CandidateFailure::at(FailureStage::Run, format!("no second input {name}"))
        })?;
        firsts.push((target, copied(target).map_err(|error| failed(&error))?));
        target.assign(values).map_err(|error| failed(&error))?;
    }

    restore_written(timed).map_err(|error| failed(&error))?;
    let outcome = run().and_then(|outputs| computed_agrees(timed, &second.expected, &outputs));
    for (target, first) in &firsts {
        target.assign(first).map_err(|error| failed(&error))?;
    }

    restore_written(timed).map_err(|error| failed(&error))?;
    outcome
}

fn computed_agrees(timed: &TimedGraph, expected: &[Expected], outputs: &[Tensor]) -> Attempt<bool> {
    let read_back = |error: &Error| CandidateFailure::from_error(FailureStage::ReadBack, error);
    let written = timed
        .written
        .iter()
        .map(|(name, _)| {
            timed.inputs.get(name).ok_or_else(|| {
                CandidateFailure::at(FailureStage::ReadBack, format!("no written input {name}"))
            })
        })
        .collect::<Attempt<Vec<_>, _>>()?;
    if outputs.len() + written.len() != expected.len() {
        return Ok(false);
    }

    for (tensor, expected) in outputs.iter().chain(written).zip(expected) {
        if !agrees(timed.rounding, timed.tolerance_scale, tensor, expected)
            .map_err(|error| read_back(&error))?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Judging {
    Compare,
    Skip,
}

pub fn judged(
    timed: &TimedGraph,
    judging: Judging,
    outputs: Vec<Tensor>,
    rerun: impl FnOnce() -> Attempt<Vec<Tensor>>,
) -> Attempt<bool> {
    if judging == Judging::Skip {
        return Ok(true);
    }

    let agrees = computed_agrees(timed, &timed.expected, &outputs)?;
    drop(outputs);
    if !agrees {
        return Ok(false);
    }

    second_agrees(timed, rerun)
}
