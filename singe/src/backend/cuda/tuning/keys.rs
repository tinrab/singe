use std::fmt::Write as _;

use sha2::{Digest, Sha256};
use singe_codegen::{abi::Bindings, ir::Kernel};

use crate::{
    backend::cuda::{compiled::build::lower::results::projected_node, kernel_plan::KernelInput},
    data_type::DataType,
    error::Result,
    graph::{
        NumericalPolicy,
        ir::{Graph, ValueId},
    },
    layout::Layout,
};

fn step_key(graph: &Graph) -> String {
    // Passes keep run-time inputs as they are, so a logical graph and what it compiles to give the same step, and a prompt step differs from a decoding step by its inputs' sizes.
    let mut inputs = graph
        .values()
        .iter()
        .filter_map(|value| {
            let binding = value.binding();
            let name = binding.input_name()?;
            (!binding.is_initializer_backed_input() && !binding.is_static_input()).then(|| {
                format!(
                    "{name}:{:?}{:?}",
                    value.data_type(),
                    value.shape().dimensions()
                )
            })
        })
        .collect::<Vec<_>>();
    inputs.sort_unstable();
    inputs.join(";")
}

#[must_use]
pub fn fused_attention_key(graph: &Graph) -> String {
    format!("fused_attention|{}", step_key(graph))
}

fn layout_key(data_type: DataType, layout: &Layout, key: &mut String) {
    // A kernel's choices depend on the elements a layout addresses, and not on a stride that addresses nothing.
    let _ = write!(
        key,
        " {data_type:?}{:?}{:?}+{}",
        layout.dimensions(),
        layout.addressing_strides(),
        layout.addressing_offset() % 8,
    );
}

fn value_key(ir: &Graph, value: ValueId, key: &mut String) -> Result<()> {
    layout_key(
        ir.required_value_data_type(value)?,
        ir.required_value_layout(value)?,
        key,
    );
    Ok(())
}

fn operation_key(ir: &Graph, id: ValueId, output: bool, key: &mut String) -> Result<()> {
    let operation = ir.required_operation_for_value(id)?;
    // The results of one node share its key, so they are one choice.
    let name = operation
        .opcode()
        .map_or("none", |opcode| projected_node(opcode).name());
    let _ = write!(key, "{name}({:?})", operation.attributes());
    for &input in operation.inputs() {
        value_key(ir, input, key)?;
    }

    if output {
        key.push_str(" ->");
        value_key(ir, id, key)?;
    }
    Ok(())
}

pub fn way_key(ir: &Graph, id: ValueId) -> Result<String> {
    let mut key = format!("way|{:?}|", NumericalPolicy::current());
    operation_key(ir, id, false, &mut key)?;
    Ok(key)
}

pub fn library_key(ir: &Graph, id: ValueId) -> Result<String> {
    Ok(format!("library|{}", way_key(ir, id)?))
}

pub fn group_key(ir: &Graph, members: &[ValueId]) -> Result<String> {
    members_key("group", ir, members)
}

pub fn weight_key(ir: &Graph, members: &[ValueId]) -> Result<String> {
    members_key("weight", ir, members)
}

fn members_key(kind: &str, ir: &Graph, members: &[ValueId]) -> Result<String> {
    let mut key = format!("{kind}|{:?}|", NumericalPolicy::current());
    for &member in members {
        operation_key(ir, member, true, &mut key)?;
        key.push(';');
    }
    Ok(key)
}

#[must_use]
pub fn parameter_key(label: &str, inputs: &[KernelInput], attributes: &str) -> String {
    let mut key = format!(
        "kernel|{label}|{:?}|{attributes}",
        NumericalPolicy::current()
    );
    for input in inputs {
        layout_key(input.data_type(), input.layout(), &mut key);
    }
    key
}

#[must_use]
pub fn schedule_key(kernel: &Kernel, bindings: &Bindings) -> String {
    // Schedules depend on all of a kernel's IR, which its hash stands for.
    let digest = Sha256::digest(format!("{kernel:?}").as_bytes());
    let mut key = format!("schedule|{}|", kernel.name);
    for byte in digest.iter().take(16) {
        let _ = write!(key, "{byte:02x}");
    }

    let _ = write!(key, "|{:?}", bindings.sizes);
    key
}
