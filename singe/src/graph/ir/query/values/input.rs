use std::collections::HashMap;

use crate::{
    backend::registry::Operation,
    error::{Error, Result},
    graph::ir::{Graph, OperationNode, ValueId},
    shape,
    tensor::Tensor,
};

impl Graph {
    /// Returns, for each run-time input that an indexing operation reads as its indices, through casts and reshapes, how many entries the indexed axis holds, which valid indices stay below.
    ///
    /// # Errors
    ///
    /// Returns a missing-node error if an indexed operand has no shape.
    pub fn index_bounds(&self) -> Result<HashMap<String, i64>> {
        let mut users = HashMap::<ValueId, Vec<&OperationNode>>::new();
        for operation in self.operations() {
            for &input in operation.inputs() {
                users.entry(input).or_default().push(operation);
            }
        }

        let mut bounds = HashMap::new();
        for value in &self.values {
            let binding = value.binding();
            let Some(name) = binding.input_name() else {
                continue;
            };
            if binding.is_initializer_backed_input() || binding.is_static_input() {
                continue;
            }

            let mut pending = vec![value.id()];
            while let Some(id) = pending.pop() {
                for operation in users.get(&id).into_iter().flatten() {
                    let inputs = operation.inputs();
                    let indexed = inputs.get(1) == Some(&id);
                    let axis = match operation.opcode() {
                        Some(
                            Operation::Cast
                            | Operation::Reshape
                            | Operation::Flatten
                            | Operation::Squeeze
                            | Operation::Unsqueeze
                            | Operation::Expand
                            | Operation::Contiguous
                            | Operation::Copy,
                        ) if inputs.first() == Some(&id) => {
                            pending.extend(operation.result_values());
                            continue;
                        }
                        Some(Operation::Embedding) if indexed => Some(0),
                        Some(Operation::IndexSelect | Operation::Take) if indexed => {
                            operation.attributes().index_select_dimension()
                        }
                        _ => continue,
                    };
                    let dimensions = self.required_value_shape(inputs[0])?.dimensions();
                    let bound = axis.and_then(|axis| {
                        let rank = i64::try_from(dimensions.len()).ok()?;
                        let axis = shape::normalize_dim_usize(axis, rank).ok()?;
                        dimensions.get(axis).copied()
                    });
                    if let Some(bound) = bound {
                        bounds
                            .entry(name.to_owned())
                            .and_modify(|held: &mut i64| *held = (*held).min(bound))
                            .or_insert(bound);
                    }
                }
            }
        }
        Ok(bounds)
    }

    /// Returns each graph input value with its input name, in value order.
    pub fn input_values(&self) -> impl Iterator<Item = (ValueId, &str)> {
        self.values
            .iter()
            .filter_map(|value| Some((value.id(), value.binding().input_name()?)))
    }

    /// Binds tensors resolved by input name to the input values that read them.
    ///
    /// # Errors
    ///
    /// Returns a missing-input error if an input value has no resolved tensor.
    pub fn bind_inputs(
        &self,
        resolved: &HashMap<String, Tensor>,
    ) -> Result<HashMap<ValueId, Tensor>> {
        self.input_values()
            .map(|(value, name)| {
                Ok((
                    value,
                    resolved
                        .get(name)
                        .cloned()
                        .ok_or_else(|| Error::missing_input("bind inputs"))?,
                ))
            })
            .collect()
    }

    /// Returns one required graph input dimension by input name and axis.
    ///
    /// # Errors
    ///
    /// Returns a missing-input error if no IR input has this name, or an out-of-range error if `axis` exceeds its rank.
    #[cfg(feature = "cuda")]
    pub fn required_input_dimension(&self, input: &str, axis: usize) -> Result<i64> {
        let value = self
            .values
            .iter()
            .find(|value| value.binding().input_name() == Some(input))
            .ok_or_else(|| Error::missing_input("required input dimension"))?;
        value
            .shape()
            .dimensions()
            .get(axis)
            .copied()
            .ok_or_else(|| Error::out_of_range(format!("graph input `{input}` dimension {axis}")))
    }
}
