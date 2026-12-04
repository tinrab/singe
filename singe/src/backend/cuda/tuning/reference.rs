use std::collections::{HashMap, HashSet};

use half::{bf16, f16};

use crate::{
    data_type::DataType,
    device::Device,
    dispatch::call,
    error::{Error, Result},
    graph::ir::{Graph as IrGraph, ValueId},
    shape::Shape,
    tensor::Tensor,
};

const COMPARED_ELEMENTS: usize = 1 << 18;

const EVALUATED_ON_HOST_BYTES: usize = 1 << 24;

pub struct Evaluated {
    pub values: HashMap<ValueId, Tensor>,
}

pub fn held_tensor(ir: &IrGraph, id: ValueId) -> Option<&Tensor> {
    ir.constant_tensor(id).or_else(|| ir.initializer_tensor(id))
}

pub fn evaluate(
    ir: &IrGraph,
    order: &[ValueId],
    inputs: &HashMap<String, Tensor>,
    device: Device,
) -> Result<Evaluated> {
    let mut values = HashMap::new();
    for (id, name) in ir.input_values() {
        if let Some(tensor) = inputs.get(name) {
            values.insert(id, tensor.to_device(device)?);
        }
    }

    let mut seen = HashSet::new();
    for &id in order {
        let Ok(operation) = ir.required_operation_for_value(id) else {
            continue;
        };
        let Some(opcode) = operation.opcode() else {
            continue;
        };
        if !seen.insert(operation.id()) {
            continue;
        }

        let operands = operation
            .inputs()
            .iter()
            .map(|input| {
                values
                    .get(input)
                    .or_else(|| held_tensor(ir, *input))
                    .ok_or_else(|| Error::missing_input("tuning evaluation"))?
                    .to_device(device)
            })
            .collect::<Result<Vec<_>>>()?;
        let operand_references = operands.iter().collect::<Vec<_>>();
        let outputs = call(opcode, operation.attributes().clone(), &operand_references)?;
        for (result, output) in operation.result_values().zip(outputs) {
            let bytes = output.element_count() * output.data_type().size_bytes();
            // A model's written caches would fill the device, so large results wait on the host.
            let output = if bytes >= EVALUATED_ON_HOST_BYTES {
                output.to_device(Device::Cpu)?
            } else {
                output
            };
            values.insert(result, output);
        }
    }
    Ok(Evaluated { values })
}

impl Evaluated {
    pub fn expected(&self, ir: &IrGraph, id: ValueId) -> Result<Expected> {
        Expected::create(
            self.values
                .get(&id)
                .or_else(|| held_tensor(ir, id))
                .ok_or_else(|| Error::missing_output("tuning evaluation"))?,
        )
    }
}

fn decode(data_type: DataType, bytes: &[u8], out: &mut Vec<f64>) -> Result<()> {
    out.clear();
    match data_type {
        DataType::F64 => out.extend(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|value| f64::from_ne_bytes(*value)),
        ),
        DataType::F32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f64::from(f32::from_ne_bytes(*value))),
        ),
        DataType::Bf16 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|value| f64::from(bf16::from_ne_bytes(*value))),
        ),
        DataType::F16 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|value| f64::from(f16::from_ne_bytes(*value))),
        ),
        DataType::I64 => out.extend(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|value| i64::from_ne_bytes(*value) as f64),
        ),
        DataType::I32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f64::from(i32::from_ne_bytes(*value))),
        ),
        DataType::Bool | DataType::U8 => out.extend(bytes.iter().map(|&value| f64::from(value))),
        // What no comparison has needed yet goes through a host cast.
        _ => {
            let count = i64::try_from(bytes.len() / data_type.size_bytes())
                .map_err(|_| Error::out_of_range("tuning comparison elements"))?;
            out.extend(
                Tensor::from_bytes(Device::Cpu, data_type, Shape::create([count])?, bytes)?
                    .cast(DataType::F64)?
                    .to_vec::<f64>()?,
            );
        }
    }
    Ok(())
}

fn all_chunks(
    values: (DataType, &[u8]),
    other: Option<(DataType, &[u8])>,
    mut visit: impl FnMut(&[f64], &[f64]) -> bool,
) -> Result<bool> {
    let (mut chunk, mut other_chunk) = (Vec::new(), Vec::new());
    let count = values.1.len() / values.0.size_bytes().max(1);
    let mut start = 0;
    while start < count {
        // Decoding in chunks keeps comparing a model's caches cheap for the host.
        let length = COMPARED_ELEMENTS.min(count - start);
        let size = values.0.size_bytes();
        decode(
            values.0,
            &values.1[start * size..(start + length) * size],
            &mut chunk,
        )?;
        other_chunk.clear();
        if let Some((data_type, bytes)) = other {
            let size = data_type.size_bytes();
            decode(
                data_type,
                &bytes[start * size..(start + length) * size],
                &mut other_chunk,
            )?;
        }

        if !visit(&chunk, &other_chunk) {
            return Ok(false);
        }

        start += length;
    }
    Ok(true)
}

#[derive(Debug, Clone)]
pub struct Expected {
    data_type: DataType,
    bytes: Vec<u8>,
    magnitude: f64,
}

impl Expected {
    pub fn create(tensor: &Tensor) -> Result<Self> {
        Self::from_bytes(tensor.data_type(), tensor.to_bytes()?)
    }

    pub fn from_bytes(data_type: DataType, bytes: Vec<u8>) -> Result<Self> {
        let mut magnitude = 1.0_f64;
        all_chunks((data_type, &bytes), None, |chunk, _| {
            for entry in chunk.iter().filter(|entry| entry.is_finite()) {
                magnitude = magnitude.max(entry.abs());
            }
            true
        })?;
        Ok(Self {
            data_type,
            bytes,
            magnitude,
        })
    }

    const fn element_count(&self) -> usize {
        self.bytes.len() / self.data_type.size_bytes()
    }

    #[cfg(test)]
    pub fn shifted(&self, amount: f64) -> Result<Self> {
        let count = i64::try_from(self.element_count())
            .map_err(|_| Error::out_of_range("tuning comparison elements"))?;
        let values = Tensor::from_bytes(
            Device::Cpu,
            self.data_type,
            Shape::create([count])?,
            &self.bytes,
        )?;
        Self::create(&values.add_scalar(amount)?)
    }

    pub fn agrees(&self, data_type: DataType, actual: &[u8], tolerance: f64) -> Result<bool> {
        if actual.len() / data_type.size_bytes() != self.element_count() {
            return Ok(false);
        }

        let tolerance = tolerance * self.magnitude;
        all_chunks(
            (data_type, actual),
            Some((self.data_type, &self.bytes)),
            |value, reference| {
                value.iter().zip(reference).all(|(value, reference)| {
                    value == reference
                        || (value.is_nan() && reference.is_nan())
                        || (value - reference).abs() <= tolerance
                })
            },
        )
    }
}

pub fn tolerance(data_type: DataType, reduced: u64) -> f64 {
    // Relative to the reference's largest magnitude: the type's rounding, and what summing `reduced` terms in another order adds, which grows with the square root of the length.
    let (rounding, accumulated) = match data_type {
        DataType::F16 => (1e-2, f64::from(f32::EPSILON)),
        DataType::Bf16 => (4e-2, f64::from(f32::EPSILON)),
        DataType::F32 => (1e-4, f64::from(f32::EPSILON)),
        DataType::F64 => (1e-9, f64::EPSILON),
        _ => return 0.0,
    };
    rounding + 2.0 * accumulated * (reduced as f64).sqrt()
}

pub fn agrees(
    rounding: DataType,
    scale: f64,
    tensor: &Tensor,
    expected: &Expected,
) -> Result<bool> {
    expected.agrees(
        tensor.data_type(),
        &tensor.to_bytes()?,
        scale * tolerance(rounding, 0),
    )
}
