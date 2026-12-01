//! Models outside Singe's layers, as functions of named tensors: an exported CUDA program, or an imported ONNX file.
//! A task pipeline drives one through [`Forward`](forward::Forward), feeding it the inputs `optimum` names and reading the outputs it names.

pub mod forward;
#[cfg(feature = "cuda_13_4")]
pub mod generator;
#[cfg(feature = "onnx")]
pub mod onnx;
#[cfg(feature = "cuda_13_4")]
pub mod program;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::{Debug, Display, Formatter, Result as FormatResult},
    fs,
    hash::BuildHasher,
    path::Path,
    result::Result as StdResult,
};

use rand::{RngExt, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use singe::{DataType, Device, Error as SingeError, Shape, Tensor};

use crate::error::{Error, Result};

/// The sizes of an ONNX file's named dimensions and inputs that its steps import at.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shapes {
    /// Each named dimension's sizes, a step per combination of them.
    pub dimensions: BTreeMap<String, Vec<i64>>,
    /// The named dimensions every step follows at each run's size, within their range.
    pub ranges: BTreeMap<String, DimensionRange>,
    /// Inputs whose every axis is fixed.
    pub inputs: BTreeMap<String, Vec<i64>>,
}

/// The sizes a named dimension takes at run time: from `min`, which the file imports at, up to `max`, or without bound when `max` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimensionRange {
    pub min: i64,
    pub max: Option<i64>,
}

impl DimensionRange {
    #[must_use]
    pub fn holds(self, size: i64) -> bool {
        size >= self.min && self.max.is_none_or(|max| size <= max)
    }
}

impl Display for DimensionRange {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        match self.max {
            Some(max) => write!(f, "{}..{max}", self.min),
            None => write!(f, "{}..", self.min),
        }
    }
}

impl Shapes {
    #[must_use]
    pub fn combinations(&self) -> Vec<BTreeMap<String, i64>> {
        let mut combinations = vec![BTreeMap::new()];
        for (name, values) in &self.dimensions {
            combinations = combinations
                .into_iter()
                .flat_map(|combination| {
                    values.iter().map(move |&value| {
                        let mut combination = combination.clone();
                        combination.insert(name.clone(), value);
                        combination
                    })
                })
                .collect();
        }
        combinations
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub data_type: DataType,
    pub shape: Vec<i64>,
    pub axes: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub name: String,
    pub dimensions: BTreeMap<String, i64>,
    /// The named dimensions the step follows at each run's size, which its specs hold at their least.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ranges: BTreeMap<String, DimensionRange>,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    pub padded: BTreeSet<String>,
}

impl Display for Step {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        let dimensions = self
            .dimensions
            .iter()
            .map(|(name, size)| format!("{name}={size}"))
            .chain(
                self.ranges
                    .iter()
                    .map(|(name, range)| format!("{name}={range}")),
            )
            .collect::<Vec<_>>();
        write!(f, "{}", dimensions.join(" "))
    }
}

pub trait TensorFunction: Debug + Send + Sync {
    fn steps(&self) -> &[Step];

    fn run(
        &self,
        inputs: &HashMap<String, Tensor>,
        narrowed_by_caller: &[String],
    ) -> Result<HashMap<String, Tensor>>;
}

pub trait StepRunner: Debug + Send + Sync {
    fn device(&self) -> Device;

    fn run_step(&self, step: usize, inputs: Vec<Tensor>) -> Result<Vec<Tensor>>;
}

#[derive(Debug)]
pub struct Bucketed<R> {
    steps: Vec<Step>,
    runner: R,
}

impl<R: StepRunner> Bucketed<R> {
    pub fn create(steps: Vec<Step>, runner: R) -> Result<Self> {
        let Some(first) = steps.first() else {
            return Err(Error::invalid("a model of no steps"));
        };
        let interface = |specs: &[TensorSpec]| {
            specs
                .iter()
                .map(|spec| (spec.name.clone(), spec.axes.clone()))
                .collect::<Vec<_>>()
        };
        if steps.iter().any(|step| {
            interface(&step.inputs) != interface(&first.inputs)
                || interface(&step.outputs) != interface(&first.outputs)
                || step.padded != first.padded
                || step.ranges != first.ranges
        }) {
            return Err(Error::invalid(
                "steps of one model with different inputs, outputs, named axes, padded dimensions, or ranges",
            ));
        }
        Ok(Self { steps, runner })
    }

    fn sizes(&self, inputs: &HashMap<String, Tensor>) -> Result<BTreeMap<String, i64>> {
        let mut sizes = BTreeMap::new();
        for spec in &self.steps[0].inputs {
            let tensor = inputs
                .get(&spec.name)
                .ok_or_else(|| Error::invalid(format!("missing input {}", spec.name)))?;
            let dimensions = tensor.shape().dimensions();
            if dimensions.len() != spec.axes.len() {
                return Err(Error::invalid(format!(
                    "input {} of {} axes, where the model takes {}",
                    spec.name,
                    dimensions.len(),
                    spec.axes.len()
                )));
            }

            for (axis, (&size, name)) in dimensions.iter().zip(&spec.axes).enumerate() {
                match name {
                    Some(name) => {
                        if let Some(&other) = sizes.get(name)
                            && other != size
                        {
                            return Err(Error::invalid(format!(
                                "inputs whose dimension {name} is both {other} and {size}"
                            )));
                        }

                        sizes.insert(name.clone(), size);
                    }
                    None if size != spec.shape[axis] => {
                        return Err(Error::invalid(format!(
                            "input {} of {size} at axis {axis}, where the model takes {}",
                            spec.name, spec.shape[axis]
                        )));
                    }
                    None => {}
                }
            }
        }
        Ok(sizes)
    }

    fn pads(&self, name: &str, narrowed_by_caller: &[String]) -> bool {
        self.steps[0].padded.contains(name)
            || narrowed_by_caller.iter().any(|caller| caller == name)
    }

    fn choose(
        &self,
        sizes: &BTreeMap<String, i64>,
        narrowed_by_caller: &[String],
    ) -> Result<usize> {
        let cost = |step: &Step| {
            step.inputs
                .iter()
                .map(|spec| spec.shape.iter().map(|&size| size as f64).product::<f64>())
                .sum::<f64>()
        };
        let holds = |step: &Step| {
            sizes.iter().all(|(name, &size)| {
                if let Some(range) = step.ranges.get(name) {
                    return range.holds(size);
                }

                step.dimensions.get(name).is_some_and(|&step| {
                    if self.pads(name, narrowed_by_caller) {
                        size <= step
                    } else {
                        size == step
                    }
                })
            })
        };
        self.steps
            .iter()
            .enumerate()
            .filter(|(_, step)| holds(step))
            .min_by(|(_, first), (_, second)| cost(first).total_cmp(&cost(second)))
            .map(|(index, _)| index)
            .ok_or_else(|| self.no_step(sizes, narrowed_by_caller))
    }

    fn no_step(&self, sizes: &BTreeMap<String, i64>, narrowed_by_caller: &[String]) -> Error {
        let request = sizes
            .iter()
            .map(|(name, size)| format!("{name}={size}"))
            .collect::<Vec<_>>()
            .join(" ");
        let steps = self
            .steps
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let exact = sizes
            .keys()
            .filter(|name| {
                !self.pads(name, narrowed_by_caller) && !self.steps[0].ranges.contains_key(*name)
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        let rule = if exact.is_empty() {
            String::new()
        } else {
            format!(
                ", and {} must equal a step's, since the model cannot ignore padding there",
                exact.join(" and ")
            )
        };
        Error::invalid(format!(
            "inputs of {request}, which no exported step holds{rule}; the steps are {steps}"
        ))
    }
}

impl<R: StepRunner> TensorFunction for Bucketed<R> {
    fn steps(&self) -> &[Step] {
        &self.steps
    }

    fn run(
        &self,
        inputs: &HashMap<String, Tensor>,
        narrowed_by_caller: &[String],
    ) -> Result<HashMap<String, Tensor>> {
        let sizes = self.sizes(inputs)?;
        let index = self.choose(&sizes, narrowed_by_caller)?;
        let step = &self.steps[index];
        let device = self.runner.device();
        let feeds = step
            .inputs
            .iter()
            .map(|spec| {
                let tensor = inputs[&spec.name].cast(spec.data_type)?;
                // An axis of a ranged dimension takes the run's size rather than the step's.
                let shape = spec
                    .shape
                    .iter()
                    .zip(&spec.axes)
                    .map(|(&size, name)| {
                        name.as_ref()
                            .filter(|name| step.ranges.contains_key(*name))
                            .and_then(|name| sizes.get(name))
                            .copied()
                            .unwrap_or(size)
                    })
                    .collect::<Vec<_>>();
                padded(&tensor, &shape, device)
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = self.runner.run_step(index, feeds)?;
        if outputs.len() != step.outputs.len() {
            return Err(SingeError::missing_output("exported step").into());
        }

        step.outputs
            .iter()
            .zip(outputs)
            .map(|(spec, mut tensor)| {
                for (axis, name) in spec.axes.iter().enumerate() {
                    let Some(&size) = name.as_ref().and_then(|name| sizes.get(name)) else {
                        continue;
                    };
                    let axis = i64::try_from(axis).map_err(|_| SingeError::out_of_range("axis"))?;
                    tensor = tensor.narrow(axis, 0, size)?;
                }
                Ok((spec.name.clone(), tensor.contiguous()?))
            })
            .collect()
    }
}

fn padded(tensor: &Tensor, shape: &[i64], device: Device) -> Result<Tensor> {
    let tensor = tensor.contiguous()?;
    let dimensions = tensor.shape().dimensions();
    if dimensions == shape {
        return Ok(tensor.to_device(device)?);
    }

    let index = |value: i64| usize::try_from(value).map_err(|_| SingeError::out_of_range("shape"));
    let element = tensor.data_type().size_bytes();
    let bytes = tensor.to_bytes()?;
    let target = shape
        .iter()
        .map(|&size| index(size))
        .collect::<StdResult<Vec<_>, _>>()?;
    let source = dimensions
        .iter()
        .map(|&size| index(size))
        .collect::<StdResult<Vec<_>, _>>()?;
    let mut values = vec![0_u8; target.iter().product::<usize>() * element];
    if let Some((&width, outer)) = source.split_last() {
        let row = width * element;
        let rows = outer.iter().product::<usize>();
        for number in 0..rows {
            let mut rest = number;
            let mut offset = 0;
            let mut stride = target.last().copied().unwrap_or(1);
            for (&size, &length) in outer.iter().zip(&target[..outer.len()]).rev() {
                offset += (rest % size) * stride;
                rest /= size;
                stride *= length;
            }

            values[offset * element..offset * element + row]
                .copy_from_slice(&bytes[number * row..(number + 1) * row]);
        }
    } else {
        values.copy_from_slice(&bytes);
    }
    Ok(Tensor::from_bytes(
        device,
        tensor.data_type(),
        Shape::create(shape)?,
        &values,
    )?)
}

/// What a CUDA export wrote, and the files that run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportKind {
    /// `model_run`, which maps input files to output files, with a step per combination of the fixed sizes.
    Runner,
    /// `model_generate`, a generation loop over a program set, whose choosing steps have logits twins.
    Generator,
    /// `encoder_run` and `decoder_run`, an autoencoder's halves.
    Autoencoder,
}

impl Display for ExportKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        f.write_str(match self {
            Self::Runner => "runner",
            Self::Generator => "generator",
            Self::Autoencoder => "autoencoder",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationManifest {
    pub sequences: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_rows: Option<usize>,
    pub capacity: usize,
    pub page_size: usize,
    pub scratch_page: usize,
    pub table_length: usize,
    pub stop_tokens: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_patches: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportManifest {
    pub source: String,
    pub task: Option<String>,
    pub kind: ExportKind,
    pub architecture: String,
    pub multiprocessors: Option<u32>,
    pub libraries: Vec<String>,
    pub tuned: bool,
    pub steps: Vec<Step>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<GenerationManifest>,
}

impl ExportManifest {
    pub const FILE: &str = "export.json";

    pub fn read(directory: &Path) -> Result<Self> {
        let path = directory.join(Self::FILE);
        let text = fs::read_to_string(&path).map_err(Error::io(&path))?;
        serde_json::from_str(&text).map_err(Error::json(&path))
    }

    pub fn write(&self, directory: &Path) -> Result<()> {
        let path = directory.join(Self::FILE);
        let text = serde_json::to_string_pretty(self).map_err(Error::json(&path))?;
        fs::write(&path, text).map_err(Error::io(&path))
    }

    pub fn get_generation(&self) -> Result<&GenerationManifest> {
        if self.kind != ExportKind::Generator {
            return Err(Error::invalid(format!(
                "a {} export, where a generator was expected",
                self.kind
            )));
        }

        self.generation.as_ref().ok_or_else(|| {
            Error::invalid(format!(
                "a generator whose {} has no generation layout",
                Self::FILE
            ))
        })
    }
}

/// Returns inputs for running or tuning a step without data: floats uniform in -1 to 1, masks and booleans one, indices an indexing operation reads drawn below their entry in `bounds` from a fixed seed, so a gather reads rows across its table, positions counting along the last axis, and other integers zero.
pub fn example_inputs<S: BuildHasher>(
    specs: &[TensorSpec],
    bounds: &HashMap<String, i64, S>,
    device: Device,
) -> Result<HashMap<String, Tensor>> {
    specs
        .iter()
        .map(|spec| {
            let shape = Shape::create(spec.shape.clone())?;
            if spec.data_type.is_float() {
                let tensor = Tensor::uniform(device, shape, -1.0, 1.0, DataType::F32, None)?
                    .cast(spec.data_type)?;
                return Ok((spec.name.clone(), tensor));
            }

            let count = shape.element_count();
            let last = spec
                .shape
                .last()
                .and_then(|&last| usize::try_from(last).ok())
                .unwrap_or(1)
                .max(1);
            let bound = bounds.get(&spec.name).copied().filter(|&bound| bound > 0);
            let values = if spec.data_type == DataType::Bool || spec.name.contains("mask") {
                vec![1_i64; count]
            } else if let Some(bound) = bound {
                // Seeded, so every run of an export or a check reads the same indices.
                let mut random = StdRng::seed_from_u64(0);
                (0..count).map(|_| random.random_range(0..bound)).collect()
            } else if spec.name.contains("position") {
                (0..count)
                    .map(|index| i64::try_from(index % last).unwrap_or(0))
                    .collect()
            } else {
                vec![0; count]
            };
            let tensor = Tensor::from_vec(Device::Cpu, shape, values)?
                .cast(spec.data_type)?
                .to_device(device)?;
            Ok((spec.name.clone(), tensor))
        })
        .collect()
}

pub fn step_inputs<S: BuildHasher>(
    specs: &[TensorSpec],
    bounds: &HashMap<String, i64, S>,
    inputs: Option<&Path>,
    device: Device,
) -> Result<HashMap<String, Tensor>> {
    let mut generated = example_inputs(specs, bounds, device)?;
    let Some(path) = inputs else {
        return Ok(generated);
    };
    for (name, tensor) in read_inputs(path, device)? {
        let fits = specs.iter().any(|spec| {
            spec.name == name
                && spec.data_type == tensor.data_type()
                && spec.shape == tensor.shape().dimensions()
        });
        if fits {
            generated.insert(name, tensor);
        }
    }
    Ok(generated)
}

pub fn read_inputs(path: &Path, device: Device) -> Result<HashMap<String, Tensor>> {
    let bytes = fs::read(path).map_err(Error::io(path))?;
    let file = SafeTensors::deserialize(&bytes)
        .map_err(|error| Error::invalid(format!("safetensors file {}: {error}", path.display())))?;
    file.tensors()
        .into_iter()
        .map(|(name, view)| {
            let data_type = DataType::try_from(view.dtype())
                .map_err(|error| Error::unsupported(format!("input {name}: {error}")))?;
            let shape = view
                .shape()
                .iter()
                .map(|&size| i64::try_from(size).map_err(|_| SingeError::out_of_range("shape")))
                .collect::<StdResult<Vec<_>, _>>()?;
            let tensor = Tensor::from_bytes(device, data_type, Shape::create(shape)?, view.data())?;
            Ok((name, tensor))
        })
        .collect()
}
