//! `singe inspect` and `singe tasks`: what a model would serve, and which endpoints serve each task.

#[cfg(feature = "cuda_13_4")]
use std::collections::BTreeMap;
use std::{error::Error, path::Path};

use anyhow::Result;
#[cfg(not(feature = "cuda_13_4"))]
use anyhow::bail;
use singe::Device;
#[cfg(feature = "cuda_13_4")]
use singe::backend::cuda::{
    export::compiled::{device_multiprocessors, program_target},
    tuning::TuningRecordSet,
};
use singe_model::{
    Source,
    function::{
        ExportKind, ExportManifest, TensorSpec,
        onnx::{DeclaredSignature, declared_values},
    },
    model,
    task::Task,
};
use singe_server::registry::endpoints;

pub fn inspect(name: &str, device: Device) -> Result<()> {
    let path = Path::new(name);
    if path.join(ExportManifest::FILE).is_file() {
        return program(path);
    }

    if path.is_file()
        && path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
    {
        return onnx(path);
    }

    if path.join("model.onnx").is_file() {
        return onnx(&path.join("model.onnx"));
    }

    if path.is_file()
        && path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    {
        return records(path, device);
    }

    let source = Source::find(name)?;
    println!("directory: {}", source.directory().display());
    if let Some(file) = source.gguf() {
        println!("gguf file: {}", file.display());
    }

    println!("format: {:?}", source.format());
    println!("kind: {}", source.kind());
    let classes = source.classes()?;
    if !classes.is_empty() {
        println!("classes: {}", classes.join(", "));
    }

    match model::default_head(&source) {
        Ok(head) => println!("head: {}", head.id()),
        Err(error) => println!("head: none ({})", report(&error)),
    }

    match Task::default_for(&source) {
        Ok(task) => {
            println!("task: {}", task.id());
            println!("endpoints: {}", endpoints(task.id()).join(", "));
        }
        Err(error) => println!("task: none ({})", report(&error)),
    }

    if let Some(length) = source.context_length()? {
        println!("context length: {length}");
    }

    if let Some(data_type) = source.stored_data_type()? {
        println!("stored data type: {data_type}");
    }

    if let Some(quantization) = source.quantization()? {
        println!("quantization: {quantization}");
    }
    Ok(())
}

fn program(directory: &Path) -> Result<()> {
    let manifest = ExportManifest::read(directory)?;
    println!("exported from: {}", manifest.source);
    if let Some(task) = &manifest.task {
        println!("task: {task}");
        println!("endpoints: {}", endpoints(task).join(", "));
    }

    println!("kind: {}", manifest.kind);
    if let Some(generation) = &manifest.generation {
        println!("sequences: {}", generation.sequences);
        if let Some(rows) = generation.prompt_rows {
            println!("prompt step rows: {rows}");
        }

        println!("tokens per sequence: {}", generation.capacity);
        println!("page size: {}", generation.page_size);
        println!(
            "stop tokens: {}",
            generation
                .stop_tokens
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        if let Some(patches) = generation.image_patches {
            println!("most image patches: {patches}");
        }
    }

    println!("architecture: {}", manifest.architecture);
    match manifest.multiprocessors {
        Some(multiprocessors) => println!("multiprocessors: {multiprocessors}"),
        None => println!("multiprocessors: unknown, so kernels split work only to fill one"),
    }

    if manifest.libraries.is_empty() {
        println!("libraries: none");
    } else {
        println!("libraries: {}", manifest.libraries.join(", "));
    }

    println!("tuned: {}", manifest.tuned);
    if directory.join("tuning.json").is_file() {
        println!(
            "tuning records: {}, which `singe inspect` describes",
            directory.join("tuning.json").display()
        );
    }

    if manifest.kind == ExportKind::Runner
        && let Some(step) = manifest.steps.first()
    {
        let (padded, exact) = step
            .dimensions
            .keys()
            .partition::<Vec<_>, _>(|name| step.padded.contains(*name));
        let list = |names: Vec<&String>| {
            if names.is_empty() {
                "none".to_owned()
            } else {
                names
                    .iter()
                    .map(|name| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        };
        println!("padded up to a step: {}", list(padded));
        println!("matching a step exactly: {}", list(exact));
    }

    for step in &manifest.steps {
        println!("step {}:", step.name);
        for spec in &step.inputs {
            println!("  input {}", describe(spec));
        }
        for spec in &step.outputs {
            println!("  output {}", describe(spec));
        }
    }
    Ok(())
}

fn describe(spec: &TensorSpec) -> String {
    let axes = spec
        .shape
        .iter()
        .zip(&spec.axes)
        .map(|(size, axis)| {
            axis.as_ref()
                .map_or_else(|| size.to_string(), |name| format!("{name}={size}"))
        })
        .collect::<Vec<_>>();
    format!("{} {} [{}]", spec.name, spec.data_type, axes.join(", "))
}

/// Describes a tuning records file: where it was measured, whether it holds on `device`, what it chose, and the report of the tuning that made it.
#[cfg(feature = "cuda_13_4")]
fn records(path: &Path, device: Device) -> Result<()> {
    let records = TuningRecordSet::read(path)?;
    match records.environment() {
        Some(environment) => {
            println!(
                "measured: as {:?} on {} ({}, {} multiprocessors), driver {}, NVRTC {}, cuBLAS {}, cuDNN {}, emitter {}",
                environment.measurement,
                environment.device,
                environment.architecture,
                environment.multiprocessors,
                environment.driver,
                environment.nvrtc,
                environment.cublas,
                environment.cudnn,
                environment.emitter,
            );
            let here = program_target(device);
            let multiprocessors = device_multiprocessors(device);
            match records.mismatch(here, multiprocessors, environment.measurement) {
                Some(mismatch) => println!("here: does not hold, since it was made {mismatch}"),
                None if here.is_none() => {
                    println!(
                        "here: holds for these libraries; no GPU and nvcc to compare the architecture with"
                    );
                }
                None => println!("here: holds"),
            }
        }
        None => println!("measured: nowhere recorded, so it holds anywhere"),
    }

    let mut kinds = BTreeMap::<&str, (usize, usize)>::new();
    for (_, record) in records.entries() {
        let (count, faster) = kinds.entry(record.choice.kind()).or_default();
        *count += 1;
        *faster += usize::from(
            record
                .default_ns
                .is_some_and(|default| record.best_ns < default),
        );
    }

    println!("records: {}", records.len());
    for (kind, (count, faster)) in kinds {
        println!("  {kind}: {count}, {faster} timed faster than their default");
    }

    if let Some(report) = records.report() {
        print!("report:\n{report}");
    }
    Ok(())
}

#[cfg(not(feature = "cuda_13_4"))]
fn records(_path: &Path, _device: Device) -> Result<()> {
    bail!("describing tuning records in a build without CUDA")
}

fn onnx(path: &Path) -> Result<()> {
    let DeclaredSignature { inputs, outputs } = declared_values(path)?;
    for (kind, values) in [("input", inputs), ("output", outputs)] {
        for value in values {
            let data_type = value.data_type.map_or_else(
                || "unknown".to_owned(),
                |data_type| format!("{data_type:?}"),
            );
            let axes = value
                .axes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            println!("{kind} {} {data_type} [{}]", value.name, axes.join(", "));
        }
    }
    Ok(())
}

pub fn tasks() {
    for task in Task::ALL {
        if task.heads().is_empty() {
            println!("{}: no pipeline yet", task.id());
        } else {
            println!("{}: {}", task.id(), endpoints(task.id()).join(", "));
        }
    }
}

fn report(error: &dyn Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}
