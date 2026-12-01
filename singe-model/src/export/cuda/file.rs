use std::{
    collections::HashMap,
    env, fmt, fs, iter,
    path::{self, Path},
    process,
    sync::Arc,
    time::Duration,
};

use singe::{
    DataType, Device, Error as SingeError, Tensor,
    backend::cuda::{
        export::{
            CudaExport, GpuArchitecture, Library, ProgramValue,
            compiled::{CompiledProgram, build_written_runner},
        },
        tuning::TuningRecordSet,
    },
    graph::Graph,
    onnx::WeightPlacement,
};

use crate::{
    error::{Error, Result},
    export::{
        Compared, compare,
        cuda::WeightsFile,
        matched_lines,
        onnx::{self, ExportOptions},
    },
    function::{
        ExportManifest, Shapes, Step, TensorFunction, TensorSpec,
        onnx::{Imported, import},
        program,
    },
    processor::text::{EncodeOptions, TextInput, TextTokenizer},
    source::Source,
    task::Task,
    tune::TuneConfig,
};

#[derive(Debug, Clone)]
pub struct FileExport {
    pub architecture: GpuArchitecture,
    pub multiprocessors: Option<u32>,
    pub device: Device,
    pub shapes: Shapes,
    pub libraries: Vec<Library>,
    pub fusion: bool,
    pub state_functions: bool,
    pub weights: WeightsFile,
    pub tuning: Option<TuneConfig>,
    pub timed_runs: Option<usize>,
    pub build: Build,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Build {
    #[default]
    Write,
    Library,
    Check,
}

#[derive(Debug)]
pub struct FileExported {
    pub manifest: ExportManifest,
    pub records: Option<TuningRecordSet>,
    pub checks: Vec<String>,
    pub timing: Option<ProgramTiming>,
}

/// How long runs of a built program took, from `model_run` to `model_finish` on the host clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramTiming {
    pub runs: usize,
    pub median: Duration,
    pub tenth: Duration,
    pub ninetieth: Duration,
}

impl ProgramTiming {
    fn of(mut times: Vec<Duration>) -> Result<Self> {
        times.sort_unstable();
        let at = |fraction: usize| times.get(times.len() * fraction / 10).copied();
        let (Some(median), Some(tenth), Some(ninetieth)) = (at(5), at(1), at(9)) else {
            return Err(Error::invalid("timing a program over no runs"));
        };
        Ok(Self {
            runs: times.len(),
            median,
            tenth,
            ninetieth,
        })
    }
}

impl fmt::Display for ProgramTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let milliseconds = |duration: Duration| duration.as_secs_f64() * 1e3;
        write!(
            f,
            "timed {} runs: median {:.3} ms, 10th percentile {:.3} ms, 90th percentile {:.3} ms",
            self.runs,
            milliseconds(self.median),
            milliseconds(self.tenth),
            milliseconds(self.ninetieth),
        )
    }
}

pub fn export_file(path: &Path, output: &Path, options: &FileExport) -> Result<FileExported> {
    export_imported(
        path,
        output,
        options,
        path.display().to_string(),
        None,
        None,
    )
}

pub fn export_snapshot(
    name: &str,
    task: Task,
    data_type: DataType,
    output: &Path,
    options: &FileExport,
) -> Result<FileExported> {
    let source = Source::find(name)?;
    // A directory is recorded absolute, so serving the program from elsewhere finds the same snapshot.
    let recorded = if Path::new(name).is_dir() {
        path::absolute(name)
            .map_err(Error::io(Path::new(name)))?
            .to_string_lossy()
            .into_owned()
    } else {
        name.to_owned()
    };
    let scratch = env::temp_dir().join(format!("singe-export-{}", process::id()));
    let written = onnx::program(
        &source,
        task,
        &ExportOptions {
            data_type,
            weights: WeightPlacement::Beside,
            input_shape: None,
        },
    )
    .and_then(|(program, state)| onnx::write(&program, &state, &scratch, WeightPlacement::Beside));
    let tokenizer = TextTokenizer::load(&source).ok();
    let exported = written.and_then(|()| {
        export_imported(
            &scratch.join("model.onnx"),
            output,
            options,
            recorded,
            Some(task),
            tokenizer.as_ref(),
        )
    });
    let removed = fs::remove_dir_all(&scratch).map_err(Error::io(&scratch));
    let exported = exported?;
    removed?;
    Ok(exported)
}

fn export_imported(
    path: &Path,
    output: &Path,
    options: &FileExport,
    source: String,
    task: Option<Task>,
    tokenizer: Option<&TextTokenizer>,
) -> Result<FileExported> {
    if let Some(name) = options.shapes.ranges.keys().next() {
        return Err(Error::unsupported(format!(
            "a program whose dimension {name} has a range, since a program's steps are fixed; give it sizes with --dim"
        )));
    }

    let imported = import(path, &options.shapes, options.device)?;
    let mut export = CudaExport::new(options.architecture)
        .with_multiprocessors(options.multiprocessors)
        .with_fusion(options.fusion)
        .with_state_functions(options.state_functions)
        .with_libraries(options.libraries.clone());
    let tune_inputs = options
        .tuning
        .as_ref()
        .and_then(|tuning| tuning.inputs.as_deref());
    let step_graphs = imported
        .iter()
        .map(|imported| {
            let (graph, mut inputs) = imported.graph_inputs(tune_inputs, options.device)?;
            // Random token ids hold no special tokens, so a model that pools at one would compare zeros.
            if let Some(tokenizer) = tokenizer.filter(|_| tune_inputs.is_none()) {
                write_sample_texts(tokenizer, &mut inputs)?;
            }
            Ok((graph, inputs))
        })
        .collect::<Result<Vec<_>>>()?;
    let records = options
        .tuning
        .as_ref()
        .map(|tuning| {
            tuning.get_program_records(
                options.architecture,
                options.device,
                export.lowering_policy(),
                output,
                || Ok(step_graphs.clone()),
            )
        })
        .transpose()?;
    if let Some(records) = &records {
        export = export.with_tuning_records(records.clone());
    }

    fs::create_dir_all(output).map_err(Error::io(output))?;
    let WrittenProgram { steps, held } =
        write_program(&imported, &step_graphs, &export, output, options.weights)?;
    let manifest = ExportManifest {
        source,
        task: task.map(|task| task.id().to_owned()),
        architecture: options.architecture.to_string(),
        multiprocessors: export.multiprocessors(),
        libraries: options
            .libraries
            .iter()
            .map(|library| library.name().to_owned())
            .collect(),
        tuned: records.is_some(),
        steps,
    };
    manifest.write(output)?;

    let timing = options
        .timed_runs
        .filter(|_| options.build != Build::Write)
        .map(|runs| time_program(output, held.clone(), &step_graphs, runs));
    let checks = match options.build {
        Build::Write => Vec::new(),
        Build::Library | Build::Check => {
            let function = program::open(output, held)?;
            if imported.len() == 1 {
                build_written_runner(output, "model")?;
            }

            if options.build == Build::Check {
                let mut comparisons = Vec::new();
                for (imported, (_, inputs)) in imported.iter().zip(&step_graphs) {
                    comparisons.extend(check(imported, inputs, &*function)?);
                }
                matched_lines(comparisons)?
            } else {
                Vec::new()
            }
        }
    };
    Ok(FileExported {
        manifest,
        records,
        checks,
        timing: timing.transpose()?,
    })
}

const SAMPLE_TEXTS: &[&str] = &[
    "A cat sleeps on a red couch.",
    "The cargo train leaves the station at noon.",
    "Two rockets stand beside the launch tower.",
    "Conveyor belts carry iron plates to the assemblers.",
];

fn write_sample_texts(
    tokenizer: &TextTokenizer,
    inputs: &mut HashMap<String, Tensor>,
) -> Result<()> {
    let Some(tokens) = inputs.get("input_ids") else {
        return Ok(());
    };
    let &[rows, length] = tokens.shape().dimensions() else {
        return Ok(());
    };
    let (device, shape) = (tokens.device(), tokens.shape().clone());
    let count = |size: i64| usize::try_from(size).map_err(|_| SingeError::out_of_range("tokens"));
    let (rows, length) = (count(rows)?, count(length)?);
    let texts = SAMPLE_TEXTS
        .iter()
        .cycle()
        .take(rows)
        .map(|&text| TextInput::Single(text))
        .collect::<Vec<_>>();
    let options = EncodeOptions {
        max_length: Some(length),
        ..EncodeOptions::default()
    };
    let (mut ids, mut mask) = (Vec::new(), Vec::new());
    for row in tokenizer.encode_inputs(&texts, &options, Device::Cpu)?.rows {
        let padding = length.saturating_sub(row.ids.len());
        mask.extend(iter::repeat_n(1_i64, row.ids.len()).chain(iter::repeat_n(0, padding)));
        ids.extend(row.ids.into_iter().chain(iter::repeat_n(0, padding)));
    }

    for (name, values) in [("input_ids", ids), ("attention_mask", mask)] {
        if let Some(data_type) = inputs.get(name).map(Tensor::data_type) {
            let tensor = Tensor::from_vec(Device::Cpu, shape.clone(), values)?
                .cast(data_type)?
                .to_device(device)?;
            inputs.insert(name.to_owned(), tensor);
        }
    }
    Ok(())
}

// Runs before the timed ones: the first launches each step, the second captures the CUDA graph the others replay, and the rest let the GPU's clocks settle.
const UNTIMED_RUNS: usize = 20;

fn time_program(
    output: &Path,
    held: Option<Arc<Vec<u8>>>,
    step_graphs: &[(Graph, HashMap<String, Tensor>)],
    runs: usize,
) -> Result<ProgramTiming> {
    let program = match held {
        Some(weights) => CompiledProgram::open_with_weights(output.to_owned(), weights)?,
        None => CompiledProgram::open(output.to_owned())?,
    };
    let ([step], [(_, inputs)]) = (program.steps(), step_graphs) else {
        return Err(Error::unsupported("timing a program of several steps"));
    };
    let operands = step
        .inputs
        .iter()
        .map(|value| {
            inputs
                .get(&value.graph_name)
                .cloned()
                .ok_or_else(|| Error::invalid(format!("no input {} to time", value.graph_name)))
        })
        .collect::<Result<Vec<_>>>()?;
    let instance = program.instance()?;
    instance.timed_runs(&operands, UNTIMED_RUNS)?;
    ProgramTiming::of(instance.timed_runs(&operands, runs)?)
}

struct WrittenProgram {
    steps: Vec<Step>,
    held: Option<Arc<Vec<u8>>>,
}

fn write_program(
    imported: &[Imported],
    step_graphs: &[(Graph, HashMap<String, Tensor>)],
    export: &CudaExport,
    output: &Path,
    weights: WeightsFile,
) -> Result<WrittenProgram> {
    let mut steps = imported
        .iter()
        .map(|imported| imported.step.clone())
        .collect::<Vec<_>>();
    let graphs = step_graphs
        .iter()
        .map(|(graph, _)| graph)
        .collect::<Vec<_>>();
    if let [graph] = graphs.as_slice() {
        let program = export.export(graph)?;
        order(&mut steps[0], &program.inputs, &program.outputs)?;
        let held = match weights {
            WeightsFile::Written => {
                program.write_to(output, "model")?;
                None
            }
            WeightsFile::Omitted => Some(Arc::new(program.write_code_to(output, "model")?)),
        };
        return Ok(WrittenProgram { steps, held });
    }

    let named = steps
        .iter()
        .zip(&graphs)
        .map(|(step, graph)| (step.name.as_str(), *graph))
        .collect::<Vec<_>>();
    let set = export.export_steps(&named)?;
    for step in &mut steps {
        let entry = set
            .entries
            .iter()
            .find(|entry| entry.name == step.name)
            .ok_or_else(|| Error::invalid(format!("an export without the step {}", step.name)))?;
        order(step, &entry.program.inputs, &entry.program.outputs)?;
    }

    let held = match weights {
        WeightsFile::Written => {
            set.write_to(output, "model")?;
            None
        }
        WeightsFile::Omitted => Some(Arc::new(set.write_code_to(output, "model")?)),
    };
    Ok(WrittenProgram { steps, held })
}

fn order(step: &mut Step, inputs: &[ProgramValue], outputs: &[ProgramValue]) -> Result<()> {
    if let Some(value) = outputs.iter().find(|value| value.count.is_some()) {
        return Err(Error::unsupported(format!(
            "output {}, whose size depends on the input's values, in an exported step",
            value.graph_name
        )));
    }

    let ordered = |specs: &[TensorSpec], values: &[ProgramValue]| {
        values
            .iter()
            .map(|value| {
                specs
                    .iter()
                    .find(|spec| spec.name == value.graph_name)
                    .cloned()
                    .ok_or_else(|| {
                        Error::invalid(format!(
                            "a program value {}, which the graph lacks",
                            value.graph_name
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()
    };
    step.inputs = ordered(&step.inputs, inputs)?;
    step.outputs = ordered(&step.outputs, outputs)?;
    Ok(())
}

fn check(
    imported: &Imported,
    inputs: &HashMap<String, Tensor>,
    function: &dyn TensorFunction,
) -> Result<Vec<Compared>> {
    let expected = imported.model.run(inputs)?;
    let got = function.run(inputs, &[])?;
    imported
        .step
        .outputs
        .iter()
        .map(|spec| {
            let (Some(want), Some(have)) = (expected.get(&spec.name), got.get(&spec.name)) else {
                return Err(Error::invalid(format!(
                    "a check of step {} without its output {}",
                    imported.step.name, spec.name
                )));
            };
            compare(&format!("{} {}", imported.step.name, spec.name), want, have)
        })
        .collect()
}
