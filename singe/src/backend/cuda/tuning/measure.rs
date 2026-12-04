use std::{
    collections::HashMap,
    error::Error as StdError,
    fs,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use crate::{
    backend::{
        cuda::{
            CudaStream, clear_cache,
            export::{
                BufferKind, CudaExport, CudaProgram, ProgramArtifact,
                compiled::{CompiledProgram, ProgramInstance},
            },
            tuning::{
                comparison::Comparison,
                library::LibraryRecorder,
                plan::{MeasureError, Measured, PlanRunner, nanoseconds},
                records::{Measurement, TunedChoice, TuningRecordSet},
                report::{Attempt, CandidateFailure, FailureStage, SelfComparison, TimeSpent},
                timed_graph::{Judging, TimedGraph, judged, restore_written},
                timing::{EventTimer, median},
                tune::GraphTuneOptions,
            },
        },
        registry::CudaGraphProvider,
    },
    device::Device,
    error::{Error, Result},
    graph::{GraphExecutor, GraphPrepareOptions},
    tensor::Tensor,
};

const BUILT_PROGRAMS: usize = 2;

const TURN_RUNS: usize = 2;

const ROUNDS_PER_RUN: usize = 4;

const BASELINE_MADE_FIRST: &[bool] = &[true, false, false, true, false];

const BLOCK_PAIRS: usize = 6;

fn measured_median(samples: Vec<Duration>) -> Attempt<Duration> {
    median(samples).ok_or_else(|| CandidateFailure::at(FailureStage::Run, "no times"))
}

fn check_memory_limit(bytes: u64, memory_limit: Option<u64>) -> Attempt<(), MeasureError> {
    match memory_limit {
        Some(limit) if bytes > limit => Err(MeasureError::OverMemory(bytes)),
        _ => Ok(()),
    }
}

fn prepare_executor(
    timed: &TimedGraph,
    records: &TuningRecordSet,
    device: Device,
    options: &GraphTuneOptions,
) -> Attempt<GraphExecutor, MeasureError> {
    let cuda = timed.cuda_options(&options.policy, records.clone());
    timed
        .graph
        .prepare(GraphPrepareOptions::new(device).with_cuda_options(cuda))
        .map_err(|error| {
            // A library that refuses what the records chose leaves nothing timed, which is how a candidate learns that one is refused.
            if refused_by_library(&error) {
                MeasureError::Refused
            } else {
                CandidateFailure::from_error(FailureStage::Prepare, &error).into()
            }
        })
}

fn refused_by_library(error: &(dyn StdError + 'static)) -> bool {
    let mut cause = Some(error);
    while let Some(error) = cause {
        if matches!(
            error.downcast_ref::<Error>(),
            Some(Error::ConfigurationRefused { .. } | Error::LibraryRefused { .. })
        ) {
            return true;
        }

        cause = error.source();
    }
    false
}

pub fn listed_library_choices(
    timed: &TimedGraph,
    records: &TuningRecordSet,
    device: Device,
    options: &GraphTuneOptions,
    key: &str,
    provider: CudaGraphProvider,
) -> Vec<TunedChoice> {
    let recorder = LibraryRecorder::default();
    let cuda = timed
        .cuda_options(
            &options.policy,
            records.clone().measured_as(Measurement::GraphReplay),
        )
        .with_library_recorder(recorder.clone());
    if timed
        .graph
        .prepare(GraphPrepareOptions::new(device).with_cuda_options(cuda))
        .is_err()
    {
        return Vec::new();
    }
    recorder.take(key, provider).unwrap_or_default()
}

struct Prepared<'a> {
    agrees: bool,
    bytes: u64,
    runs: RunTarget<'a>,
}

enum RunTarget<'a> {
    Replay {
        executor: Box<GraphExecutor>,
        inputs: &'a HashMap<String, Tensor>,
        stream: CudaStream,
        timer: EventTimer,
    },
    Program {
        instance: ProgramInstance,
        operands: Vec<Tensor>,
    },
}

impl Prepared<'_> {
    fn timed(&mut self, runs: usize) -> Attempt<Vec<Duration>> {
        match &mut self.runs {
            RunTarget::Replay {
                executor,
                inputs,
                stream,
                timer,
            } => (0..runs)
                .map(|_| {
                    let (elapsed, (_, written_back)) = timer.time(stream, |finish| {
                        executor.run_on_then(inputs, stream, |stream| finish(stream))
                    })?;
                    Ok(elapsed + written_back)
                })
                .collect::<Result<Vec<_>>>()
                .map_err(|error| CandidateFailure::from_error(FailureStage::Run, &error)),
            RunTarget::Program { instance, operands } => instance
                .timed_runs(operands, runs)
                .map_err(|error| CandidateFailure::from_error(FailureStage::Run, &error)),
        }
    }

    fn turn(&mut self) -> Attempt<Duration> {
        // Only the last run of a turn is timed, so a candidate is not timed on what the other left in the caches.
        self.timed(TURN_RUNS)?
            .pop()
            .ok_or_else(|| CandidateFailure::at(FailureStage::Run, "no times"))
    }
}

pub struct Measurer<'a> {
    device: Device,
    options: &'a GraphTuneOptions,
    built: Vec<(String, Attempt<CompiledProgram>)>,
    kept_builds: usize,
    forced_from_table: bool,
    spent: TimeSpent,
}

impl<'a> Measurer<'a> {
    pub fn new(device: Device, options: &'a GraphTuneOptions) -> Self {
        // Each build holds a host copy of its weights, so a whole graph keeps only the best plan and the one it is compared with.
        Self {
            device,
            options,
            built: Vec::new(),
            kept_builds: BUILT_PROGRAMS,
            forced_from_table: false,
            spent: TimeSpent::default(),
        }
    }

    pub fn for_choice_points(device: Device, options: &'a GraphTuneOptions) -> Self {
        let mut measurer = Self::new(device, options);
        measurer.kept_builds = usize::MAX;
        measurer.forced_from_table = true;
        measurer
    }

    pub const fn spent(&self) -> &TimeSpent {
        &self.spent
    }

    fn is_program(&self) -> bool {
        self.options.measurement == Measurement::Program
    }

    fn exported(
        &mut self,
        timed: &TimedGraph,
        records: &TuningRecordSet,
    ) -> Attempt<(CudaProgram, ProgramArtifact)> {
        let started = Instant::now();
        let exported = export_program(timed, records, self.options, self.forced_from_table);
        let exported = exported.and_then(|program| {
            let files = program
                .render("model")
                .map_err(|error| CandidateFailure::from_error(FailureStage::Export, &error))?;
            Ok((program, files))
        });
        self.spent.export_ns += nanoseconds(started.elapsed());
        exported
    }

    fn remember(&mut self, source: String, built: Attempt<CompiledProgram>) {
        if self.built.len() >= self.kept_builds {
            drop(self.built.remove(0));
        }

        self.built.push((source, built));
    }

    pub fn build_ahead(&mut self, timed: &TimedGraph, candidates: &[TuningRecordSet]) {
        // Building every candidate before timing any keeps builds from running beside a timing.
        self.built.clear();
        if !self.is_program() || candidates.is_empty() {
            return;
        }

        let mut pending = Vec::new();
        let mut sources = Vec::new();
        for records in candidates {
            // What cannot export says so when it is timed.
            let Ok((program, files)) = self.exported(timed, records) else {
                continue;
            };
            let source = source_of(&files);
            if self
                .options
                .memory_limit
                .is_some_and(|limit| program_bytes(&program) > limit)
                || sources.contains(&source)
            {
                continue;
            }

            sources.push(source);
            pending.push((program, files, candidate_directory(self.options)));
        }

        let directories = pending
            .iter()
            .map(|(_, _, directory)| directory.clone())
            .collect::<Vec<_>>();
        let started = Instant::now();
        let built = CompiledProgram::create_many(pending, self.options.build_jobs);
        self.spent.build_ns += nanoseconds(started.elapsed());
        for ((source, built), directory) in sources.into_iter().zip(built).zip(directories) {
            let built = built.map_err(|error| failed_build(&directory, &error));
            self.built.push((source, built));
        }
    }

    fn compiled(
        &mut self,
        program: &CudaProgram,
        files: &ProgramArtifact,
    ) -> Attempt<CompiledProgram> {
        let source = source_of(files);
        if let Some(index) = self.built.iter().position(|(built, _)| *built == source) {
            let entry = self.built.remove(index);
            let compiled = entry.1.clone();
            self.built.push(entry);
            return compiled;
        }

        let started = Instant::now();
        let compiled = build_program(program, self.options);
        self.spent.build_ns += nanoseconds(started.elapsed());
        self.remember(source, compiled.clone());
        compiled
    }

    fn prepare<'s>(
        &mut self,
        timed: &'s TimedGraph,
        records: &TuningRecordSet,
        memory_limit: Option<u64>,
        judging: Judging,
    ) -> Attempt<Prepared<'s>, MeasureError> {
        restore_written(timed)
            .map_err(|error| CandidateFailure::from_error(FailureStage::Run, &error))?;
        if self.is_program() {
            let (program, files) = self.exported(timed, records)?;
            let bytes = program_bytes(&program);
            check_memory_limit(bytes, memory_limit)?;
            let compiled = self.compiled(&program, &files)?;
            return self.prepare_program(timed, &program, &files, &compiled, bytes, judging);
        }
        self.prepare_replay(timed, records, memory_limit, judging)
    }

    fn prepare_replay<'s>(
        &mut self,
        timed: &'s TimedGraph,
        records: &TuningRecordSet,
        memory_limit: Option<u64>,
        judging: Judging,
    ) -> Attempt<Prepared<'s>, MeasureError> {
        let failed = |error: &Error| CandidateFailure::from_error(FailureStage::Run, error);
        let started = Instant::now();
        let mut executor = prepare_executor(timed, records, self.device, self.options)?;
        let memory = executor
            .memory_stats()
            .map_err(|error| CandidateFailure::from_error(FailureStage::Prepare, &error))?;
        let bytes = u64::try_from(
            memory.active_workspace_bytes() + memory.active_replay_allocation_bytes(),
        )
        .unwrap_or(u64::MAX);
        check_memory_limit(bytes, memory_limit)?;
        let stream = CudaStream::create(self.device).map_err(|error| failed(&error))?;
        let timer = EventTimer::create(self.device).map_err(|error| failed(&error))?;
        self.spent.create_ns += nanoseconds(started.elapsed());
        // The first run warms the kernels and caches, and what it leaves is what this candidate computes.
        let started = Instant::now();
        let outputs = executor
            .run_on(&timed.inputs, &stream)
            .map_err(|error| failed(&error))?;
        stream.synchronize().map_err(|error| failed(&error))?;
        self.spent.run_ns += nanoseconds(started.elapsed());
        let started = Instant::now();
        let agrees = judged(timed, judging, outputs, || {
            let outputs = executor
                .run_on(&timed.inputs, &stream)
                .map_err(|error| failed(&error))?;
            stream.synchronize().map_err(|error| failed(&error))?;
            Ok(outputs)
        })?;
        self.spent.check_ns += nanoseconds(started.elapsed());
        Ok(Prepared {
            agrees,
            bytes,
            runs: RunTarget::Replay {
                executor: Box::new(executor),
                inputs: &timed.inputs,
                stream,
                timer,
            },
        })
    }

    fn prepare_program<'s>(
        &mut self,
        timed: &'s TimedGraph,
        program: &CudaProgram,
        files: &ProgramArtifact,
        compiled: &CompiledProgram,
        bytes: u64,
        judging: Judging,
    ) -> Attempt<Prepared<'s>, MeasureError> {
        let failed = |error: &(dyn StdError + 'static)| {
            CandidateFailure::from_error(FailureStage::Run, error)
        };
        let started = Instant::now();
        let instance = compiled.instance_with_table(self.device, &files.library_table);
        self.spent.create_ns += nanoseconds(started.elapsed());
        // A program fails to start when a library refuses what its records had it run, which is how a candidate learns that one is refused.
        let instance = match instance {
            Ok(instance) => instance,
            Err(error) if error.is_library_refusal() => return Err(MeasureError::Refused),
            Err(error) => return Err(failed(&error).into()),
        };

        let operands = program
            .inputs
            .iter()
            .map(|input| {
                timed.inputs.get(&input.graph_name).cloned().ok_or_else(|| {
                    CandidateFailure::at(
                        FailureStage::Run,
                        format!("no input {}", input.graph_name),
                    )
                })
            })
            .collect::<Attempt<Vec<_>, _>>()?;
        let started = Instant::now();
        let outputs = instance.run(&operands, 1).map_err(|error| failed(&error))?;
        self.spent.run_ns += nanoseconds(started.elapsed());
        let started = Instant::now();
        let agrees = judged(timed, judging, outputs, || {
            instance.run(&operands, 1).map_err(|error| failed(&error))
        })?;
        self.spent.check_ns += nanoseconds(started.elapsed());
        Ok(Prepared {
            agrees,
            bytes,
            runs: RunTarget::Program { instance, operands },
        })
    }

    pub fn measure(
        &mut self,
        timed: &TimedGraph,
        records: &TuningRecordSet,
        memory_limit: Option<u64>,
    ) -> Attempt<Measured, MeasureError> {
        let mut prepared = self.prepare(timed, records, memory_limit, Judging::Compare)?;
        let started = Instant::now();
        let samples = prepared.timed(self.options.runs.max(1))?;
        self.spent.run_ns += nanoseconds(started.elapsed());
        Ok(Measured {
            agrees: prepared.agrees,
            median: measured_median(samples)?,
            bytes: prepared.bytes,
        })
    }

    pub fn compare(
        &mut self,
        timed: &TimedGraph,
        baseline: &TuningRecordSet,
        candidate: &TuningRecordSet,
    ) -> Attempt<Comparison, MeasureError> {
        // One instance can differ from another of the same plan for as long as it lives, so each pair is made afresh.
        // The order they are made in has no period of two, since an allocator reusing memory in a fixed order could otherwise give each side the same place in every pair.
        let mut pairs = Vec::with_capacity(BASELINE_MADE_FIRST.len());
        for &made_first in BASELINE_MADE_FIRST {
            let compared = if made_first {
                self.compare_pair(timed, baseline, candidate)
            } else {
                self.compare_pair(timed, candidate, baseline)
            };
            let Some(compared) = compared? else {
                return self.compare_in_blocks(timed, baseline, candidate);
            };

            pairs.push(if made_first {
                compared
            } else {
                compared.inverted()
            });
        }
        Ok(no_rounds(Comparison::across(&pairs))?)
    }

    fn compare_pair(
        &mut self,
        timed: &TimedGraph,
        first: &TuningRecordSet,
        second: &TuningRecordSet,
    ) -> Attempt<Option<Comparison>, MeasureError> {
        self.free_for_program()?;
        let mut first = self.prepare(timed, first, None, Judging::Skip)?;
        let Ok(mut second) = self.prepare(timed, second, None, Judging::Skip) else {
            return Ok(None);
        };

        let started = Instant::now();
        // Even, so going first falls to each as often.
        let rounds =
            (self.options.runs.max(1) * ROUNDS_PER_RUN / BASELINE_MADE_FIRST.len()).max(2) * 2;
        let mut first_times = Vec::with_capacity(rounds);
        let mut second_times = Vec::with_capacity(rounds);
        for round in 0..rounds {
            if round % 2 == 0 {
                first_times.push(first.turn()?);
                second_times.push(second.turn()?);
            } else {
                second_times.push(second.turn()?);
                first_times.push(first.turn()?);
            }
        }

        self.spent.run_ns += nanoseconds(started.elapsed());
        Ok(Some(no_rounds(Comparison::of_alternating(
            &first_times,
            &second_times,
        ))?))
    }

    pub fn compare_in_blocks(
        &mut self,
        timed: &TimedGraph,
        baseline: &TuningRecordSet,
        candidate: &TuningRecordSet,
    ) -> Attempt<Comparison, MeasureError> {
        let runs = (self.options.runs / BLOCK_PAIRS).max(3);
        let mut baseline_times = Vec::with_capacity(BLOCK_PAIRS);
        let mut candidate_times = Vec::with_capacity(BLOCK_PAIRS);
        for pair in 0..BLOCK_PAIRS {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for is_candidate in order {
                let records = if is_candidate { candidate } else { baseline };
                self.free_for_program()?;
                let mut prepared = self.prepare(timed, records, None, Judging::Skip)?;
                let started = Instant::now();
                let time = measured_median(prepared.timed(runs)?)?;
                self.spent.run_ns += nanoseconds(started.elapsed());
                if is_candidate {
                    candidate_times.push(time);
                } else {
                    baseline_times.push(time);
                }
            }
        }

        let mut comparison = no_rounds(Comparison::of(&baseline_times, &candidate_times))?;
        comparison.together = false;
        Ok(comparison)
    }

    fn free_for_program(&self) -> Attempt<()> {
        // A program allocates from the driver, which cannot see what the process's allocator keeps cached.
        if self.is_program() {
            clear_cache(self.device)
                .map_err(|error| CandidateFailure::from_error(FailureStage::Run, &error))?;
        }
        Ok(())
    }

    pub fn self_comparison(
        &mut self,
        key: &str,
        timed: &TimedGraph,
        records: &TuningRecordSet,
    ) -> Attempt<SelfComparison, MeasureError> {
        let in_rounds = self.compare(timed, records, records)?;
        let earlier = self.measure(timed, records, None)?.median;
        let later = self.measure(timed, records, None)?.median;
        Ok(SelfComparison {
            key: key.to_owned(),
            in_rounds,
            in_turn_ppm: no_rounds(Comparison::of(&[earlier], &[later]))?.median_ppm,
        })
    }
}

fn no_rounds(comparison: Option<Comparison>) -> Attempt<Comparison> {
    comparison.ok_or_else(|| CandidateFailure::at(FailureStage::Run, "no rounds"))
}

fn source_of(files: &ProgramArtifact) -> String {
    format!("{}{}{}", files.header, files.source, files.manifest)
}

pub fn export_program(
    timed: &TimedGraph,
    records: &TuningRecordSet,
    options: &GraphTuneOptions,
    forced_from_table: bool,
) -> Attempt<CudaProgram> {
    let environment = records.environment().ok_or_else(|| {
        CandidateFailure::at(FailureStage::Export, "records state no architecture")
    })?;
    let architecture = environment
        .architecture
        .parse()
        .map_err(|error| CandidateFailure::from_error(FailureStage::Export, &error))?;
    let graph = timed
        .host_graph()
        .map_err(|error| CandidateFailure::from_error(FailureStage::Export, &error))?;
    CudaExport::new(architecture)
        .with_lowering_policy(options.policy.clone())
        .with_tuning_records(records.clone())
        .with_library_table(forced_from_table)
        .export(graph)
        .map_err(|error| CandidateFailure::from_error(FailureStage::Export, &error))
}

fn program_bytes(program: &CudaProgram) -> u64 {
    program
        .buffers
        .iter()
        .filter(|buffer| matches!(buffer.kind, BufferKind::Internal | BufferKind::Scratch))
        .map(|buffer| buffer.bytes)
        .sum()
}

pub fn remove_abandoned_candidates(build_directory: &Path) {
    // A killed tuning process cannot clean up after itself, so the next one removes what it left.
    // Without `/proc`, nothing here can tell whether a process is still running.
    if !Path::new("/proc/self").exists() {
        return;
    }

    let Ok(entries) = fs::read_dir(build_directory) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let owner = name
            .to_str()
            .and_then(|name| name.strip_prefix("candidate-"))
            .and_then(|rest| rest.split('-').next())
            .filter(|owner| owner.chars().all(|digit| digit.is_ascii_digit()));
        if owner.is_some_and(|owner| !Path::new("/proc").join(owner).exists()) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn candidate_directory(options: &GraphTuneOptions) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    options.build_directory.join(format!(
        "candidate-{}-{}",
        process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn build_program(program: &CudaProgram, options: &GraphTuneOptions) -> Attempt<CompiledProgram> {
    let directory = candidate_directory(options);
    CompiledProgram::create_in(program, directory.clone())
        .map_err(|error| failed_build(&directory, &error))
}

fn failed_build(directory: &Path, error: &(dyn StdError + 'static)) -> CandidateFailure {
    // The failure keeps the compiler's output, so nothing reads the directory again.
    let _ = fs::remove_dir_all(directory);
    CandidateFailure::from_error(FailureStage::Build, error)
}

pub struct WholeGraphRunner<'a> {
    whole: &'a TimedGraph,
    measurer: Measurer<'a>,
}

impl<'a> WholeGraphRunner<'a> {
    pub fn new(whole: &'a TimedGraph, device: Device, options: &'a GraphTuneOptions) -> Self {
        Self {
            whole,
            measurer: Measurer::new(device, options),
        }
    }

    pub const fn spent(&self) -> &TimeSpent {
        self.measurer.spent()
    }

    pub fn self_comparison(
        &mut self,
        key: &str,
        records: &TuningRecordSet,
    ) -> Attempt<SelfComparison> {
        self.measurer
            .self_comparison(key, self.whole, records)
            .map_err(CandidateFailure::from)
    }
}

impl PlanRunner for WholeGraphRunner<'_> {
    fn run(&mut self, records: &TuningRecordSet) -> Attempt<Measured> {
        self.measurer.free_for_program()?;
        self.measurer
            .measure(self.whole, records, None)
            .map_err(CandidateFailure::from)
    }

    fn compare(
        &mut self,
        baseline: &TuningRecordSet,
        candidate: &TuningRecordSet,
    ) -> Attempt<Comparison> {
        self.measurer
            .compare(self.whole, baseline, candidate)
            .map_err(CandidateFailure::from)
    }
}
