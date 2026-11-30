use std::{
    collections::BTreeMap,
    fmt::Debug,
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use singe_codegen::{emit::EMITTER_VERSION, schedule::Schedule};
use singe_cuda::{
    architecture::GpuArchitecture, device::Device as NativeCudaDevice, driver, nvrtc,
};
use singe_cudnn::backend::execution::EngineChoice;

use crate::{
    backend::{
        cuda::{
            codegen::tile_compiler_version,
            kernel_plan::KernelParameters,
            runtime::{CublasLtMatmulAlgorithmFingerprint, runtime_for_device},
            tuning::report::TuningReport,
        },
        registry::CudaGraphProvider,
    },
    device::Device,
    error::{CompileError, Error, Result},
    utility::Locked,
};

// How a record's time was taken, which is part of what it means: a stream launch pays host costs a graph replay pays once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Measurement {
    // Replayed in a CUDA graph, which graphs read.
    #[default]
    GraphReplay,
    // Built as the program it is and run through `model_run` and `model_finish`, which programs read.
    Program,
}

// What records were measured under, which they hold for and no other.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningEnvironment {
    pub device: String,
    pub architecture: String,
    pub multiprocessors: u32,
    pub driver: String,
    pub nvrtc: String,
    pub tileiras: String,
    pub emitter: u32,
    pub measurement: Measurement,
    // An algorithm or engine a record names means something only to these versions.
    pub cublas: String,
    pub cudnn: String,
}

impl TuningEnvironment {
    pub(crate) fn current(device: Device, measurement: Measurement) -> Result<Self> {
        let ordinal = device
            .cuda_id()
            .ok_or_else(|| Error::invalid_argument("tuning device"))?;
        let properties = NativeCudaDevice::new(ordinal).properties()?;
        let runtime = runtime_for_device(device)?;
        Ok(Self {
            device: properties.name,
            architecture: runtime.architecture().to_string(),
            multiprocessors: runtime.multiprocessors(),
            driver: driver::version()?.to_string(),
            nvrtc: nvrtc::version()?.to_string(),
            // A toolkit without `tileiras` still tunes CUDA C++ schedules.
            tileiras: tile_compiler_version().unwrap_or_default(),
            emitter: EMITTER_VERSION,
            measurement,
            cublas: cublas_version(),
            cudnn: cudnn_version(),
        })
    }
}

fn cublas_version() -> String {
    singe_cublas::version().map_or_else(|_| String::new(), |version| version.to_string())
}

fn cudnn_version() -> String {
    singe_cudnn::version().map_or_else(|_| String::new(), |version| version.to_string())
}

// One way to run a choice point's nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TunedWay {
    Library(CudaGraphProvider),
    Generated,
    // Members of a fusion group each run on their own.
    Separate,
}

// What a record chose, stated outright so it never depends on a list that can change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TunedChoice {
    Way(TunedWay),
    Parameters(KernelParameters),
    Schedule(Schedule),
    // How cuBLASLt runs a matmul that a way record sends to it.
    CublasLt(CublasLtMatmulAlgorithmFingerprint),
    // Which engine and knobs cuDNN runs a node with that a way record sends to it.
    Cudnn(EngineChoice),
    // A program's kernels overlap those they follow, which is one choice for a whole program, since timing one kernel cannot show a dependency.
    DependentLaunch,
    // A query's norm and rotation run in its attention's kernel, which takes them from the module that writes the cache.
    FusedAttention,
}

impl TunedChoice {
    // What kind of choice this is, as a reader of a records file counts them.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Way(_) => "way",
            Self::Parameters(_) => "kernel parameters",
            Self::Schedule(_) => "schedule",
            Self::CublasLt(_) => "cuBLASLt algorithm",
            Self::Cudnn(_) => "cuDNN engine",
            Self::DependentLaunch => "dependent launch",
            Self::FusedAttention => "fused attention",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TunedRecord {
    pub choice: TunedChoice,
    // The times of the first candidate, which has none when it failed, and of the winner, in nanoseconds, and what the winner allocates, which only a reader of the file uses.
    pub default_ns: Option<u64>,
    pub best_ns: u64,
    pub bytes: u64,
}

// How many reads of these records found a usable entry; one that no longer fits is an error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordCoverage {
    pub used: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct RecordsFile {
    environment: Option<TuningEnvironment>,
    entries: BTreeMap<String, TunedRecord>,
    report: Option<TuningReport>,
}

// What the tuning step measured, which compiling and exporting read and never add to.
#[derive(Debug, Default)]
pub struct TuningRecordSet {
    environment: Option<TuningEnvironment>,
    entries: BTreeMap<String, TunedRecord>,
    report: Option<TuningReport>,
    reads: Arc<Mutex<RecordCoverage>>,
}

// A clone counts its own reads, since each compile or export reports what it read.
impl Clone for TuningRecordSet {
    fn clone(&self) -> Self {
        Self {
            environment: self.environment.clone(),
            entries: self.entries.clone(),
            report: self.report.clone(),
            reads: Arc::default(),
        }
    }
}

impl PartialEq for TuningRecordSet {
    fn eq(&self, other: &Self) -> bool {
        self.environment == other.environment && self.entries == other.entries
    }
}

impl Eq for TuningRecordSet {}

impl TuningRecordSet {
    #[must_use]
    pub fn new(environment: Option<TuningEnvironment>) -> Self {
        Self {
            environment,
            ..Self::default()
        }
    }

    // Reads records from `path`; a record that no longer fits is found when it is read, and is work to redo.
    //
    // # Errors
    //
    // Returns an error if the file cannot be read or parsed.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|source| CompileError::TuningIo {
            path: path.to_owned(),
            source,
        })?;
        let file: RecordsFile =
            serde_json::from_slice(&bytes).map_err(CompileError::TuningFormat)?;
        Ok(Self {
            environment: file.environment,
            entries: file.entries,
            report: file.report,
            reads: Arc::default(),
        })
    }

    // Writes records to `path` atomically, so a reader never sees half a file.
    //
    // # Errors
    //
    // Returns an error if the file cannot be written.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = RecordsFile {
            environment: self.environment.clone(),
            entries: self.entries.clone(),
            report: self.report.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&file).map_err(CompileError::TuningFormat)?;
        let temporary = path.with_extension("tmp");
        fs::write(&temporary, bytes)
            .and_then(|()| fs::rename(&temporary, path))
            .map_err(|source| {
                CompileError::TuningIo {
                    path: path.to_owned(),
                    source,
                }
                .into()
            })
    }

    #[must_use]
    pub const fn environment(&self) -> Option<&TuningEnvironment> {
        self.environment.as_ref()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> impl Iterator<Item = (&str, &TunedRecord)> {
        self.entries
            .iter()
            .map(|(key, record)| (key.as_str(), record))
    }

    pub fn insert(&mut self, key: String, record: TunedRecord) {
        self.entries.insert(key, record);
    }

    // Adds what `other` found, as for another size of the same step, whose keys differ.
    //
    // # Errors
    //
    // Returns an error if `other` was measured under another environment, for which these records do not hold.
    pub fn merge(&mut self, other: Self) -> Result<()> {
        if self.environment != other.environment {
            return Err(Error::invalid_argument(
                "tuning records of different environments do not merge",
            ));
        }

        self.entries.extend(other.entries);
        match (&mut self.report, other.report) {
            (Some(report), Some(other)) => {
                report.choices.extend(other.choices);
                report.checks.extend(other.checks);
                report.self_comparisons.extend(other.self_comparisons);
                report.spent.add(&other.spent);
            }
            (report, other) => {
                if report.is_none() {
                    *report = other;
                }
            }
        }
        Ok(())
    }

    // Whether these records hold where `measurement` is how work runs, on `architecture` and a GPU of `multiprocessors` where those are known, as records with no environment always do.
    #[must_use]
    pub fn holds_for(
        &self,
        architecture: Option<GpuArchitecture>,
        multiprocessors: Option<u32>,
        measurement: Measurement,
    ) -> bool {
        self.mismatch(architecture, multiprocessors, measurement)
            .is_none()
    }

    // What differs between where these records were made and where they are read, if anything does.
    #[must_use]
    pub fn mismatch(
        &self,
        architecture: Option<GpuArchitecture>,
        multiprocessors: Option<u32>,
        measurement: Measurement,
    ) -> Option<String> {
        let environment = self.environment.as_ref()?;
        let differs = |what: &str, made: &dyn Debug, here: &dyn Debug| {
            Some(format!("{what} {made:?}, where this has {here:?}"))
        };
        if environment.emitter != EMITTER_VERSION {
            return differs(
                "with kernel emitter",
                &environment.emitter,
                &EMITTER_VERSION,
            );
        }

        if environment.measurement != measurement {
            return differs("measured as", &environment.measurement, &measurement);
        }

        if environment.cublas != cublas_version() {
            return differs("with cuBLAS", &environment.cublas, &cublas_version());
        }

        if environment.cudnn != cudnn_version() {
            return differs("with cuDNN", &environment.cudnn, &cudnn_version());
        }

        if let Some(architecture) = architecture.map(|architecture| architecture.to_string())
            && environment.architecture != architecture
        {
            return differs("for", &environment.architecture, &architecture);
        }

        match multiprocessors {
            Some(multiprocessors) if environment.multiprocessors != multiprocessors => differs(
                "for multiprocessors",
                &environment.multiprocessors,
                &multiprocessors,
            ),
            _ => None,
        }
    }

    // These records as read where `measurement` is how work runs, which lets the tuner plan what a program's records leave.
    pub(crate) fn measured_as(mut self, measurement: Measurement) -> Self {
        if let Some(environment) = &mut self.environment {
            environment.measurement = measurement;
        }
        self
    }

    pub(crate) fn get(&self, key: &str) -> Option<TunedChoice> {
        self.entries.get(key).map(|record| record.choice.clone())
    }

    // Whether a record chooses `way`, which lets planning make that way possible.
    pub(crate) fn chooses(&self, way: TunedWay) -> bool {
        self.entries
            .values()
            .any(|record| record.choice == TunedChoice::Way(way))
    }

    pub(crate) fn note_used(&self) {
        if let Ok(mut coverage) = self.reads.locked("tuning records") {
            coverage.used += 1;
        }
    }

    // What the tuning step tried, when these records came from one.
    #[must_use]
    pub const fn report(&self) -> Option<&TuningReport> {
        self.report.as_ref()
    }

    pub(crate) fn set_report(&mut self, report: TuningReport) {
        self.report = Some(report);
    }

    // How reads of these records have gone so far.
    #[must_use]
    pub fn coverage(&self) -> RecordCoverage {
        self.reads
            .locked("tuning records")
            .map_or_else(|_| RecordCoverage::default(), |coverage| *coverage)
    }
}
