use std::{
    mem,
    sync::{Arc, Mutex},
};

use singe_codegen::{abi::Bindings, gpu::Gpu, ir::Kernel, schedule::Schedule};
use singe_cuda::architecture::{ComputeCapability, GpuArchitecture};

use crate::{
    backend::cuda::{
        codegen::{description::KernelDescription, emission::KernelLanguage},
        kernel_tuning::PlannedKernel,
        runtime::CudaRuntime,
        tuning::{ForcedLibrary, Measurement, TuningRecordSet, library_key},
    },
    error::{Error, Result},
    graph::ir::{Graph, ValueId},
    utility::Locked,
};

// Where a planned kernel goes, which decides the forms it may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KernelDestination {
    // Singe compiles and launches it, with NVRTC or `tileiras`, so any recorded or tuned schedule applies.
    #[default]
    Singe,
    // A program's source, which the user compiles with `nvcc`, so it stays CUDA C++.
    Program,
}

// Everything planning a generated kernel reads besides the kernel itself, so a plan depends on its arguments alone.
// The default emits CUDA C++, tunes nothing, and collects nothing, which is what eager calls and feasibility checks want.
#[derive(Debug, Clone, Default)]
pub struct PlanningContext {
    pub language: KernelLanguage,
    // What the tuning step chose, which planning reads and never adds to.
    pub records: Option<Arc<TuningRecordSet>>,
    pub recorder: Option<KernelRecorder>,
    // Plans a generated kernel for a convolution that is not depthwise, which a library runs otherwise.
    pub generated_convolutions: bool,
    pub destination: KernelDestination,
    // The architecture kernels are planned and compiled for, or `None` where none is named; a recorded or tuned schedule applies only to the architecture it was measured on.
    pub target: Option<GpuArchitecture>,
    pub multiprocessors: Option<u32>,
}

impl PlanningContext {
    pub(crate) fn for_runtime(runtime: &CudaRuntime) -> Self {
        Self {
            target: Some(runtime.architecture()),
            multiprocessors: Some(runtime.multiprocessors()),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn gpu(&self) -> Gpu {
        // A GPU of unknown size plans as one of a single multiprocessor.
        let multiprocessors = self.multiprocessors.unwrap_or(1).max(1);
        let Some(architecture) = self.target else {
            return Gpu {
                multiprocessors,
                ..Gpu::default()
            };
        };
        let capability = architecture.compute_capability();
        Gpu {
            tensor_cores: capability >= ComputeCapability::new(8, 0),
            multiprocessors,
            max_shared_bytes: max_shared_bytes(capability),
        }
    }

    // The records that hold for this context's target, which are none when they were measured on another architecture, which `check_records` refuses first.
    pub(crate) fn records(&self) -> Option<&TuningRecordSet> {
        self.records.as_deref().filter(|_| self.records_hold())
    }

    // What records say a library should run the node producing `id` with.
    pub fn forced_library(&self, ir: &Graph, id: ValueId) -> Result<Option<ForcedLibrary>> {
        let Some(records) = self
            .records
            .as_ref()
            .filter(|records| !records.is_empty() && self.records_hold())
        else {
            return Ok(None);
        };
        let key = library_key(ir, id)?;
        Ok(records.get(&key).map(|choice| ForcedLibrary {
            records: Arc::clone(records),
            key,
            choice,
        }))
    }

    // Fails when the records were made under another environment than this context plans for, saying what differs, since what they chose may not run here.
    //
    // # Errors
    //
    // Returns an error naming what differs.
    pub(crate) fn check_records(&self) -> Result<()> {
        self.records
            .as_deref()
            .and_then(|records| {
                records.mismatch(self.target, self.multiprocessors, self.measurement())
            })
            .map_or_else(
                || Ok(()),
                |what| {
                    Err(Error::invalid_argument(format!(
                        "tuning records were made {what}; tune again here, or plan without records"
                    )))
                },
            )
    }

    // Whether the records were measured on this context's target, the way what it plans runs.
    pub(crate) fn records_hold(&self) -> bool {
        self.records.as_deref().is_none_or(|records| {
            records.holds_for(self.target, self.multiprocessors, self.measurement())
        })
    }

    // How the code this context plans runs, which is how records for it must have been measured.
    const fn measurement(&self) -> Measurement {
        match self.destination {
            KernelDestination::Singe => Measurement::GraphReplay,
            KernelDestination::Program => Measurement::Program,
        }
    }
}

// Collects every distinct kernel planned under the contexts that hold it, with the first description each was planned with.
#[derive(Debug, Clone, Default)]
pub struct KernelRecorder {
    planned: Arc<Mutex<Vec<PlannedKernel>>>,
}

impl KernelRecorder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // The kernels collected so far, each kernel and launch once; collecting goes on.
    pub fn take(&self) -> Result<Vec<PlannedKernel>> {
        Ok(mem::take(&mut *self.planned.locked("kernel recorder")?))
    }

    pub(crate) fn note(
        &self,
        kernel: &Kernel,
        schedule: Schedule,
        bindings: &Bindings,
        description: &KernelDescription,
        target: Option<GpuArchitecture>,
    ) -> Result<()> {
        let mut planned = self.planned.locked("kernel recorder")?;
        if !planned
            .iter()
            .any(|entry| entry.kernel == *kernel && entry.bindings == *bindings)
        {
            planned.push(PlannedKernel {
                kernel: kernel.clone(),
                schedule,
                bindings: bindings.clone(),
                description: description.clone(),
                target,
            });
        }

        drop(planned);
        Ok(())
    }
}

// The CUDA programming guide's shared memory per block for each compute capability, rounded down to 16 KiB.
const fn max_shared_bytes(capability: ComputeCapability) -> u64 {
    let kib = match (capability.major, capability.minor) {
        (7, 5) => 64,
        (8, 0 | 7) => 160,
        (9, 0) | (10 | 11, _) => 224,
        (major, _) if major < 7 => 48,
        _ => 96,
    };
    kib * 1024
}
