//! Emulator for NVIDIA GPUs, the CUDA APIs, and multi-GPU clusters with NCCL.
//!
//! Programs built on `singe-cuda` and `singe-nccl` run unchanged on several GPUs that are not there.
//! Call one of the installers before the first CUDA or NCCL call:
//!
//! - [`install`] emulates GPUs that run PTX on the CPU, with no GPU, CUDA, or NCCL installed.
//! - [`install_on_gpu`] splits one real GPU's SMs into virtual GPUs, where kernels, copies, and the NVIDIA libraries run natively and only device identity and NCCL are served by this crate.
//! - [`install_from_env`] installs whichever of the two the `SINGE_EMULATOR` environment variable names.
//!
//! # Example
//!
//! ```rust,no_run
//! use singe_ptx::emulator::{EmulatorOptions, Topology};
//!
//! fn main() -> anyhow::Result<()> {
//!     singe_cuda_emulator::install(EmulatorOptions {
//!         topology: Topology::node(4),
//!         ..Default::default()
//!     })?;
//!     // singe-cuda and singe-nccl now see four devices in one node.
//!     Ok(())
//! }
//! ```

mod driver_api;
#[cfg(feature = "c-library")]
mod fatbinary;
mod gpu;
mod graph;
#[cfg(feature = "c-library")]
mod library;
mod link;
mod machine;
mod memory;
mod nccl;
#[cfg(feature = "c-library")]
mod per_thread;
mod pitched;
mod pool;
#[cfg(feature = "c-library")]
mod registration;
mod runtime_api;

use std::{
    env, io,
    sync::{Mutex, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use singe_cuda_sys::driver;
use singe_ptx::emulator::{
    Emulator, EmulatorOptions, ExecutionError, MemoryModel, Schedule, Topology,
};

use crate::machine::{Machine, State};

/// Why [`install`], [`install_on_gpu`], or [`install_from_env`] failed.
#[derive(Debug, thiserror::Error)]
pub enum InstallError {
    /// A CUDA or NCCL function ran before the emulator was installed, so the real library is already in use.
    #[error("a CUDA or NCCL library is already in use")]
    AlreadyLoaded(#[from] singe_cuda_sys::LoadError),
    /// An emulator is already installed with other options, or the other backend is.
    #[error("emulator is already installed with other options")]
    Installed,
    /// The emulator would not start.
    #[error("failed to start the emulator")]
    Start(#[from] io::Error),
    /// The real CUDA driver or runtime behind the virtual GPUs would not load.
    #[error("the real CUDA libraries are unavailable")]
    Unavailable(#[source] singe_cuda_sys::LoadError),
    /// The real CUDA driver or runtime lacks a function the virtual GPUs need.
    #[error("the real CUDA libraries have no `{0}`")]
    Missing(&'static str),
    /// A real CUDA call made while creating the virtual GPUs failed.
    #[error("`{call}` failed with {status:?} while creating the virtual GPUs")]
    Cuda {
        /// The CUDA function that failed.
        call: &'static str,
        /// The status it returned.
        status: driver::CUresult,
    },
    /// The real GPU cannot be split into as many partitions as the topology has devices.
    #[error(
        "the GPU splits into at most {available} partitions, fewer than the {requested} devices asked for"
    )]
    Partitions {
        /// The number of virtual devices asked for.
        requested: usize,
        /// The most partitions the GPU allows.
        available: usize,
    },
    /// `SINGE_EMULATOR` holds no topology, such as `4`, `2x2`, `gpu:4`, or `gpu:2x2`, or an option it does not know.
    #[error(
        "the `SINGE_EMULATOR` variable must hold a device count or nodes and devices per node, such as `4` or `2x2`, after an optional `gpu:`, then for emulated devices options such as `,seed=N`, `,memory=weak` or `,instructions=N`, not `{0}`"
    )]
    Variable(String),
}

/// How [`install_on_gpu`] carves virtual GPUs out of a real one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuOptions {
    /// The virtual devices and how they are grouped into nodes.
    pub topology: Topology,
    /// The CUDA ordinal of the real GPU that runs every virtual device.
    pub physical_device: i32,
    /// The memory each virtual device reports and may allocate through the CUDA functions.
    ///
    /// When `None`, the real GPU's free memory, less a reserve for the libraries' own allocations, is split evenly.
    pub device_bytes: Option<usize>,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            topology: Topology::node(2),
            physical_device: 0,
            device_bytes: None,
        }
    }
}

/// Serializes the installers, so two threads cannot install different machines.
static INSTALLING: Mutex<()> = Mutex::new(());

/// Starts an emulated machine with `options` and serves CUDA and NCCL from it for the rest of the process.
///
/// Installing again with the same options does nothing, so every test or example may call it.
/// Raises `options.queued_commands` to at least 4096, since CUDA programs queue work without waiting.
/// Also sets `options.zero_uninitialized_registers`, since NCCL's device code reads registers it never wrote.
///
/// # Errors
///
/// Returns an error if a CUDA or NCCL function already ran, the emulator is installed with other options, the virtual GPUs are installed, or the emulator would not start.
pub fn install(mut options: EmulatorOptions) -> Result<(), InstallError> {
    let _guard = INSTALLING.lock().unwrap_or_else(PoisonError::into_inner);
    if gpu::installed().is_some() {
        return Err(InstallError::Installed);
    }

    options.queued_commands = options.queued_commands.max(4096);
    options.zero_uninitialized_registers = true;
    if let Some(machine) = machine::installed() {
        return if machine.options == options {
            Ok(())
        } else {
            Err(InstallError::Installed)
        };
    }

    // A provider cannot be withdrawn, so none is set until every library can take one.
    let resolved = [
        ("the CUDA driver", singe_cuda_sys::is_driver_resolved()),
        ("the CUDA runtime", singe_cuda_sys::is_runtime_resolved()),
        ("NCCL", singe_nccl_sys::is_resolved()),
    ];
    if let Some((library, _)) = resolved.into_iter().find(|&(_, is_resolved)| is_resolved) {
        return Err(singe_cuda_sys::LoadError::AlreadyLoaded { library }.into());
    }

    let emulator = Emulator::create(options.clone())?;
    let devices = emulator.devices();
    let count = devices.len();
    singe_cuda_sys::provide_driver(driver_api::provide)?;
    singe_cuda_sys::provide_runtime(runtime_api::provide)?;
    singe_nccl_sys::provide(nccl::provide)?;
    machine::install(Machine {
        emulator,
        devices,
        options,
        state: Mutex::new(State::new(count)),
    })
}

/// Carves virtual GPUs out of a real one with `options` and serves CUDA and NCCL through them for the rest of the process.
///
/// Each virtual device is a green context on its own partition of the real GPU's SMs, so kernels of different virtual devices run side by side.
/// Each also has its own share of the real GPU's hardware queues, and a second share for the internal streams that run its NCCL operations, so a stream waiting at a collective, eager or captured in a graph, holds up no stream of another virtual device or the operation it waits for.
/// Every virtual device shares the real GPU's address space, so peer access within a node always succeeds.
/// Functions that name a device, a context, or a memory location are virtualized; every other function goes to the real driver or runtime unchanged.
/// Installing again with the same options does nothing.
///
/// Unless `CUDA_MODULE_LOADING` is already set, this sets it to `EAGER` before the real driver starts.
/// Under lazy loading, a kernel loads when it is first launched, and on one real GPU that load waits for running kernels of every virtual device, so device-API kernels that wait for each other would never finish.
/// Unless `CUDA_DEVICE_MAX_CONNECTIONS` is already set, this sets it to 32, the driver's limit, which is how many hardware queues the virtual devices share out.
/// Call this before the program starts other threads, since it changes the environment.
///
/// # Errors
///
/// Returns an error if a CUDA or NCCL function already ran, an emulator is installed with other options, the real CUDA libraries are unavailable, a CUDA call made while creating the virtual GPUs fails, or the GPU cannot be split into as many partitions as the topology has devices.
pub fn install_on_gpu(options: GpuOptions) -> Result<(), InstallError> {
    let _guard = INSTALLING.lock().unwrap_or_else(PoisonError::into_inner);
    if machine::installed().is_some() {
        return Err(InstallError::Installed);
    }
    gpu::install(options)
}

/// Installs what the `SINGE_EMULATOR` environment variable asks for, and returns whether it asked for anything.
///
/// The variable holds a topology: a device count, such as `4`, for one node, or nodes and devices per node, such as `2x2`.
/// A bare topology installs PTX-emulated devices; one after `gpu:`, such as `gpu:4`, installs virtual GPUs on GPU 0.
/// Emulated devices take options after the topology, separated by commas: `seed=N` or `seed=random` for a seeded schedule, whose seed is printed to stderr, and `memory=weak` for weak memory, as in `4,seed=7,memory=weak`.
/// `instructions=N` sets each launch's instruction budget, and `device_memory=SIZE` and `execution_memory=SIZE` the device and execution storage, where `SIZE` is bytes with an optional `KiB`, `MiB` or `GiB` suffix.
/// When the variable is unset, nothing is installed and CUDA calls reach the real libraries.
///
/// # Errors
///
/// Returns an error if the variable holds anything else, or if the installer fails.
pub fn install_from_env() -> Result<bool, InstallError> {
    let Ok(value) = env::var("SINGE_EMULATOR") else {
        return Ok(false);
    };
    match parse_request(&value).ok_or(InstallError::Variable(value))? {
        Request::Emulated(options) => {
            announce_seed(&options);
            install(options)?;
        }
        Request::Gpu(options) => install_on_gpu(options)?,
    }
    Ok(true)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Emulated(EmulatorOptions),
    Gpu(GpuOptions),
}

#[must_use]
pub fn parse_request(text: &str) -> Option<Request> {
    if let Some(topology) = text.strip_prefix("gpu:") {
        return Some(Request::Gpu(GpuOptions {
            topology: parse_topology(topology)?,
            ..GpuOptions::default()
        }));
    }

    let mut parts = text.split(',');
    let mut options = EmulatorOptions {
        topology: parse_topology(parts.next()?)?,
        ..EmulatorOptions::default()
    };
    for part in parts {
        match part.split_once('=')? {
            ("seed", "random") => options.schedule = Schedule::Seeded(clock_seed()),
            ("seed", seed) => options.schedule = Schedule::Seeded(seed.parse().ok()?),
            ("memory", "weak") => options.memory = MemoryModel::Weak,
            ("memory", "sequential") => options.memory = MemoryModel::Sequential,
            ("instructions", count) => options.launch_instructions = count.parse().ok()?,
            ("device_memory", size) => options.device_storage_bytes = parse_size(size)?,
            ("execution_memory", size) => options.execution_storage_bytes = parse_size(size)?,
            _ => return None,
        }
    }
    Some(Request::Emulated(options))
}

fn parse_size(text: &str) -> Option<usize> {
    let (count, shift) = [("KiB", 10), ("MiB", 20), ("GiB", 30)]
        .into_iter()
        .find_map(|(suffix, shift)| text.strip_suffix(suffix).map(|count| (count, shift)))
        .unwrap_or((text, 0));
    count.parse::<usize>().ok()?.checked_mul(1 << shift)
}

pub fn announce_seed(options: &EmulatorOptions) {
    if let Some(seed) = options.schedule.seed() {
        eprintln!("singe-cuda-emulator: scheduling with seed {seed}");
    }
}

fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64)
}

fn parse_topology(text: &str) -> Option<Topology> {
    let topology = match text.split_once('x') {
        Some((nodes, devices_per_node)) => Topology {
            nodes: nodes.parse().ok()?,
            devices_per_node: devices_per_node.parse().ok()?,
        },
        None => Topology::node(text.parse().ok()?),
    };
    (topology.device_count() > 0).then_some(topology)
}

/// Returns the installed emulator, for host work such as reading device memory in a check.
#[must_use]
pub fn emulator() -> Option<Emulator> {
    machine::installed().map(|machine| machine.emulator.clone())
}

/// Returns the first execution failure the emulated CUDA calls reported, which CUDA's status codes only summarize.
///
/// A fault stops only the device it happened on, as a sticky error poisons only its CUDA context.
#[must_use]
pub fn last_fault() -> Option<ExecutionError> {
    let machine = machine::installed()?;
    machine
        .emulator
        .fault()
        .or_else(|| machine.state().fault.clone())
}
