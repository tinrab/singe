use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ffi::{c_int, c_uint},
    io::{self, Write},
    ptr,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
    task::Poll,
    thread::{self, ThreadId},
    time::Instant,
};

use singe_cuda_sys::driver;
use singe_ptx::emulator::{
    Device, Emulator, EmulatorOptions, Event, ExecutionError, HostMemory, Kernel, Module, Stream,
    Submission, SubmitError,
};

#[cfg(feature = "c-library")]
use crate::library;

use crate::{
    InstallError,
    graph::{Captured, Executable, Graph, GraphMemory},
    link::Link,
    memory::HostKind,
    pool::Pool,
};

pub(crate) type Status = Result<(), driver::CUresult>;

/// Primary context handles sit below every handle [`State::handle`] returns.
const PRIMARY_BASE: usize = 0x100;

const PER_THREAD_STREAM: usize = 2;

pub(crate) type Node = Arc<dyn Fn(&Stream) -> Status + Send + Sync>;

macro_rules! provide_symbols {
    ($name:expr, $($symbol:ident => $function:path),* $(,)?) => {{
        let name = $name.to_bytes();
        $(if name == stringify!($symbol).as_bytes() {
            Some($function as *const ())
        } else)* {
            None
        }
    }};
}

pub(crate) use provide_symbols;

/// The emulated machine behind the CUDA and NCCL functions, created once by [`install`](crate::install).
pub(crate) struct Machine {
    pub(crate) emulator: Emulator,
    pub(crate) devices: Vec<Device>,
    pub(crate) options: EmulatorOptions,
    pub(crate) state: Mutex<State>,
}

#[derive(Clone)]
pub(crate) struct Recorded {
    pub(crate) event: Event,
    pub(crate) time: Instant,
}

/// Physical memory from `cuMemCreate`, freed once it is released and no longer mapped.
pub(crate) struct Physical {
    pub(crate) released: bool,
    pub(crate) mappings: usize,
    pub(crate) handle_types: driver::CUmemAllocationHandleType,
    pub(crate) location: driver::CUmemLocation,
    pub(crate) flags: driver::CUmemAllocationProp_st__bindgen_ty_1,
}

#[derive(Default)]
pub(crate) struct State {
    next_handle: usize,
    /// Contexts from `cuCtxCreate`, by handle, with their device.
    pub(crate) contexts: HashMap<usize, usize>,
    pub(crate) primary_references: Vec<usize>,
    pub(crate) streams: HashMap<usize, Stream>,
    /// Ids of streams created with `cudaStreamNonBlocking`, which the legacy default stream does not wait for.
    pub(crate) non_blocking: HashSet<u64>,
    pub(crate) queries: HashMap<u64, Event>,
    pub(crate) events: HashMap<usize, Option<Recorded>>,
    pub(crate) modules: HashMap<usize, Module>,
    pub(crate) functions: HashMap<usize, (usize, Kernel)>,
    /// Device allocations from `cudaMalloc` and `cuMemAlloc`, by address, with their device and size.
    pub(crate) allocations: BTreeMap<u64, (usize, u64)>,
    pub(crate) physical: HashMap<u64, Physical>,
    /// Reserved address ranges, by first address, with their size.
    pub(crate) reservations: BTreeMap<u64, u64>,
    /// Mappings in reserved ranges, by address, with their size and physical handle.
    pub(crate) mappings: BTreeMap<u64, (u64, u64)>,
    /// Pairs of accessing and owning devices with peer access enabled.
    pub(crate) peers: BTreeSet<(usize, usize)>,
    pub(crate) globals: BTreeMap<u64, u64>,
    pub(crate) host: BTreeMap<u64, (u64, HostKind)>,
    pub(crate) links: HashMap<usize, Link>,
    pub(crate) pools: HashMap<usize, Pool>,
    pub(crate) default_pools: HashMap<usize, usize>,
    pub(crate) current_pools: HashMap<usize, usize>,
    pub(crate) pooled: HashMap<u64, (usize, u64)>,
    pub(crate) fault: Option<ExecutionError>,
    pub(crate) per_thread: HashMap<(ThreadId, usize), usize>,
    pub(crate) function_attributes: HashMap<(usize, driver::CUfunction_attribute), c_int>,
    pub(crate) captures: HashMap<u64, Vec<Captured>>,
    pub(crate) capture_streams: HashMap<u64, u64>,
    pub(crate) captured_events: HashMap<usize, u64>,
    pub(crate) graphs: HashMap<usize, Graph>,
    pub(crate) executables: HashMap<usize, Executable>,
    pub(crate) graph_memory: BTreeMap<u64, GraphMemory>,
    pub(crate) graph_memory_high: HashMap<usize, (u64, u64)>,
    pub(crate) limits: HashMap<(usize, c_uint), u64>,
    pub(crate) device_flags: HashMap<usize, c_uint>,
}

impl State {
    pub(crate) fn new(devices: usize) -> Self {
        Self {
            primary_references: vec![0; devices],
            ..Self::default()
        }
    }

    /// Returns a new handle value, never zero and never one of the special stream handles.
    pub(crate) fn handle(&mut self) -> usize {
        self.next_handle = self.next_handle.max(0x1000) + 0x10;
        self.next_handle
    }

    /// Returns whether `address` lies in device memory: an allocation or a reserved range.
    pub(crate) fn is_device_address(&self, address: u64) -> bool {
        let is_allocated = self
            .allocations
            .range(..=address)
            .next_back()
            .is_some_and(|(start, (_, size))| address - start < *size);
        let is_in = |ranges: &BTreeMap<u64, u64>| {
            ranges
                .range(..=address)
                .next_back()
                .is_some_and(|(start, size)| address - start < *size)
        };
        is_allocated || is_in(&self.reservations) || is_in(&self.globals)
    }

    pub(crate) fn host_kind(&self, address: u64) -> Option<HostKind> {
        self.host.get(&address).map(|(_, kind)| *kind)
    }

    pub(crate) fn host_allocation(&self, address: u64) -> Option<(u64, u64, HostKind)> {
        self.host
            .range(..=address)
            .next_back()
            .filter(|(start, (bytes, _))| address - **start < *bytes)
            .map(|(&start, &(bytes, kind))| (start, bytes, kind))
    }

    fn is_blocking(&self, stream: &Stream) -> bool {
        !self.non_blocking.contains(&stream.id())
    }
}

static MACHINE: OnceLock<Machine> = OnceLock::new();

thread_local! {
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PUSHED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Installs `machine` for the process, or fails if another machine is already installed.
pub(crate) fn install(machine: Machine) -> Result<(), InstallError> {
    MACHINE.set(machine).map_err(|_| InstallError::Installed)
}

pub(crate) fn installed() -> Option<&'static Machine> {
    MACHINE.get()
}

#[cfg(not(feature = "c-library"))]
pub(crate) fn machine() -> Result<&'static Machine, driver::CUresult> {
    installed().ok_or(driver::CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

#[cfg(feature = "c-library")]
pub(crate) fn machine() -> Result<&'static Machine, driver::CUresult> {
    installed().map_or_else(library::install_on_first_use, Ok)
}

impl Machine {
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn device(&self, index: usize) -> Result<&Device, driver::CUresult> {
        self.devices
            .get(index)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_DEVICE)
    }

    /// Returns the handle of `device`'s primary context, which the machine creates up front.
    pub(crate) fn primary_context(&self, device: usize) -> Result<usize, driver::CUresult> {
        self.device(device)?;
        Ok(PRIMARY_BASE + device * 0x10)
    }

    /// Returns the device of the context current on this thread.
    pub(crate) fn current_device(&self) -> Result<usize, driver::CUresult> {
        let current = CURRENT.get();
        if current == 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        self.context_device(current)
    }

    /// Returns the current device as the runtime sees it, making device 0's primary context current if none is.
    pub(crate) fn runtime_device(&self) -> Result<usize, driver::CUresult> {
        if CURRENT.get() == 0 {
            CURRENT.set(self.primary_context(0)?);
        }
        self.current_device()
    }

    pub(crate) fn context_device(&self, context: usize) -> Result<usize, driver::CUresult> {
        if let Some(device) = context
            .checked_sub(PRIMARY_BASE)
            .map(|offset| offset / 0x10)
            .filter(|device| *device < self.devices.len() && context.is_multiple_of(0x10))
        {
            return Ok(device);
        }
        self.state()
            .contexts
            .get(&context)
            .copied()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)
    }

    /// Returns the stream `handle` names; null and the legacy handle name `device`'s default stream, and the per-thread handle this thread's stream on `device`.
    pub(crate) fn named_stream(
        &self,
        handle: driver::CUstream,
        device: usize,
    ) -> Result<Stream, driver::CUresult> {
        if is_default_stream(handle) {
            return Ok(self.device(device)?.default_stream());
        }

        let mut state = self.state();
        let key = if handle.addr() == PER_THREAD_STREAM {
            let thread = (thread::current().id(), device);
            if let Some(&key) = state.per_thread.get(&thread) {
                key
            } else {
                // A per-thread stream blocks like a created stream: it waits for the legacy default stream, which waits for it.
                let stream = self
                    .device(device)?
                    .create_stream()
                    .map_err(|error| submit_status(&error))?;
                let key = state.handle();
                state.streams.insert(key, stream);
                state.per_thread.insert(thread, key);
                key
            }
        } else {
            handle.addr()
        };
        state
            .streams
            .get(&key)
            .cloned()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)
    }

    pub(crate) fn enqueue(
        &self,
        handle: driver::CUstream,
        device: usize,
        work: impl Fn(&Stream) -> Status + Send + Sync + 'static,
    ) -> Status {
        if let Some(origin) = self.capture_origin(handle, device)? {
            self.state().capture(
                origin,
                Captured {
                    work: Arc::new(work),
                    allocation: None,
                },
            );
            return Ok(());
        }

        work(&self.stream(handle, device)?)
    }

    pub(crate) fn refuse_capture(&self, handle: driver::CUstream, device: usize) -> Status {
        if self.is_capturing(handle, device)? {
            return Err(driver::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
        }
        Ok(())
    }

    pub(crate) fn is_capturing(
        &self,
        handle: driver::CUstream,
        device: usize,
    ) -> Result<bool, driver::CUresult> {
        Ok(self.capture_origin(handle, device)?.is_some())
    }

    pub(crate) fn capture_origin(
        &self,
        handle: driver::CUstream,
        device: usize,
    ) -> Result<Option<u64>, driver::CUresult> {
        if is_default_stream(handle) {
            return Ok(None);
        }

        let id = self.named_stream(handle, device)?.id();
        Ok(self.state().capture_streams.get(&id).copied())
    }

    /// Resolves a stream handle for new work, as [`named_stream`](Self::named_stream) does, and drops the stream's pending `cudaStreamQuery` event, which no longer covers all of its work.
    ///
    /// As with CUDA's legacy default stream, work on the default stream waits for the work already on the device's blocking streams, and work on a blocking stream waits for the work already on the default stream.
    pub(crate) fn stream(
        &self,
        handle: driver::CUstream,
        device: usize,
    ) -> Result<Stream, driver::CUresult> {
        let stream = self.named_stream(handle, device)?;
        let waited = if is_default_stream(handle) {
            self.blocking_streams(device)
        } else if self.state().is_blocking(&stream) {
            vec![self.device(stream.device())?.default_stream()]
        } else {
            Vec::new()
        };
        self.state().queries.remove(&stream.id());
        for other in waited {
            let (event, submission) = other
                .record_event()
                .map_err(|error| submit_status(&error))?;
            drop(submission);
            drop(
                stream
                    .wait_event(&event)
                    .map_err(|error| submit_status(&error))?,
            );
        }
        Ok(stream)
    }

    /// Returns `device`'s streams other than its default stream that were not created with `cudaStreamNonBlocking`.
    fn blocking_streams(&self, device: usize) -> Vec<Stream> {
        let state = self.state();
        let streams = state
            .streams
            .values()
            .filter(|stream| stream.device() == device && state.is_blocking(stream))
            .cloned()
            .collect();
        drop(state);
        streams
    }

    /// Waits for every command on `device`'s streams, as `cudaDeviceSynchronize` does.
    pub(crate) fn synchronize_device(&self, device: usize) -> Status {
        let mut streams = vec![self.device(device)?.default_stream()];
        streams.extend(
            self.state()
                .streams
                .values()
                .filter(|stream| stream.device() == device)
                .cloned(),
        );
        let synchronized = streams
            .into_iter()
            .try_for_each(|stream| self.wait(stream.synchronize()));
        self.flush_printed();
        synchronized
    }

    /// Waits for `device`'s default stream and its blocking streams, as synchronous copies and the legacy default stream do.
    pub(crate) fn synchronize_legacy(&self, device: usize) -> Status {
        let synchronized = self.wait(self.stream(ptr::null_mut(), device)?.synchronize());
        self.flush_printed();
        synchronized
    }

    pub(crate) fn flush_printed(&self) {
        let Ok(text) = self.host(|memory| Ok(memory.take_printed())) else {
            return;
        };
        if text.is_empty() {
            return;
        }

        #[cfg(feature = "c-library")]
        library::flush_c_streams();
        let mut stdout = io::stdout().lock();
        // Device output that stdout refuses has nowhere else to go, as with CUDA's.
        stdout.write_all(&text).and_then(|()| stdout.flush()).ok();
    }

    pub(crate) fn module_global(
        &self,
        module: &Module,
        name: &str,
    ) -> Result<(u64, u64), driver::CUresult> {
        let view = module
            .global(name)
            .map_err(|_| driver::CUresult::CUDA_ERROR_NOT_FOUND)?;
        let (address, len) = (view.device_address(), view.len() as u64);
        self.state().globals.insert(address, len);
        Ok((address, len))
    }

    /// Runs `task` on the worker outside every stream and waits for its result.
    pub(crate) fn host<T: Send + 'static>(
        &self,
        task: impl FnOnce(&mut HostMemory<'_>) -> Result<T, ExecutionError> + Send + 'static,
    ) -> Result<T, driver::CUresult> {
        let mut task = Some(task);
        self.wait(self.emulator.host_task(move |memory| {
            Poll::Ready(task.take().expect("host tasks are polled until ready")(
                memory,
            ))
        }))
    }

    /// Waits for a submission, keeping any execution failure as the machine's fault.
    pub(crate) fn wait<T>(
        &self,
        submission: Result<Submission<T>, SubmitError>,
    ) -> Result<T, driver::CUresult> {
        submission
            .map_err(|error| submit_status(&error))?
            .wait()
            .map_err(|error| self.keep_fault(error))
    }

    /// Returns the CUDA status of `error`, keeping it as the machine's fault if it is the first.
    pub(crate) fn keep_fault(&self, error: ExecutionError) -> driver::CUresult {
        let error = match error {
            ExecutionError::Faulted { device } => self
                .devices
                .get(device)
                .and_then(Device::fault)
                .unwrap_or(error),
            error => error,
        };
        let status = execution_status(&error);
        let mut state = self.state();
        if state.fault.is_none() && !matches!(error, ExecutionError::Faulted { .. }) {
            #[cfg(feature = "c-library")]
            library::report_fault(&error, self.options.schedule.seed());
            state.fault = Some(error);
        }
        status
    }
}

pub(crate) fn current_context() -> usize {
    CURRENT.get()
}

pub(crate) fn set_current_context(context: usize) {
    CURRENT.set(context);
}

pub(crate) fn push_context(context: usize) {
    PUSHED.with_borrow_mut(|pushed| pushed.push(CURRENT.replace(context)));
}

pub(crate) fn pop_context() -> usize {
    let previous = PUSHED.with_borrow_mut(Vec::pop).unwrap_or(0);
    CURRENT.replace(previous)
}

pub(crate) fn is_default_stream(handle: driver::CUstream) -> bool {
    handle.addr() <= 1
}

#[cfg(feature = "c-library")]
pub(crate) fn per_thread(handle: driver::CUstream) -> driver::CUstream {
    if handle.is_null() {
        ptr::without_provenance_mut(PER_THREAD_STREAM)
    } else {
        handle
    }
}

pub(crate) fn submit_status(error: &SubmitError) -> driver::CUresult {
    match error {
        SubmitError::Closed | SubmitError::Faulted => driver::CUresult::CUDA_ERROR_LAUNCH_FAILED,
        SubmitError::ForeignResource => driver::CUresult::CUDA_ERROR_INVALID_HANDLE,
        SubmitError::UnknownDevice(_) => driver::CUresult::CUDA_ERROR_INVALID_DEVICE,
        SubmitError::QueueFull | SubmitError::StagingLimit | SubmitError::ExecutionStateLimit => {
            driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY
        }
        _ => driver::CUresult::CUDA_ERROR_INVALID_VALUE,
    }
}

fn execution_status(error: &ExecutionError) -> driver::CUresult {
    match error {
        ExecutionError::Launch { cause, .. } | ExecutionError::Lane { cause, .. } => {
            execution_status(cause)
        }
        ExecutionError::Memory(_) => driver::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
        ExecutionError::MemoryLimit | ExecutionError::AddressSpaceExhausted(_) => {
            driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY
        }
        ExecutionError::Trap | ExecutionError::Assertion(_) => driver::CUresult::CUDA_ERROR_ASSERT,
        ExecutionError::ExecutionStateLimit | ExecutionError::CallDepth => {
            driver::CUresult::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        }
        _ => driver::CUresult::CUDA_ERROR_LAUNCH_FAILED,
    }
}

/// Runs `body` and turns its result into a CUDA status.
pub(crate) fn status(body: impl FnOnce() -> Status) -> driver::CUresult {
    match body() {
        Ok(()) => driver::CUresult::CUDA_SUCCESS,
        Err(status) => status,
    }
}

/// Writes `value` to the caller's output slot.
///
/// # Safety
///
/// `slot` must be null or valid for a write of `T`.
pub(crate) unsafe fn store<T>(slot: *mut T, value: T) -> Status {
    if slot.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    // SAFETY: the caller guarantees a non-null `slot` is valid for a write of `T`.
    unsafe { slot.write(value) };
    Ok(())
}

pub(crate) fn index(value: i32) -> Result<usize, driver::CUresult> {
    usize::try_from(value).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_DEVICE)
}

pub(crate) fn size(value: u64) -> Result<usize, driver::CUresult> {
    usize::try_from(value).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)
}
