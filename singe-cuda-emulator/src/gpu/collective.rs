use std::{
    collections::{HashMap, hash_map::Entry},
    ffi::{CStr, c_uint, c_void},
    mem, ptr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use singe_cuda_sys::{driver, runtime};
use singe_nccl_sys as sys;
use singe_ptx::emulator::Topology;

use crate::{
    InstallError, driver_api,
    gpu::{Gpu, check, handle, installed},
    machine::{Status, is_default_stream},
    nccl::{
        Outcome,
        backend::{Backend, Multicast, Put, SignalKey},
        clique_key,
        collective::{
            Arrival, Clique, Key, Part, Plan, RENDEZVOUS_TIMEOUT, Slot, lock, missing_signals,
        },
        cuda,
        gin::{self, Layout, Placement},
        reduce::{DataType, Reduction, Scalar},
    },
};

/// The reduction kernels, compiled from `kernels/fold.cu` by the crate's `kernels` recipe.
const FOLD_PTX: &str = concat!(include_str!("../../kernels/fold.ptx"), "\0");

/// Words per page of rank flags.
const PAGE_WORDS: usize = 1024;

/// Alignment of each staged input in an operation's scratch memory.
const STAGING_ALIGNMENT: usize = 256;

/// Bytes per rank in the staged scalars of a scaled sum, enough for the widest element.
const SCALAR_BYTES: usize = 8;

/// How often the watchdog looks for operations that waited too long.
const WATCH_INTERVAL: Duration = Duration::from_millis(100);

const REPLAY_POLL_INTERVAL: Duration = Duration::from_micros(50);

const LANES_PER_DEVICE: usize = 4;

/// A word of mapped pinned host memory that a rank's stream waits on until it reaches `target`.
#[derive(Debug, Clone, Copy)]
struct Flag {
    host: usize,
    device: u64,
    target: u32,
}

impl Flag {
    fn word(self) -> &'static AtomicU32 {
        // SAFETY: the word lies in a page of pinned host memory that is never freed, aligned for a `u32`.
        unsafe { &*ptr::with_exposed_provenance::<AtomicU32>(self.host) }
    }

    /// Releases the waiting stream from the host, for an operation that will not run.
    fn release(self) {
        self.word().fetch_max(self.target, Ordering::Release);
    }

    fn is_released(self) -> bool {
        self.word().load(Ordering::Acquire) >= self.target
    }
}

/// An event recorded on a rank's stream when its parts arrived, destroyed once every operation waiting on it has queued.
struct Event(usize);

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(gpu) = installed() {
            // SAFETY: the event was created by the providers, and every wait on it is already queued.
            unsafe { (gpu.driver.event_destroy)(handle(self.0)) };
        }
    }
}

/// How the GPU backend releases one party's stream once its operation ran, and the event its inputs are ready at, which a replayed operation does not need.
pub(crate) struct Ticket {
    event: Option<Arc<Event>>,
    flag: Flag,
}

struct Captured {
    device: usize,
    parts: Vec<CapturedPart>,
    arrival: Flag,
    replays: AtomicU64,
    is_dropped: AtomicBool,
}

struct CapturedPart {
    part: Part,
    flag: Flag,
}

impl Captured {
    fn flags(&self) -> impl Iterator<Item = Flag> {
        self.parts
            .iter()
            .map(|part| part.flag)
            .chain([self.arrival])
    }
}

unsafe extern "C" fn drop_captured(data: *mut c_void) {
    // The driver calls this on a thread of its own, which may call no CUDA function, so the replay worker returns the flags.
    // SAFETY: `Gpu::capture` passed a pointer from `Arc::into_raw`, and the driver calls this once.
    let captured = unsafe { Arc::from_raw(data.cast::<Captured>().cast_const()) };
    captured.is_dropped.store(true, Ordering::Release);
}

fn serve_replays() {
    loop {
        let Some(gpu) = installed() else {
            thread::sleep(WATCH_INTERVAL);
            continue;
        };
        let mut captured = lock(&gpu.collectives.captured);
        let dropped: Vec<Arc<Captured>> = captured
            .extract_if(.., |captured| captured.is_dropped.load(Ordering::Acquire))
            .collect();
        // A program that captures no operation never needs the short interval, and a graph launches long after its capture.
        let interval = if captured.is_empty() {
            WATCH_INTERVAL
        } else {
            REPLAY_POLL_INTERVAL
        };
        let arrived: Vec<Arc<Captured>> = captured
            .iter()
            .filter(|captured| captured.arrival.word().swap(0, Ordering::AcqRel) != 0)
            .cloned()
            .collect();
        drop(captured);
        if !dropped.is_empty() {
            let mut flags = lock(&gpu.collectives.flags);
            for flag in dropped.iter().flat_map(|captured| captured.flags()) {
                flags.reclaim(flag);
            }
        }

        if arrived.is_empty() {
            thread::sleep(interval);
            continue;
        }

        for captured in arrived {
            let replay = captured.replays.fetch_add(1, Ordering::Relaxed) + 1;
            for captured_part in &captured.parts {
                let ticket = Ticket {
                    event: None,
                    flag: captured_part.flag,
                };
                gpu.arrive(captured_part.part.replayed(replay), ticket, captured.device);
            }
        }
    }
}

struct Page {
    host: usize,
    device: u64,
    targets: Vec<u32>,
}

/// The rank flags and signal words, in pages of mapped pinned host memory that stay allocated for the process.
#[derive(Default)]
struct Flags {
    pages: Vec<Page>,
    cursor: usize,
}

impl Flags {
    /// Returns a word whose last wait was released, with a new target above its value.
    ///
    /// A word's value only grows, so an old wait on it stays released when the word is reused.
    fn acquire(&mut self, gpu: &Gpu) -> Result<Flag, driver::CUresult> {
        let total = self.pages.len() * PAGE_WORDS;
        for step in 0..total {
            let position = (self.cursor + step) % total;
            let page = &mut self.pages[position / PAGE_WORDS];
            let word = position % PAGE_WORDS;
            let target = page.targets[word];
            let flag = Flag {
                host: page.host + word * 4,
                device: page.device + (word * 4) as u64,
                target,
            };
            if target != u32::MAX && flag.is_released() {
                page.targets[word] = target + 1;
                self.cursor = position + 1;
                return Ok(Flag {
                    target: target + 1,
                    ..flag
                });
            }
        }

        self.add_page(gpu)?;
        self.acquire(gpu)
    }

    /// Returns a word no operation will reuse, for a signal counter, with its current value as the target.
    fn dedicate(&mut self, gpu: &Gpu) -> Result<Flag, driver::CUresult> {
        let flag = self.acquire(gpu)?;
        let position = self.cursor - 1;
        self.pages[position / PAGE_WORDS].targets[position % PAGE_WORDS] = u32::MAX;
        Ok(Flag {
            target: flag.word().load(Ordering::Acquire),
            ..flag
        })
    }

    fn reclaim(&mut self, flag: Flag) {
        let Some(page) = self
            .pages
            .iter_mut()
            .find(|page| (page.host..page.host + PAGE_WORDS * 4).contains(&flag.host))
        else {
            return;
        };
        // The word's value is its target's, so `acquire` sees it released and hands it out with a target above.
        page.targets[(flag.host - page.host) / 4] = flag.word().load(Ordering::Acquire);
    }

    fn add_page(&mut self, gpu: &Gpu) -> Status {
        let (host, device) = gpu.with_context(gpu.devices[0].context, || {
            gpu.allocate_mapped(PAGE_WORDS * 4)
        })?;
        self.cursor = self.pages.len() * PAGE_WORDS;
        self.pages.push(Page {
            host,
            device,
            targets: vec![0; PAGE_WORDS],
        });
        Ok(())
    }
}

/// An internal stream on one virtual device and the event that marks the end of its last operation.
struct Lane {
    stream: usize,
    done: usize,
}

/// An operation that has arrivals but not all of them, watched for the rendezvous timeout.
struct Pending {
    clique: Arc<Clique>,
    key: Key,
    slot: Arc<Mutex<Slot>>,
}

/// A wait for host signals, watched for the rendezvous timeout.
struct SignalWait {
    rank: usize,
    device: usize,
    since: Instant,
    waits: Vec<(SignalKey, u64)>,
    flags: Vec<Flag>,
}

/// A signal's counter: the word the sender's stream writes, whose target is its value before the first signal, and the counts sent and taken since.
struct Signal {
    flag: Flag,
    sent: u32,
    taken: u32,
}

/// The fold kernel of each data type, by name.
struct Kernels {
    functions: HashMap<&'static CStr, usize>,
}

const DATA_TYPES: &[DataType] = &[
    DataType::I8,
    DataType::U8,
    DataType::I32,
    DataType::U32,
    DataType::I64,
    DataType::U64,
    DataType::F16,
    DataType::F32,
    DataType::F64,
    DataType::Bf16,
];

fn kernel_name(data_type: DataType) -> &'static CStr {
    match data_type {
        DataType::I8 => c"fold_i8",
        DataType::U8 => c"fold_u8",
        DataType::I32 => c"fold_i32",
        DataType::U32 => c"fold_u32",
        DataType::I64 => c"fold_i64",
        DataType::U64 => c"fold_u64",
        DataType::F16 => c"fold_f16",
        DataType::F32 => c"fold_f32",
        DataType::F64 => c"fold_f64",
        DataType::Bf16 => c"fold_bf16",
    }
}

/// One fold kernel launch: the staged inputs at `inputs`, `stride` bytes apart, folded from byte `offset` into `count` elements at `output`.
#[derive(Clone, Copy)]
struct Launch {
    data_type: DataType,
    operator: c_uint,
    inputs: u64,
    stride: u64,
    offset: u64,
    ranks: usize,
    scalars: u64,
    output: u64,
    count: usize,
}

/// Returns the operator code the fold kernels take, as `kernels/fold.cu` numbers them.
fn operator(reduction: &Reduction) -> c_uint {
    match reduction {
        Reduction::Sum => 0,
        Reduction::Product => 1,
        Reduction::Max => 2,
        Reduction::Min => 3,
        Reduction::Average => 4,
        Reduction::ScaledSum(_) => 5,
    }
}

/// The GPU backend's NCCL state.
pub(crate) struct Collectives {
    flags: Mutex<Flags>,
    kernels: OnceLock<Result<Kernels, driver::CUresult>>,
    lanes: OnceLock<Vec<Vec<Lane>>>,
    next_lane: AtomicUsize,
    pending: Mutex<Vec<Pending>>,
    signal_waits: Mutex<Vec<SignalWait>>,
    signals: Mutex<HashMap<(usize, SignalKey), Signal>>,
    next_handle: AtomicUsize,
    captured: Mutex<Vec<Arc<Captured>>>,
}

impl Default for Collectives {
    fn default() -> Self {
        Self {
            flags: Mutex::default(),
            kernels: OnceLock::new(),
            lanes: OnceLock::new(),
            next_lane: AtomicUsize::new(0),
            pending: Mutex::default(),
            signal_waits: Mutex::default(),
            signals: Mutex::default(),
            next_handle: AtomicUsize::new(0x1000),
            captured: Mutex::default(),
        }
    }
}

impl Gpu {
    /// Loads the fold kernels and the first page of flags.
    ///
    /// Loading a module or allocating pinned memory may wait for the real context to go idle, which never happens once a rank's stream waits on a flag, so both happen before any collective.
    pub(crate) fn prepare_collectives(&self) -> Result<(), InstallError> {
        self.kernels().map_err(|status| InstallError::Cuda {
            call: "cuModuleLoadData",
            status,
        })?;
        lock(&self.collectives.flags)
            .add_page(self)
            .map_err(|status| InstallError::Cuda {
                call: "cuMemHostAlloc",
                status,
            })?;
        // Creating a stream or an event waits for the whole real GPU, which a stream parked at a collective holds until a lane runs it, so every lane exists before any operation.
        let lanes = (0..self.devices.len())
            .map(|device| {
                self.with_context(self.devices[device].context, || {
                    (0..LANES_PER_DEVICE)
                        .map(|_| self.create_lane(device))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|status| InstallError::Cuda {
                call: "cuGreenCtxStreamCreate",
                status,
            })?;
        self.collectives.lanes.get_or_init(|| lanes);
        thread::Builder::new()
            .name("singe-nccl-watchdog".into())
            .spawn(|| {
                loop {
                    thread::sleep(WATCH_INTERVAL);
                    if let Some(gpu) = installed() {
                        gpu.expire_operations();
                        gpu.expire_signal_waits();
                    }
                }
            })
            .map_err(InstallError::Start)?;
        thread::Builder::new()
            .name("singe-nccl-replays".into())
            .spawn(serve_replays)
            .map_err(InstallError::Start)?;
        Ok(())
    }

    fn kernels(&self) -> Result<&Kernels, driver::CUresult> {
        self.collectives
            .kernels
            .get_or_init(|| {
                self.with_context(self.devices[0].context, || {
                    let mut module: driver::CUmodule = ptr::null_mut();
                    // SAFETY: the image is nul-terminated PTX text, and `module` is a local output slot.
                    check(unsafe {
                        (self.driver.module_load)(&raw mut module, FOLD_PTX.as_ptr().cast())
                    })?;
                    let mut functions = HashMap::new();
                    for &data_type in DATA_TYPES {
                        let name = kernel_name(data_type);
                        let mut function: driver::CUfunction = ptr::null_mut();
                        // SAFETY: the module was just loaded, and `function` is a local output slot.
                        check(unsafe {
                            (self.driver.module_function)(&raw mut function, module, name.as_ptr())
                        })?;
                        functions.insert(name, function.addr());
                    }
                    Ok(Kernels { functions })
                })
            })
            .as_ref()
            .map_err(|status| *status)
    }

    /// Takes an idle internal stream of `device`, or creates one; call with the device's context current.
    fn take_lane(&self, device: usize) -> Result<&Lane, driver::CUresult> {
        let lanes = self
            .collectives
            .lanes
            .get()
            .and_then(|lanes| lanes.get(device))
            .ok_or(driver::CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
        let finished = lanes.iter().find(|lane| {
            // SAFETY: each lane's event was created by the providers.
            let status = unsafe { (self.driver.event_query)(handle(lane.done)) };
            status == driver::CUresult::CUDA_SUCCESS
        });
        // Lane work waits only for events its parties recorded before parking, so a busy lane still runs it after its earlier work.
        Ok(finished.unwrap_or_else(|| {
            let next = self.collectives.next_lane.fetch_add(1, Ordering::Relaxed);
            &lanes[next % lanes.len()]
        }))
    }

    fn create_lane(&self, device: usize) -> Result<Lane, driver::CUresult> {
        let mut stream: driver::CUstream = ptr::null_mut();
        let mut done: driver::CUevent = ptr::null_mut();
        // SAFETY: `stream` is a local output slot, and the green context is the device's own for its lanes.
        check(unsafe {
            (self.driver.green_stream_create)(
                &raw mut stream,
                handle(self.devices[device].lanes),
                driver::CUstream_flags::CU_STREAM_NON_BLOCKING.0,
                0,
            )
        })?;
        // SAFETY: `done` is a local output slot.
        let created = check(unsafe {
            (self.driver.event_create)(
                &raw mut done,
                driver::CUevent_flags::CU_EVENT_DISABLE_TIMING.0,
            )
        });
        if let Err(status) = created {
            // SAFETY: the stream was created above, and nothing has used it.
            unsafe { (self.driver.stream_destroy)(stream) };
            return Err(status);
        }
        Ok(Lane {
            stream: stream.addr(),
            done: done.addr(),
        })
    }

    /// Records an event on `stream` and queues a wait on a new flag for each of `count` parts; call with the stream's context current.
    ///
    /// If a wait fails, the flags already waited on are released, so the stream does not hang on them.
    fn arrive_on_stream(
        &self,
        stream: driver::CUstream,
        count: usize,
    ) -> Result<(Arc<Event>, Vec<Flag>), driver::CUresult> {
        let mut event: driver::CUevent = ptr::null_mut();
        // SAFETY: `event` is a local output slot.
        check(unsafe {
            (self.driver.event_create)(
                &raw mut event,
                driver::CUevent_flags::CU_EVENT_DISABLE_TIMING.0,
            )
        })?;
        let event = Arc::new(Event(event.addr()));
        // SAFETY: the event was just created, and the driver validates the stream.
        check(unsafe { (self.driver.event_record)(handle(event.0), stream) })?;
        let mut flags = Vec::with_capacity(count);
        for _ in 0..count {
            let acquired = lock(&self.collectives.flags).acquire(self);
            let queued = acquired.and_then(|flag| {
                flags.push(flag);
                // SAFETY: the flag's word is mapped pinned memory that stays allocated.
                check(unsafe {
                    (self.driver.stream_wait_value)(
                        stream,
                        flag.device,
                        flag.target,
                        driver::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ.0,
                    )
                })
            });
            if let Err(status) = queued {
                for flag in &flags {
                    flag.release();
                }
                return Err(status);
            }
        }
        Ok((event, flags))
    }

    /// Adds one party's arrival, and runs the operation if it was the last.
    fn arrive(&self, part: Part, ticket: Ticket, device: usize) {
        let Part {
            clique,
            key,
            slot,
            party,
            contribution,
        } = part;
        let mut guard = lock(&slot);
        if guard.is_settled {
            drop(guard);
            ticket.flag.release();
            self.fail(
                device,
                format!("nccl operation {key:?} arrived after the rendezvous gave up on it"),
            );
            return;
        }

        guard.arrivals[party] = Some(Arrival {
            contribution,
            ticket: Some(ticket),
        });
        let is_first = guard.since.is_none();
        guard.since.get_or_insert_with(Instant::now);
        if !guard.is_complete() {
            drop(guard);
            if is_first {
                lock(&self.collectives.pending).push(Pending {
                    clique,
                    key,
                    slot: Arc::clone(&slot),
                });
            }
            return;
        }

        guard.is_settled = true;
        let arrivals: Vec<Arrival> = mem::take(&mut guard.arrivals)
            .into_iter()
            .flatten()
            .collect();
        drop(guard);
        clique.remove_slot(key);
        self.perform(&clique, key, device, arrivals);
    }

    /// Runs a complete operation on an internal stream of `device`, or releases its parties with a failure.
    fn perform(&self, clique: &Clique, key: Key, device: usize, arrivals: Vec<Arrival>) {
        let contributions: Vec<_> = arrivals
            .iter()
            .map(|arrival| arrival.contribution.clone())
            .collect();
        let tickets: Vec<Ticket> = arrivals
            .into_iter()
            .filter_map(|arrival| arrival.ticket)
            .collect();
        let failure = match Plan::create(&contributions) {
            Err(error) => Some(error.to_string()),
            Ok(plan) => self
                .with_context(self.devices[device].context, || {
                    self.run(device, &plan, &tickets)
                })
                .err()
                .map(|status| format!("nccl operation {key:?} failed on the GPU with {status:?}")),
        };
        if let Some(message) = failure {
            for ticket in &tickets {
                ticket.flag.release();
            }
            for party in 0..tickets.len() {
                if let Some(device) = clique.device_of(key.rank(party)) {
                    self.fail(device, message.clone());
                }
            }
        }
    }

    /// Queues `plan` on an internal stream of `device`.
    fn run(&self, device: usize, plan: &Plan, tickets: &[Ticket]) -> Status {
        self.queue_on_lane(self.take_lane(device)?, plan, tickets)
    }

    /// Queues `plan` on `lane` after every party's event, then releases each party's flag and records the lane's event.
    fn queue_on_lane(&self, lane: &Lane, plan: &Plan, tickets: &[Ticket]) -> Status {
        let stream: driver::CUstream = handle(lane.stream);
        for event in tickets.iter().filter_map(|ticket| ticket.event.as_ref()) {
            // SAFETY: the event was recorded on the party's stream and is alive.
            check(unsafe { (self.driver.stream_wait_event)(stream, handle(event.0), 0) })?;
        }

        self.queue_plan(stream, plan)?;
        for ticket in tickets {
            // SAFETY: the flag's word is mapped pinned memory that stays allocated.
            check(unsafe {
                (self.driver.stream_write_value)(stream, ticket.flag.device, ticket.flag.target, 0)
            })?;
        }
        // SAFETY: the lane's event and stream were created by the providers.
        check(unsafe { (self.driver.event_record)(handle(lane.done), stream) })
    }

    /// Queues the copies and folds of `plan` on `stream`, staging every input in scratch memory first.
    fn queue_plan(&self, stream: driver::CUstream, plan: &Plan) -> Status {
        let mut offsets = Vec::with_capacity(plan.inputs.len());
        let mut staged = 0;
        for (_, bytes) in &plan.inputs {
            offsets.push(staged);
            staged += bytes.next_multiple_of(STAGING_ALIGNMENT);
        }

        let scalars_offset = staged;
        let is_scaled = matches!(plan.reduction, Some((Reduction::ScaledSum(_), _)));
        if is_scaled {
            staged += plan.inputs.len() * SCALAR_BYTES;
        }

        if staged == 0 {
            return Ok(());
        }

        let mut scratch = 0;
        // SAFETY: `scratch` is a local output slot; the stream belongs to the current context.
        check(unsafe { (self.driver.allocate_async)(&raw mut scratch, staged as u64, stream) })?;
        let copy = |destination: u64, source: u64, bytes: usize| {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: both ranges are device memory the operation's parties named, or scratch memory.
            check(unsafe { (self.driver.copy_async)(destination, source, bytes as u64, stream) })
        };
        for ((address, bytes), offset) in plan.inputs.iter().zip(&offsets) {
            copy(scratch + *offset as u64, *address, *bytes)?;
        }

        for write in &plan.writes {
            copy(
                write.to,
                scratch + (offsets[write.input] + write.offset) as u64,
                write.bytes,
            )?;
        }

        if let Some((reduction, scalars)) = &plan.reduction {
            let scalars_address = if is_scaled {
                for (rank, scalar) in scalars.iter().enumerate() {
                    let destination = scratch + (scalars_offset + rank * SCALAR_BYTES) as u64;
                    self.stage_scalar(stream, destination, scalar, plan.data_type)?;
                }
                scratch + scalars_offset as u64
            } else {
                0
            };
            let stride = plan
                .inputs
                .first()
                .map_or(0, |(_, bytes)| bytes.next_multiple_of(STAGING_ALIGNMENT));
            for fold in &plan.folds {
                self.launch_fold(
                    stream,
                    Launch {
                        data_type: plan.data_type,
                        operator: operator(reduction),
                        inputs: scratch,
                        stride: stride as u64,
                        offset: fold.offset as u64,
                        ranks: plan.inputs.len(),
                        scalars: scalars_address,
                        output: fold.to,
                        count: fold.bytes / plan.data_type.size(),
                    },
                )?;
            }
        }

        // SAFETY: the scratch memory was allocated on this stream, and every use of it is queued before.
        check(unsafe { (self.driver.free_async)(scratch, stream) })
    }

    /// Writes one rank's scaled-sum scalar into scratch memory on `stream`.
    fn stage_scalar(
        &self,
        stream: driver::CUstream,
        destination: u64,
        scalar: &Scalar,
        data_type: DataType,
    ) -> Status {
        let element_bytes = data_type.size();
        match scalar {
            Scalar::Device(address) => {
                // SAFETY: the scalar's address is device memory the rank named.
                check(unsafe {
                    (self.driver.copy_async)(destination, *address, element_bytes as u64, stream)
                })
            }
            Scalar::Host(bytes) => {
                let mut value = [0u8; SCALAR_BYTES];
                let len = bytes.len().min(SCALAR_BYTES);
                value[..len].copy_from_slice(&bytes[..len]);
                // SAFETY: each set writes within the rank's scalar slot in scratch memory.
                unsafe {
                    match element_bytes {
                        1 => check((self.driver.set_8)(destination, value[0], 1, stream)),
                        2 => check((self.driver.set_16)(
                            destination,
                            u16::from_le_bytes([value[0], value[1]]),
                            1,
                            stream,
                        )),
                        _ => {
                            let (words, _) = value[..element_bytes].as_chunks::<4>();
                            for (word, chunk) in words.iter().enumerate() {
                                check((self.driver.set_32)(
                                    destination + 4 * word as u64,
                                    u32::from_le_bytes(*chunk),
                                    1,
                                    stream,
                                ))?;
                            }
                            Ok(())
                        }
                    }
                }
            }
        }
    }

    fn launch_fold(&self, stream: driver::CUstream, launch: Launch) -> Status {
        let Launch {
            data_type,
            mut operator,
            mut inputs,
            mut stride,
            mut offset,
            ranks,
            mut scalars,
            mut output,
            count,
        } = launch;
        if count == 0 {
            return Ok(());
        }

        let function = self.kernels()?.functions[kernel_name(data_type)];
        let mut ranks =
            c_uint::try_from(ranks).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let mut count = count as u64;
        let mut parameters: [*mut c_void; 8] = [
            (&raw mut inputs).cast(),
            (&raw mut stride).cast(),
            (&raw mut offset).cast(),
            (&raw mut ranks).cast(),
            (&raw mut scalars).cast(),
            (&raw mut operator).cast(),
            (&raw mut output).cast(),
            (&raw mut count).cast(),
        ];
        let threads = 256;
        let blocks = c_uint::try_from(count.div_ceil(u64::from(threads)).min(1024)).unwrap_or(1024);
        // SAFETY: the parameters match the kernel's signature in `kernels/fold.cu` and outlive the launch call.
        check(unsafe {
            (self.driver.launch)(
                handle(function),
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                parameters.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Gives up on operations whose first arrival waited longer than the rendezvous timeout, releasing the arrived parties.
    fn expire_operations(&self) {
        let watched = mem::take(&mut *lock(&self.collectives.pending));
        let mut kept = Vec::with_capacity(watched.len());
        for pending in watched {
            let mut slot = lock(&pending.slot);
            if slot.is_settled {
                continue;
            }

            if slot
                .since
                .is_none_or(|since| since.elapsed() <= RENDEZVOUS_TIMEOUT)
            {
                drop(slot);
                kept.push(pending);
                continue;
            }

            slot.is_settled = true;
            let missing: Vec<usize> = slot.missing_ranks(pending.key).collect();
            let arrived: Vec<(usize, Ticket)> = mem::take(&mut slot.arrivals)
                .into_iter()
                .enumerate()
                .filter_map(|(party, arrival)| Some((pending.key.rank(party), arrival?.ticket?)))
                .collect();
            drop(slot);
            pending.clique.remove_slot(pending.key);
            let message = format!(
                "nccl operation {:?} waited {} s for ranks {missing:?}, which never called it",
                pending.key,
                RENDEZVOUS_TIMEOUT.as_secs()
            );
            for (rank, ticket) in arrived {
                ticket.flag.release();
                if let Some(device) = pending.clique.device_of(rank) {
                    self.fail(device, message.clone());
                }
            }
        }

        lock(&self.collectives.pending).extend(kept);
    }

    /// Gives up on signal waits older than the rendezvous timeout, releasing their streams.
    fn expire_signal_waits(&self) {
        let mut waits = lock(&self.collectives.signal_waits);
        waits.retain(|wait| {
            if wait.flags.iter().all(|flag| flag.is_released()) {
                return false;
            }

            if wait.since.elapsed() <= RENDEZVOUS_TIMEOUT {
                return true;
            }

            let arrived = |key: &SignalKey| {
                let position = wait
                    .waits
                    .iter()
                    .position(|(other, _)| other == key)
                    .unwrap_or(0);
                let flag = wait.flags[position];
                let start = u64::from(flag.target).saturating_sub(wait.waits[position].1);
                u64::from(flag.word().load(Ordering::Acquire)).saturating_sub(start)
            };
            self.fail(
                wait.device,
                missing_signals(wait.rank, &wait.waits, arrived),
            );
            for flag in &wait.flags {
                flag.release();
            }
            false
        });
    }

    /// Returns the counter of `key`, giving it a word on first use.
    fn signal<'a>(
        &self,
        signals: &'a mut HashMap<(usize, SignalKey), Signal>,
        key: (usize, SignalKey),
    ) -> Result<&'a mut Signal, driver::CUresult> {
        Ok(match signals.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(Signal {
                flag: lock(&self.collectives.flags).dedicate(self)?,
                sent: 0,
                taken: 0,
            }),
        })
    }

    fn is_capturing(&self, stream: driver::CUstream) -> Result<bool, driver::CUresult> {
        // The driver answers for the legacy stream with an error while another stream captures, and no default stream captures.
        if is_default_stream(stream) {
            return Ok(false);
        }

        let mut status = driver::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        // SAFETY: `status` is a local output slot; the driver validates the stream.
        check(unsafe { (self.driver.stream_is_capturing)(stream, &raw mut status) })?;
        Ok(status != driver::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    fn capture(&self, stream: driver::CUstream, device: usize, parts: Vec<Part>) -> Status {
        let mut captured = Vec::with_capacity(parts.len());
        for part in parts {
            let flag = lock(&self.collectives.flags).dedicate(self)?;
            captured.push(CapturedPart {
                part: part.capture(),
                flag: Flag { target: 1, ..flag },
            });
        }

        for part in &captured {
            // SAFETY: the flag's word is mapped pinned memory that stays allocated.
            check(unsafe { (self.driver.stream_write_value)(stream, part.flag.device, 0, 0) })?;
        }

        let arrival = lock(&self.collectives.flags).dedicate(self)?;
        arrival.word().store(0, Ordering::Release);
        // The write follows the stream's earlier work, so the operation needs no event to read its inputs after.
        // A host node would do the same, but a launch of a graph with many host nodes can wait for earlier ones to run, which they do only once every rank has launched.
        // SAFETY: the flag's word is mapped pinned memory that stays allocated.
        check(unsafe { (self.driver.stream_write_value)(stream, arrival.device, 1, 0) })?;
        let captured = Arc::new(Captured {
            device,
            parts: captured,
            arrival,
            replays: AtomicU64::new(0),
            is_dropped: AtomicBool::new(false),
        });
        // The replay worker watches a captured operation's arrival until the graphs that hold it are gone, since one may launch any time.
        lock(&self.collectives.captured).push(Arc::clone(&captured));
        self.drop_with_graph(stream, &captured)?;
        for part in &captured.parts {
            // SAFETY: the flag's word is mapped pinned memory that stays allocated.
            check(unsafe {
                (self.driver.stream_wait_value)(
                    stream,
                    part.flag.device,
                    part.flag.target,
                    driver::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ.0,
                )
            })?;
        }
        Ok(())
    }

    fn drop_with_graph(&self, stream: driver::CUstream, captured: &Arc<Captured>) -> Status {
        let mut status = driver::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut graph: driver::CUgraph = ptr::null_mut();
        // SAFETY: `status` and `graph` are local output slots, the driver takes null for the outputs not wanted, and the driver validates the stream.
        check(unsafe {
            (self.driver.stream_capture_info)(
                stream,
                &raw mut status,
                ptr::null_mut(),
                &raw mut graph,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;

        // Every executable instantiated from the graph retains its user objects, so the destroy callback runs once the graph and all of them are gone.
        let data = Arc::into_raw(Arc::clone(captured))
            .cast_mut()
            .cast::<c_void>();
        let mut object: driver::CUuserObject = ptr::null_mut();
        // SAFETY: `object` is a local output slot, and `drop_captured` takes back the reference `data` holds.
        let created = check(unsafe {
            (self.driver.user_object_create)(
                &raw mut object,
                data,
                Some(drop_captured),
                1,
                driver::CUuserObject_flags_enum::CU_USER_OBJECT_NO_DESTRUCTOR_SYNC.0,
            )
        });
        if let Err(status) = created {
            // SAFETY: the driver did not take `data`, so the reference it holds is still this function's.
            drop(unsafe { Arc::from_raw(data.cast::<Captured>().cast_const()) });
            captured.is_dropped.store(true, Ordering::Release);
            return Err(status);
        }

        // SAFETY: the driver made `object` and `graph`, and the move passes it the one reference held here.
        let retained = check(unsafe {
            (self.driver.graph_retain_user_object)(
                graph,
                object,
                1,
                driver::CUuserObjectRetain_flags_enum::CU_GRAPH_USER_OBJECT_MOVE.0,
            )
        });
        if retained.is_err() {
            // SAFETY: the reference stays here when the move fails, and releasing it runs `drop_captured`.
            unsafe { (self.driver.user_object_release)(object, 1) };
        }
        retained
    }

    /// Runs `body` with `device`'s context current and maps a failure to an NCCL result.
    fn on_device<T>(
        &self,
        device: usize,
        body: impl FnOnce() -> Result<T, driver::CUresult>,
    ) -> Result<T, sys::ncclResult_t> {
        let context = self.device(device).map_err(cuda)?.context;
        self.with_context(context, body).map_err(cuda)
    }

    fn physical_property(&self) -> driver::CUmemAllocationProp {
        let mut property = driver::CUmemAllocationProp {
            type_: driver::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            ..driver::CUmemAllocationProp::default()
        };
        property.location.type_ = driver::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        property.location.__bindgen_anon_1.id = self.physical;
        property
    }
}

impl Backend for Gpu {
    fn current_device(&self) -> Result<usize, sys::ncclResult_t> {
        self.runtime_device().map_err(cuda)
    }

    fn device_count(&self) -> usize {
        self.devices.len()
    }

    fn topology(&self) -> Topology {
        self.options.topology
    }

    fn has_multicast(&self) -> bool {
        false
    }

    fn handle(&self) -> usize {
        self.collectives
            .next_handle
            .fetch_add(0x10, Ordering::Relaxed)
    }

    fn failure(&self, device: usize) -> Option<String> {
        self.state().failures.get(device).cloned().flatten()
    }

    fn last_failure(&self) -> Option<String> {
        self.state().failures.iter().flatten().next().cloned()
    }

    fn issue(&self, stream: runtime::cudaStream_t, device: usize, parts: Vec<Part>) -> Outcome {
        let context = self.stream_context(stream, device).map_err(cuda)?;
        let is_capturing = self
            .with_context(context, || self.is_capturing(stream))
            .map_err(cuda)?;
        if is_capturing {
            return self
                .with_context(context, || self.capture(stream, device, parts))
                .map_err(cuda);
        }

        let (event, flags) = self
            .with_context(context, || {
                self.ordered(stream, || self.arrive_on_stream(stream, parts.len()))
            })
            .map_err(cuda)?;
        for (part, flag) in parts.into_iter().zip(flags) {
            let ticket = Ticket {
                event: Some(Arc::clone(&event)),
                flag,
            };
            self.arrive(part, ticket, device);
        }
        Ok(())
    }

    fn synchronize(&self, device: usize) -> Outcome {
        self.synchronize_device(device).map_err(cuda)
    }

    fn put_signal(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        put: Option<Put>,
        signal: SignalKey,
    ) -> Outcome {
        let key = clique_key(&clique);
        let context = self.stream_context(stream, device).map_err(cuda)?;
        self.with_context(context, || {
            self.ordered(stream, || {
                if let Some(put) = &put {
                    let destination =
                        gin::resolve(put.clique, put.sequence, put.peer, put.offset, put.bytes)
                            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
                    if put.bytes > 0 {
                        // SAFETY: the source is the caller's device memory, and the destination lies in a registered window.
                        check(unsafe {
                            (self.driver.copy_async)(
                                destination,
                                put.source,
                                put.bytes as u64,
                                stream,
                            )
                        })?;
                    }
                }

                let mut signals = lock(&self.collectives.signals);
                let counter = self.signal(&mut signals, (key, signal))?;
                counter.sent += 1;
                let (word, value) = (
                    counter.flag.device,
                    counter.flag.target.wrapping_add(counter.sent),
                );
                drop(signals);
                // SAFETY: the signal's word is mapped pinned memory that stays allocated.
                check(unsafe { (self.driver.stream_write_value)(stream, word, value, 0) })
            })
        })
        .map_err(cuda)
    }

    fn wait_signals(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        waits: Vec<(SignalKey, u64)>,
    ) -> Outcome {
        let key = clique_key(&clique);
        let context = self.stream_context(stream, device).map_err(cuda)?;
        let flags = self
            .with_context(context, || {
                self.ordered(stream, || {
                    let mut flags = Vec::with_capacity(waits.len());
                    for (signal, expected) in &waits {
                        let expected = u32::try_from(*expected)
                            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
                        let mut signals = lock(&self.collectives.signals);
                        let counter = self.signal(&mut signals, (key, *signal))?;
                        let taken = counter.taken.wrapping_add(expected);
                        let flag = Flag {
                            target: counter.flag.target.wrapping_add(taken),
                            ..counter.flag
                        };
                        // SAFETY: the signal's word is mapped pinned memory that stays allocated.
                        check(unsafe {
                            (self.driver.stream_wait_value)(
                                stream,
                                flag.device,
                                flag.target,
                                driver::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ.0,
                            )
                        })?;
                        counter.taken = taken;
                        drop(signals);
                        flags.push(flag);
                    }
                    Ok(flags)
                })
            })
            .map_err(cuda)?;
        let rank = waits.first().map_or(0, |((to, ..), _)| *to);
        lock(&self.collectives.signal_waits).push(SignalWait {
            rank,
            device,
            since: Instant::now(),
            waits,
            flags,
        });
        Ok(())
    }

    fn allocate(&self, device: usize, bytes: u64) -> Result<u64, sys::ncclResult_t> {
        self.on_device(device, || {
            Self::allocate(self, device, bytes, || {
                let mut address = 0;
                // SAFETY: `address` is a local output slot.
                check(unsafe { (self.driver.allocate)(&raw mut address, bytes) })?;
                Ok(address)
            })
        })
    }

    fn free(&self, address: u64) -> Outcome {
        // SAFETY: the address is an allocation the backend made.
        check(unsafe { (self.driver.free)(address) }).map_err(cuda)?;
        self.forget(address);
        Ok(())
    }

    fn write(&self, device: usize, address: u64, bytes: Vec<u8>) -> Outcome {
        self.on_device(device, || {
            // SAFETY: `bytes` outlives the synchronous copy, and the address is device memory the backend allocated.
            check(unsafe {
                (self.driver.copy_to_device)(address, bytes.as_ptr().cast(), bytes.len() as u64)
            })
        })
    }

    fn granularity(&self) -> u64 {
        let property = self.physical_property();
        let mut granularity = 0;
        // SAFETY: `granularity` is a local output slot, and `property` names the real device.
        let status = unsafe {
            (self.driver.granularity)(
                &raw mut granularity,
                &raw const property,
                driver::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        if status == driver::CUresult::CUDA_SUCCESS && granularity > 0 {
            granularity
        } else {
            driver_api::GRANULARITY
        }
    }

    fn allocate_physical(&self, device: usize, size: u64) -> Result<u64, sys::ncclResult_t> {
        let property = self.physical_property();
        self.on_device(device, || {
            self.charge(device, size)?;
            let mut physical = 0;
            // SAFETY: `physical` is a local output slot, and `property` names the real device.
            let created = check(unsafe {
                (self.driver.physical_create)(&raw mut physical, size, &raw const property, 0)
            });
            if let Err(status) = created {
                self.refund(device, size);
                return Err(status);
            }

            self.state().physical.insert(physical, (device, size));
            Ok(physical)
        })
    }

    fn release_physical(&self, physical: u64) -> Outcome {
        // SAFETY: the handle is physical memory the backend created.
        check(unsafe { (self.driver.physical_release)(physical) }).map_err(cuda)?;
        self.forget_physical(physical);
        Ok(())
    }

    fn reserve(&self, size: u64, alignment: u64) -> Result<u64, sys::ncclResult_t> {
        self.on_device(0, || {
            let mut address = 0;
            // SAFETY: `address` is a local output slot.
            check(unsafe { (self.driver.reserve)(&raw mut address, size, alignment, 0, 0) })?;
            Ok(address)
        })
    }

    fn free_reservation(&self, address: u64, size: u64) -> Outcome {
        // SAFETY: the range is a reservation the backend made, with its size.
        check(unsafe { (self.driver.free_reservation)(address, size) }).map_err(cuda)
    }

    fn map(&self, address: u64, size: u64, physical: u64, _devices: &[usize]) -> Outcome {
        let access = driver::CUmemAccessDesc {
            location: self.physical_property().location,
            flags: driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        self.on_device(0, || {
            // SAFETY: the range lies in a reservation the backend made, and the handle is its physical memory.
            unsafe {
                check((self.driver.map)(address, size, 0, physical, 0))?;
                check((self.driver.set_access)(
                    address,
                    size,
                    &raw const access,
                    1,
                ))
            }
        })
    }

    fn unmap(&self, address: u64, size: u64) -> Outcome {
        // SAFETY: the range was mapped by the backend.
        check(unsafe { (self.driver.unmap)(address, size) }).map_err(cuda)
    }

    fn multicast(
        &self,
        _devices: &[usize],
        _bytes: u64,
    ) -> Result<Option<Multicast>, sys::ncclResult_t> {
        Ok(None)
    }

    fn bind_multicast(
        &self,
        _multicast: Multicast,
        _offset: u64,
        _device: usize,
        _physical: u64,
        _physical_offset: u64,
        _size: u64,
    ) -> Outcome {
        Err(sys::ncclResult_t::ncclInvalidUsage)
    }

    fn unbind_multicast(&self, _multicast: Multicast, _offset: u64, _device: usize) -> Outcome {
        Err(sys::ncclResult_t::ncclInvalidUsage)
    }

    fn install_gin(
        &self,
        layout: &Layout,
        device: usize,
        clique: usize,
        rank: usize,
        owner: u64,
    ) -> Result<Placement, sys::ncclResult_t> {
        self.place_gin(layout, device, clique, rank, owner)
    }

    fn uninstall_gin(&self, owner: u64) -> Outcome {
        self.remove_gin(owner)
    }
}
