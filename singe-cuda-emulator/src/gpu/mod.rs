pub(crate) mod collective;
mod driver_api;
mod gin;
mod legacy;
mod real;
mod runtime_api;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    env,
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    ptr,
    sync::{Mutex, MutexGuard, OnceLock, PoisonError},
};

use singe_cuda_sys::driver;

use crate::{
    GpuOptions, InstallError, machine,
    machine::{Status, is_default_stream},
    nccl,
};

/// The real memory left out of the virtual devices' budgets, for allocations the libraries make on their own.
const LIBRARY_RESERVE_BYTES: usize = 512 << 20;

/// The variable the real driver reads at `cuInit` to choose between lazy and eager module loading.
const MODULE_LOADING: &str = "CUDA_MODULE_LOADING";

const DEVICE_MAX_CONNECTIONS: &str = "CUDA_DEVICE_MAX_CONNECTIONS";

/// One virtual device: a green context on its own partition of the real GPU's SMs and its own hardware queues.
struct VirtualDevice {
    green: usize,
    context: usize,
    lanes: usize,
    sms: c_int,
    bytes: u64,
}

/// What the real GPU reports about itself, from which each virtual device's identity is derived.
struct Identity {
    name: String,
    uuid: [c_char; 16],
    domain: c_int,
    bus: c_int,
    slot: c_int,
}

/// A context the providers created, with the device it belongs to and its green context.
#[derive(Clone, Copy)]
struct Owned {
    device: usize,
    green: usize,
    /// Whether the providers created the green context, so destroying the context destroys it.
    is_created: bool,
}

#[derive(Default)]
pub(crate) struct State {
    /// Contexts from `cuCtxCreate` and from green contexts the program made, by handle.
    contexts: HashMap<usize, Owned>,
    /// Green contexts the program made with `cuGreenCtxCreate`, by handle, with their device.
    greens: HashMap<usize, usize>,
    /// Device allocations through the providers, by address, with their device and bytes.
    allocations: BTreeMap<u64, (usize, u64)>,
    /// Physical memory from `cuMemCreate`, by handle, with its device and bytes.
    physical: HashMap<u64, (usize, u64)>,
    /// Bytes allocated on each device through the providers.
    used: Vec<u64>,
    /// Pairs of accessing and owning devices with peer access enabled.
    peers: BTreeSet<(usize, usize)>,
    /// The flags each device's primary context was given, through the driver or the runtime.
    flags: Vec<c_uint>,
    primary_references: Vec<usize>,
    /// The blocking streams and legacy default stream events that keep legacy stream order.
    streams: legacy::Streams,
    /// The first asynchronous failure on each device, which NCCL reports.
    failures: Vec<Option<String>>,
}

/// Virtual GPUs on one real GPU, created once by [`install_on_gpu`](crate::install_on_gpu).
pub(crate) struct Gpu {
    options: GpuOptions,
    driver: real::Driver,
    runtime: real::Runtime,
    driver_streams: legacy::DriverStreams,
    runtime_streams: legacy::RuntimeStreams,
    physical: driver::CUdevice,
    /// The real device's primary context, which the runtime makes current on a thread that has none.
    physical_primary: usize,
    devices: Vec<VirtualDevice>,
    identity: Identity,
    state: Mutex<State>,
    collectives: collective::Collectives,
    gin: gin::Proxy,
}

static GPU: OnceLock<Gpu> = OnceLock::new();

pub(crate) fn installed() -> Option<&'static Gpu> {
    GPU.get()
}

fn gpu() -> Result<&'static Gpu, driver::CUresult> {
    installed().ok_or(driver::CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

/// Returns the real handle with the provenance the driver exposed when it returned the handle.
fn handle<T>(address: usize) -> *mut T {
    ptr::with_exposed_provenance_mut(address)
}

/// Turns a real call's status into a result.
fn check(status: driver::CUresult) -> Status {
    if status == driver::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(status)
    }
}

/// Returns the virtual device a CUDA device ordinal names, with the gpu it belongs to.
fn device_index(device: driver::CUdevice) -> Result<(&'static Gpu, usize), driver::CUresult> {
    let gpu = gpu()?;
    let device = machine::index(device)?;
    gpu.device(device)?;
    Ok((gpu, device))
}

/// Returns a virtual device's index as a CUDA ordinal.
fn ordinal(device: usize) -> Result<c_int, driver::CUresult> {
    c_int::try_from(device).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)
}

/// Turns the status of a real call made during install into an error naming the call.
fn step(call: &'static str, status: driver::CUresult) -> Result<(), InstallError> {
    check(status).map_err(|status| InstallError::Cuda { call, status })
}

pub(crate) fn install(options: GpuOptions) -> Result<(), InstallError> {
    if let Some(gpu) = installed() {
        return if gpu.options == options {
            Ok(())
        } else {
            Err(InstallError::Installed)
        };
    }

    // Every virtual device shares the real context, so a lazily loaded kernel would wait for kernels of other virtual devices, which may spin until it runs.
    if env::var_os(MODULE_LOADING).is_none() {
        // SAFETY: `install_on_gpu` documents that it must run before the program starts other threads.
        unsafe { env::set_var(MODULE_LOADING, "EAGER") };
    }

    // The virtual devices divide the hardware queues among themselves, so they ask for as many as the driver allows.
    if env::var_os(DEVICE_MAX_CONNECTIONS).is_none() {
        // SAFETY: `install_on_gpu` documents that it must run before the program starts other threads.
        unsafe { env::set_var(DEVICE_MAX_CONNECTIONS, "32") };
    }

    let driver = real::Driver::load(&real::DRIVER)?;
    let runtime = real::Runtime::load(&real::RUNTIME)?;
    let driver_streams = legacy::DriverStreams::load()?;
    let runtime_streams = legacy::RuntimeStreams::load()?;
    let count = options.topology.device_count();
    let mut physical = 0;
    let mut primary = ptr::null_mut();
    // SAFETY: each call writes a local output slot.
    unsafe {
        step("cuInit", (driver.init)(0))?;
        step(
            "cuDeviceGet",
            (driver.device_get)(&raw mut physical, options.physical_device),
        )?;
        step(
            "cuDevicePrimaryCtxRetain",
            (driver.primary_retain)(&raw mut primary, physical),
        )?;
    }

    // SAFETY: the driver returned `physical`.
    let identity = unsafe { identity(&driver, physical) }?;
    // SAFETY: the driver returned `physical`.
    let groups = unsafe { partitions(&driver, physical, count) }?;
    let queues = workqueues(&driver, physical, count)?;

    let (mut free, mut total) = (0, 0);
    let mut popped = ptr::null_mut();
    // SAFETY: the driver retained `primary`, the pop undoes the push, and the query writes local output slots.
    unsafe {
        step("cuCtxPushCurrent", (driver.context_push)(primary))?;
        let info = (driver.memory_info)(&raw mut free, &raw mut total);
        step("cuCtxPopCurrent", (driver.context_pop)(&raw mut popped))?;
        step("cuMemGetInfo", info)?;
    }

    let bytes = options
        .device_bytes
        .unwrap_or_else(|| (free as usize).saturating_sub(LIBRARY_RESERVE_BYTES) / count.max(1))
        as u64;

    // A collective's streams wait on the GPU for every rank to arrive and for an internal stream to run it, so a virtual device's streams and its internal ones each get hardware queues no other waits in front of.
    let mut devices = Vec::with_capacity(count);
    for group in groups {
        let green = green_context(&driver, physical, group, queues)?;
        let lanes = green_context(&driver, physical, group, queues)?;
        let mut context: driver::CUcontext = ptr::null_mut();
        // SAFETY: `context` is a local output slot, and the driver created `green`.
        step("cuCtxFromGreenCtx", unsafe {
            (driver.context_from_green)(&raw mut context, green)
        })?;

        // SAFETY: an SM resource's union holds its SM fields.
        let sms = unsafe { group.__bindgen_anon_1.sm.smCount };
        devices.push(VirtualDevice {
            green: green.addr(),
            context: context.addr(),
            lanes: lanes.addr(),
            sms: c_int::try_from(sms).unwrap_or(c_int::MAX),
            bytes,
        });
    }

    let gpu = Gpu {
        options,
        driver,
        runtime,
        driver_streams,
        runtime_streams,
        physical,
        physical_primary: primary.addr(),
        devices,
        identity,
        state: Mutex::new(State {
            used: vec![0; count],
            flags: vec![0; count],
            primary_references: vec![0; count],
            failures: vec![None; count],
            ..State::default()
        }),
        collectives: collective::Collectives::default(),
        gin: gin::Proxy::default(),
    };
    gpu.prepare_collectives()?;
    if GPU.set(gpu).is_err() {
        return Err(InstallError::Installed);
    }

    singe_cuda_sys::provide_driver(driver_api::provide)?;
    singe_cuda_sys::provide_runtime(runtime_api::provide)?;
    singe_nccl_sys::provide(nccl::provide)?;
    Ok(())
}

/// Reads the real device's name, UUID, and PCI location.
///
/// # Safety
///
/// `physical` must be a device the driver returned.
unsafe fn identity(
    driver: &real::Driver,
    physical: driver::CUdevice,
) -> Result<Identity, InstallError> {
    let mut name = [0 as c_char; 256];
    // SAFETY: `name` holds 256 bytes, and the caller passes a valid device.
    step("cuDeviceGetName", unsafe {
        (driver.device_name)(name.as_mut_ptr(), 256, physical)
    })?;
    // SAFETY: the driver wrote a nul-terminated name into `name`.
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let mut uuid = driver::CUuuid::default();
    // SAFETY: `uuid` is a local output slot.
    step("cuDeviceGetUuid", unsafe {
        (driver.device_uuid)(&raw mut uuid, physical)
    })?;
    let attribute = |attribute: driver::CUdevice_attribute| {
        let mut value = 0;
        // SAFETY: `value` is a local output slot.
        step("cuDeviceGetAttribute", unsafe {
            (driver.device_attribute)(&raw mut value, attribute, physical)
        })
        .map(|()| value)
    };
    Ok(Identity {
        name,
        uuid: uuid.bytes,
        domain: attribute(driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?,
        bus: attribute(driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?,
        slot: attribute(driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?,
    })
}

fn workqueues(
    driver: &real::Driver,
    physical: driver::CUdevice,
    count: usize,
) -> Result<driver::CUdevResource, InstallError> {
    let mut queues = driver::CUdevResource::default();
    // SAFETY: `queues` is a local output slot, and the driver validates the device.
    step("cuDeviceGetDevResource", unsafe {
        (driver.device_resource)(
            physical,
            &raw mut queues,
            driver::CUdevResourceType::CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG,
        )
    })?;
    // Each virtual device's two green contexts take an equal share of the device's queues, which the balanced scope keeps from every other balanced green context where the driver can.
    let contexts = c_uint::try_from(count.saturating_mul(2)).unwrap_or(c_uint::MAX);
    // SAFETY: a workqueue configuration's union holds its configuration fields.
    let configuration = unsafe { &mut queues.__bindgen_anon_1.wqConfig };
    configuration.wqConcurrencyLimit = (configuration.wqConcurrencyLimit / contexts.max(1)).max(1);
    configuration.sharingScope =
        driver::CUdevWorkqueueConfigScope::CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;
    Ok(queues)
}

fn green_context(
    driver: &real::Driver,
    physical: driver::CUdevice,
    group: driver::CUdevResource,
    queues: driver::CUdevResource,
) -> Result<driver::CUgreenCtx, InstallError> {
    let mut resources = [group, queues];
    let mut description: driver::CUdevResourceDesc = ptr::null_mut();
    let mut green: driver::CUgreenCtx = ptr::null_mut();
    // SAFETY: `resources` holds two resources the driver described, each call writes a local output slot, and the driver validates the device.
    unsafe {
        step(
            "cuDevResourceGenerateDesc",
            (driver.generate_description)(&raw mut description, resources.as_mut_ptr(), 2),
        )?;
        step(
            "cuGreenCtxCreate",
            (driver.green_create)(
                &raw mut green,
                description,
                physical,
                driver::CUgreenCtxCreate_flags::CU_GREEN_CTX_DEFAULT_STREAM.0,
            ),
        )?;
    }
    Ok(green)
}

/// Splits the real device's SMs into `count` equal partitions, as large as the GPU's partition steps allow.
///
/// # Safety
///
/// `physical` must be a device the driver returned.
unsafe fn partitions(
    driver: &real::Driver,
    physical: driver::CUdevice,
    count: usize,
) -> Result<Vec<driver::CUdevResource>, InstallError> {
    let mut whole = driver::CUdevResource::default();
    // SAFETY: `whole` is a local output slot, and the caller passes a valid device.
    step("cuDeviceGetDevResource", unsafe {
        (driver.device_resource)(
            physical,
            &raw mut whole,
            driver::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM,
        )
    })?;
    // SAFETY: an SM resource's union holds its SM fields.
    let sms = unsafe { whole.__bindgen_anon_1.sm.smCount };
    let wanted = c_uint::try_from(count).unwrap_or(c_uint::MAX).max(1);
    let flags =
        driver::CUdevSmResourceSplitByCount_flags::CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING
            .0;
    let mut available = 0;
    for minimum in (1..=sms / wanted).rev() {
        let mut groups = 0;
        // SAFETY: a null result asks only for the number of groups, written to the local `groups`.
        step("cuDevSmResourceSplitByCount", unsafe {
            (driver.split_by_count)(
                ptr::null_mut(),
                &raw mut groups,
                &raw const whole,
                ptr::null_mut(),
                flags,
                minimum,
            )
        })?;
        available = available.max(groups);
        if groups < wanted {
            continue;
        }

        let mut result = vec![driver::CUdevResource::default(); count];
        let mut made = wanted;
        // SAFETY: `result` holds `wanted` resources, and `made` tells the driver so.
        step("cuDevSmResourceSplitByCount", unsafe {
            (driver.split_by_count)(
                result.as_mut_ptr(),
                &raw mut made,
                &raw const whole,
                ptr::null_mut(),
                flags,
                minimum,
            )
        })?;
        if made == wanted {
            return Ok(result);
        }
    }
    Err(InstallError::Partitions {
        requested: count,
        available: available as usize,
    })
}

impl Gpu {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn device(&self, index: usize) -> Result<&VirtualDevice, driver::CUresult> {
        self.devices
            .get(index)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_DEVICE)
    }

    /// Returns the virtual device a context belongs to; the real primary context counts as device 0's.
    fn context_device(&self, context: usize) -> Result<usize, driver::CUresult> {
        if context == self.physical_primary {
            return Ok(0);
        }

        if let Some(device) = self
            .devices
            .iter()
            .position(|device| device.context == context)
        {
            return Ok(device);
        }
        self.state()
            .contexts
            .get(&context)
            .map(|owned| owned.device)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)
    }

    /// Returns the context current on this thread, or 0 if there is none.
    ///
    /// The real runtime makes the real primary context current on a thread that has none; that context runs on every SM, so device 0's context replaces it.
    pub(crate) fn current_context(&self) -> Result<usize, driver::CUresult> {
        let mut context = ptr::null_mut();
        // SAFETY: `context` is a local output slot.
        check(unsafe { (self.driver.context_current)(&raw mut context) })?;
        if context.addr() == self.physical_primary {
            let replacement = self.devices[0].context;
            self.set_current_context(replacement)?;
            return Ok(replacement);
        }
        Ok(context.addr())
    }

    pub(crate) fn set_current_context(&self, context: usize) -> Status {
        // SAFETY: the context is one the driver created, or null.
        check(unsafe { (self.driver.context_set_current)(handle(context)) })
    }

    /// Returns the device of the context current on this thread, as the driver sees it.
    fn current_device(&self) -> Result<usize, driver::CUresult> {
        match self.current_context()? {
            0 => Err(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT),
            context => self.context_device(context),
        }
    }

    /// Returns the current device as the runtime sees it, making device 0 current if no context is.
    fn runtime_device(&self) -> Result<usize, driver::CUresult> {
        if self.current_context()? == 0 {
            self.set_current_context(self.devices[0].context)?;
        }
        self.current_device()
    }

    /// Allocates `bytes` of zeroed mapped pinned host memory and returns its host and device addresses; call with a context current.
    fn allocate_mapped(&self, bytes: usize) -> Result<(usize, u64), driver::CUresult> {
        let mut host: *mut c_void = ptr::null_mut();
        // SAFETY: `host` is a local output slot.
        check(unsafe {
            (self.driver.host_allocate)(
                &raw mut host,
                bytes as u64,
                driver::CU_MEMHOSTALLOC_DEVICEMAP | driver::CU_MEMHOSTALLOC_PORTABLE,
            )
        })?;
        // SAFETY: the allocation holds `bytes` bytes, and nothing reads it before this returns.
        unsafe { ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
        let mut device = 0;
        // SAFETY: `host` was just allocated as mapped memory, and `device` is a local output slot.
        let mapped = check(unsafe { (self.driver.host_device_pointer)(&raw mut device, host, 0) });
        if let Err(status) = mapped {
            // SAFETY: the memory was allocated above, and nothing else holds it.
            unsafe { (self.driver.host_free)(host) };
            return Err(status);
        }
        Ok((host.expose_provenance(), device))
    }

    /// Runs `body` with `context` current, then makes the previous context current again.
    fn with_context<T>(
        &self,
        context: usize,
        body: impl FnOnce() -> Result<T, driver::CUresult>,
    ) -> Result<T, driver::CUresult> {
        // SAFETY: the context is one the driver created.
        check(unsafe { (self.driver.context_push)(handle(context)) })?;
        let result = body();
        let mut popped = ptr::null_mut();
        // SAFETY: `popped` is a local output slot; the push above made a context current to pop.
        let status = check(unsafe { (self.driver.context_pop)(&raw mut popped) });
        let value = result?;
        status.map(|()| value)
    }

    /// Returns the context a stream belongs to; the default stream handles name `device`'s context.
    fn stream_context(
        &self,
        stream: driver::CUstream,
        device: usize,
    ) -> Result<usize, driver::CUresult> {
        if is_default_stream(stream) {
            return Ok(self.device(device)?.context);
        }

        let mut context = ptr::null_mut();
        // SAFETY: `context` is a local output slot; the driver validates the stream.
        check(unsafe { (self.driver.stream_context)(stream, &raw mut context) })?;
        if context.addr() == self.physical_primary {
            return Ok(self.devices[0].context);
        }
        Ok(context.addr())
    }

    /// Returns the virtual device a stream runs on.
    fn stream_device(&self, stream: driver::CUstream) -> Result<usize, driver::CUresult> {
        if is_default_stream(stream) {
            return self.runtime_device();
        }

        let context = self.stream_context(stream, 0)?;
        self.context_device(context)
    }

    /// Returns an attribute of a virtual device: the real device's, except for its SM count and PCI slot.
    fn attribute(
        &self,
        attribute: driver::CUdevice_attribute,
        device: usize,
    ) -> Result<c_int, driver::CUresult> {
        let virtual_device = self.device(device)?;
        Ok(match attribute {
            driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
                virtual_device.sms
            }
            driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID => self.pci_slot(device),
            _ => {
                let mut value = 0;
                // SAFETY: `value` is a local output slot, and the device is the real one.
                check(unsafe {
                    (self.driver.device_attribute)(&raw mut value, attribute, self.physical)
                })?;
                value
            }
        })
    }

    /// Returns whether `device` reaches `peer`'s memory: within a node and not itself.
    fn can_access_peer(&self, device: usize, peer: usize) -> Result<bool, driver::CUresult> {
        self.device(device)?;
        self.device(peer)?;
        Ok(device != peer && self.options.topology.are_peers(device, peer))
    }

    fn peer_attribute(
        &self,
        attribute: driver::CUdevice_P2PAttribute,
        source: usize,
        destination: usize,
    ) -> Result<c_int, driver::CUresult> {
        let can_access = self.can_access_peer(source, destination)?;
        Ok(match attribute {
            driver::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED
            | driver::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED
            | driver::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED => {
                c_int::from(can_access)
            }
            _ => 0,
        })
    }

    /// Records a real allocation made outside [`Gpu::allocate`], freeing it if it does not fit `device`'s budget.
    fn adopt(&self, device: usize, address: u64, bytes: u64, release: impl FnOnce()) -> Status {
        if let Err(status) = self.charge(device, bytes) {
            release();
            return Err(status);
        }

        self.state().allocations.insert(address, (device, bytes));
        Ok(())
    }

    /// Returns `device`'s free and total bytes: its budget less what the providers allocated on it.
    fn memory(&self, device: usize) -> Result<(u64, u64), driver::CUresult> {
        let total = self.device(device)?.bytes;
        let used = self.state().used[device];
        Ok((total.saturating_sub(used), total))
    }

    /// Returns the virtual device of the allocation that holds `address`, or the runtime's current device for other addresses.
    fn reported_device(&self, address: u64) -> Result<usize, driver::CUresult> {
        self.pointer_device(address)
            .map_or_else(|| self.runtime_device(), Ok)
    }

    /// Counts `bytes` against `device`'s budget, or fails if they do not fit.
    fn charge(&self, device: usize, bytes: u64) -> Status {
        let budget = self.device(device)?.bytes;
        let mut state = self.state();
        let used = state.used[device]
            .checked_add(bytes)
            .filter(|used| *used <= budget)
            .ok_or(driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        state.used[device] = used;
        drop(state);
        Ok(())
    }

    /// Forgets physical memory from `cuMemCreate` and refunds its bytes to its device.
    fn forget_physical(&self, physical: u64) {
        let mut state = self.state();
        if let Some((device, bytes)) = state.physical.remove(&physical) {
            state.used[device] = state.used[device].saturating_sub(bytes);
        }
    }

    fn refund(&self, device: usize, bytes: u64) {
        let mut state = self.state();
        state.used[device] = state.used[device].saturating_sub(bytes);
    }

    /// Charges `bytes` to `device`, runs the real allocation, and records it, or refunds the bytes if it fails.
    fn allocate(
        &self,
        device: usize,
        bytes: u64,
        allocation: impl FnOnce() -> Result<u64, driver::CUresult>,
    ) -> Result<u64, driver::CUresult> {
        self.charge(device, bytes)?;
        match allocation() {
            Ok(address) => {
                self.state().allocations.insert(address, (device, bytes));
                Ok(address)
            }
            Err(status) => {
                self.refund(device, bytes);
                Err(status)
            }
        }
    }

    /// Forgets the allocation at `address` and refunds its bytes; unknown addresses are left to the real driver.
    fn forget(&self, address: u64) {
        let mut state = self.state();
        if let Some((device, bytes)) = state.allocations.remove(&address) {
            state.used[device] = state.used[device].saturating_sub(bytes);
        }
    }

    /// Returns the virtual device of the allocation that holds `address`.
    fn pointer_device(&self, address: u64) -> Option<usize> {
        self.state()
            .allocations
            .range(..=address)
            .next_back()
            .filter(|(start, (_, bytes))| address - **start < (*bytes).max(1))
            .map(|(_, (device, _))| *device)
    }

    /// Returns `location` with a virtual device ordinal replaced by the real one.
    fn physical_location(
        &self,
        location: driver::CUmemLocation,
    ) -> Result<driver::CUmemLocation, driver::CUresult> {
        if location.type_ != driver::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE {
            return Ok(location);
        }

        // SAFETY: a device location's union holds its ordinal.
        let device = machine::index(unsafe { location.__bindgen_anon_1.id })?;
        self.device(device)?;
        let mut physical = location;
        physical.__bindgen_anon_1.id = self.physical;
        Ok(physical)
    }

    /// Maps access descriptors to the real device, merging those of virtual devices into one with the widest access.
    pub(crate) fn physical_access(
        &self,
        descriptors: &[driver::CUmemAccessDesc],
    ) -> Result<Vec<driver::CUmemAccessDesc>, driver::CUresult> {
        let mut merged: Vec<driver::CUmemAccessDesc> = Vec::with_capacity(descriptors.len());
        for descriptor in descriptors {
            let location = self.physical_location(descriptor.location)?;
            let existing = merged.iter_mut().find(|other| {
                other.location.type_ == location.type_
                    // SAFETY: both unions hold an ordinal or a NUMA identifier, which share the same storage.
                    && unsafe { other.location.__bindgen_anon_1.id == location.__bindgen_anon_1.id }
            });
            match existing {
                Some(other) => {
                    if descriptor.flags
                        == driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                        || other.flags == driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE
                    {
                        other.flags = descriptor.flags;
                    }
                }
                None => merged.push(driver::CUmemAccessDesc {
                    location,
                    flags: descriptor.flags,
                }),
            }
        }
        Ok(merged)
    }

    /// Records the first asynchronous failure on `device`.
    fn fail(&self, device: usize, message: String) {
        let mut state = self.state();
        if let Some(slot) = state.failures.get_mut(device) {
            slot.get_or_insert(message);
        }
    }

    fn name(&self, device: usize) -> String {
        format!("{} (virtual {device})", self.identity.name)
    }

    fn uuid(&self, device: usize) -> driver::CUuuid {
        let mut bytes = self.identity.uuid;
        bytes[15] ^= c_char::from_ne_bytes([u8::try_from(device).unwrap_or(u8::MAX)]);
        driver::CUuuid { bytes }
    }

    /// Returns the PCI slot number of virtual device `device`, beside the real device's.
    fn pci_slot(&self, device: usize) -> c_int {
        self.identity.slot + c_int::try_from(device).unwrap_or(0)
    }

    fn pci_bus_id(&self, device: usize) -> String {
        format!(
            "{:08x}:{:02x}:{:02x}.0",
            self.identity.domain,
            self.identity.bus,
            self.pci_slot(device)
        )
    }

    /// Returns the virtual device a PCI bus identifier names, in any of CUDA's accepted forms.
    pub(crate) fn device_by_pci_bus_id(&self, id: &str) -> Result<usize, driver::CUresult> {
        let parse = |part: &str| c_int::from_str_radix(part, 16).ok();
        let fields: Vec<&str> = id.split([':', '.']).collect();
        let (domain, bus, slot) = match fields.as_slice() {
            [domain, bus, slot, _] => (parse(domain), parse(bus), parse(slot)),
            [bus, slot, _] | [bus, slot] => (Some(0), parse(bus), parse(slot)),
            _ => (None, None, None),
        };
        (0..self.devices.len())
            .find(|device| {
                domain == Some(self.identity.domain)
                    && bus == Some(self.identity.bus)
                    && slot == Some(self.pci_slot(*device))
            })
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_DEVICE)
    }

    /// Enables `accessor`'s access to `owner`'s memory, which succeeds once for devices in one node.
    fn enable_peer_access(&self, accessor: usize, owner: usize) -> Status {
        self.check_peers(accessor, owner)?;
        if self.state().peers.insert((accessor, owner)) {
            Ok(())
        } else {
            Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
        }
    }

    fn disable_peer_access(&self, accessor: usize, owner: usize) -> Status {
        self.check_peers(accessor, owner)?;
        if self.state().peers.remove(&(accessor, owner)) {
            Ok(())
        } else {
            Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED)
        }
    }

    /// Fails unless `accessor` and `owner` are distinct devices in one node.
    fn check_peers(&self, accessor: usize, owner: usize) -> Status {
        self.device(accessor)?;
        self.device(owner)?;
        if accessor == owner {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_DEVICE);
        }

        if !self.options.topology.are_peers(accessor, owner) {
            return Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED);
        }
        Ok(())
    }

    /// Waits for all work of `device`'s primary context, as `cudaDeviceSynchronize` does.
    fn synchronize_device(&self, device: usize) -> Status {
        let context = self.device(device)?.context;
        self.with_context(context, || {
            // SAFETY: the driver synchronizes the context pushed for the call.
            check(unsafe { (self.driver.context_synchronize)() })
        })
    }
}

/// Writes `text` into a caller's buffer of `len` bytes, truncated and nul-terminated as CUDA does.
///
/// # Safety
///
/// `buffer` must be null or valid for writes of `len` bytes.
unsafe fn write_text(buffer: *mut c_char, len: c_int, text: &str) -> Status {
    let capacity = usize::try_from(len).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if buffer.is_null() || capacity == 0 {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    let written = text.len().min(capacity - 1);
    // SAFETY: the caller guarantees `len` writable bytes, and `written + 1` fits in them.
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr().cast(), buffer, written);
        buffer.add(written).write(0);
    }
    Ok(())
}
