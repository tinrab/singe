use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void},
    iter, ptr, slice,
};

use singe_cuda_sys::driver;
use singe_ptx::emulator::{Kernel, KernelArg, LaunchConfig, ParsedModule, SubmitError, target};

#[cfg(feature = "c-library")]
use crate::{fatbinary, library};
use crate::{
    link,
    machine::{
        Physical, Status, current_context, index, is_default_stream, machine, pop_context,
        provide_symbols, push_context, set_current_context, size, status, store, submit_status,
    },
    memory::HostKind,
    runtime_api,
};

/// Granularity of physical memory and reserved ranges, as on current GPUs.
pub(crate) const GRANULARITY: u64 = 1 << 21;

/// The CUDA version the emulated driver and runtime report, 13.4.
pub(crate) const VERSION: c_int = 13040;

pub(crate) const MAX_SHARED_BYTES: c_int = 49_152;

pub(crate) const MAX_THREADS_PER_BLOCK: c_int = target::MAX_BLOCK_THREADS.cast_signed();

const REGISTERS_PER_THREAD: c_int = 32;

const PTX_VERSION: c_int = 80;

const BINARY_VERSION: c_int = 90;

const WARP_THREADS: c_int = (target::WARP_SIZE as u32).cast_signed();

const L2_CACHE_BYTES: c_int = 1 << 20;

const PERSISTING_L2_CACHE_BYTES: c_int = 3 << 18;

const ACCESS_POLICY_WINDOW_BYTES: c_int = 128 << 20;

pub(crate) fn provide(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cuInit => init,
        cuDriverGetVersion => driver_version,
        cuDeviceGet => device_get,
        cuDeviceGetCount => device_count,
        cuDeviceGetName => device_name,
        cuDeviceGetAttribute => device_attribute,
        cuDeviceTotalMem_v2 => device_total_memory,
        cuDeviceCanAccessPeer => can_access_peer,
        cuDevicePrimaryCtxRetain => primary_retain,
        cuDevicePrimaryCtxRelease_v2 => primary_release,
        cuCtxGetCurrent => context_current,
        cuCtxSetCurrent => context_set_current,
        cuCtxPushCurrent_v2 => context_push,
        cuCtxPopCurrent_v2 => context_pop,
        cuCtxGetDevice => context_device,
        cuCtxCreate_v4 => context_create,
        cuCtxDestroy_v2 => context_destroy,
        cuCtxSynchronize => context_synchronize,
        cuCtxEnablePeerAccess => enable_peer_access,
        cuCtxDisablePeerAccess => disable_peer_access,
        cuModuleLoadData => module_load,
        cuModuleLoadDataEx => module_load_with_options,
        cuLinkCreate_v2 => link::create,
        cuLinkAddData_v2 => link::add_data,
        cuLinkComplete => link::complete,
        cuLinkDestroy => link::destroy,
        cuModuleGetFunction => module_function,
        cuModuleUnload => module_unload,
        cuModuleGetGlobal_v2 => module_global,
        cuOccupancyMaxActiveBlocksPerMultiprocessor => max_active_blocks,
        cuOccupancyMaxPotentialBlockSize => max_potential_block_size,
        cuFuncGetAttribute => function_get_attribute,
        cuFuncSetAttribute => function_set_attribute,
        cuFuncGetParamCount => function_parameter_count,
        cuFuncGetParamInfo => function_parameter_info,
        cuLaunchKernel => launch_kernel,
        cuLaunchKernelEx => launch_with_config,
        cuStreamSynchronize => stream_synchronize,
        cuMemAlloc_v2 => memory_allocate,
        cuMemFree_v2 => memory_free,
        cuMemAllocManaged => memory_allocate_managed,
        cuMemAllocHost_v2 => memory_allocate_host,
        cuMemHostAlloc => memory_host_allocate,
        cuMemFreeHost => memory_free_host,
        cuMemHostGetDevicePointer_v2 => memory_host_device_pointer,
        cuMemcpy => memory_copy,
        cuMemcpyAsync => memory_copy_async,
        cuMemcpyHtoD_v2 => copy_to_device,
        cuMemcpyDtoH_v2 => copy_to_host,
        cuMemGetAllocationGranularity => allocation_granularity,
        cuMemCreate => physical_create,
        cuMemGetAllocationPropertiesFromHandle => physical_properties,
        cuMemRelease => physical_release,
        cuMemAddressReserve => address_reserve,
        cuMemAddressFree => address_free,
        cuMemMap => map,
        cuMemUnmap => unmap,
        cuMemSetAccess => set_access,
        cuMemGetAccess => get_access,
        cuGetErrorString => error_string,
        cuGetErrorName => error_name,
    )
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuInit"))]
unsafe extern "C" fn init(_flags: c_uint) -> driver::CUresult {
    status(|| machine().map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDriverGetVersion"))]
unsafe extern "C" fn driver_version(version: *mut c_int) -> driver::CUresult {
    // SAFETY: `version` is the caller's output slot.
    status(|| unsafe { store(version, VERSION) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceGet"))]
unsafe extern "C" fn device_get(device: *mut driver::CUdevice, ordinal: c_int) -> driver::CUresult {
    status(|| {
        machine()?.device(index(ordinal)?)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, ordinal) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceCanAccessPeer"))]
unsafe extern "C" fn can_access_peer(
    result: *mut c_int,
    device: driver::CUdevice,
    peer: driver::CUdevice,
) -> driver::CUresult {
    // SAFETY: the caller passes an output slot, as `cudaDeviceCanAccessPeer` takes.
    unsafe { runtime_api::can_access_peer(result, device, peer) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceGetCount"))]
unsafe extern "C" fn device_count(count: *mut c_int) -> driver::CUresult {
    status(|| {
        let value = c_int::try_from(machine()?.devices.len())
            .map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, value) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceGetName"))]
unsafe extern "C" fn device_name(
    name: *mut c_char,
    len: c_int,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        machine()?.device(index(device)?)?;
        let text = name_of(device);
        let capacity =
            usize::try_from(len).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if name.is_null() || capacity == 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let written = text.len().min(capacity - 1);
        // SAFETY: `name` is the caller's buffer of `len` bytes, and `written + 1` fits in it.
        unsafe {
            ptr::copy_nonoverlapping(text.as_ptr().cast(), name, written);
            name.add(written).write(0);
        }
        Ok(())
    })
}

pub(crate) fn name_of(device: driver::CUdevice) -> String {
    format!("Singe emulated device {device}")
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceGetAttribute"))]
unsafe extern "C" fn device_attribute(
    value: *mut c_int,
    attribute: driver::CUdevice_attribute,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let result = attribute_value(attribute, device)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

pub(crate) fn attribute_value(
    attribute: driver::CUdevice_attribute,
    device: driver::CUdevice,
) -> Result<c_int, driver::CUresult> {
    machine()?.device(index(device)?)?;
    Ok(match attribute {
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR => {
            MAX_THREADS_PER_BLOCK
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X => {
            target::MAX_BLOCK_DIMENSIONS[0].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => {
            target::MAX_BLOCK_DIMENSIONS[1].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => {
            target::MAX_BLOCK_DIMENSIONS[2].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => {
            target::MAX_GRID_DIMENSIONS[0].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => {
            target::MAX_GRID_DIMENSIONS[1].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => {
            target::MAX_GRID_DIMENSIONS[2].cast_signed()
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => {
            MAX_SHARED_BYTES
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR => {
            65_536
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE => WARP_THREADS,
        // The emulated device has one multiprocessor, so it reports a small L2 to keep programs that size buffers by it small.
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => L2_CACHE_BYTES,
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE => {
            PERSISTING_L2_CACHE_BYTES
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE => {
            ACCESS_POLICY_WINDOW_BYTES
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR => {
            c_int::try_from(target::MAX_RESIDENT_CTAS).expect("the resident CTA bound fits a C int")
        }
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED
        | driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH => 1,
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => 9,
        driver::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID => device,
        _ => 0,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuDeviceTotalMem_v2"))]
unsafe extern "C" fn device_total_memory(
    bytes: *mut driver::size_t,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        machine.device(index(device)?)?;
        // SAFETY: `bytes` is the caller's output slot.
        unsafe {
            store(
                bytes,
                machine.options.device_storage_bytes as driver::size_t,
            )
        }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuDevicePrimaryCtxRetain")
)]
unsafe extern "C" fn primary_retain(
    context: *mut driver::CUcontext,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let device = index(device)?;
        let handle = machine.primary_context(device)?;
        machine.state().primary_references[device] += 1;
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuDevicePrimaryCtxRelease_v2")
)]
unsafe extern "C" fn primary_release(device: driver::CUdevice) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let device = index(device)?;
        machine.device(device)?;
        let mut state = machine.state();
        let references = &mut state.primary_references[device];
        *references = references
            .checked_sub(1)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxGetCurrent"))]
unsafe extern "C" fn context_current(context: *mut driver::CUcontext) -> driver::CUresult {
    // SAFETY: `context` is the caller's output slot.
    status(|| unsafe { store(context, ptr::without_provenance_mut(current_context())) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxSetCurrent"))]
unsafe extern "C" fn context_set_current(context: driver::CUcontext) -> driver::CUresult {
    status(|| {
        if !context.is_null() {
            machine()?.context_device(context.addr())?;
        }

        set_current_context(context.addr());
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxPushCurrent_v2"))]
unsafe extern "C" fn context_push(context: driver::CUcontext) -> driver::CUresult {
    status(|| {
        if context.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }

        machine()?.context_device(context.addr())?;
        push_context(context.addr());
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxPopCurrent_v2"))]
unsafe extern "C" fn context_pop(context: *mut driver::CUcontext) -> driver::CUresult {
    status(|| {
        if current_context() == 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }

        let popped = pop_context();
        if context.is_null() {
            return Ok(());
        }

        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, ptr::without_provenance_mut(popped)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxGetDevice"))]
unsafe extern "C" fn context_device(device: *mut driver::CUdevice) -> driver::CUresult {
    status(|| {
        let current = machine()?.current_device()?;
        let current = driver::CUdevice::try_from(current)
            .map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, current) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxCreate_v4"))]
unsafe extern "C" fn context_create(
    context: *mut driver::CUcontext,
    _parameters: *mut driver::CUctxCreateParams,
    _flags: c_uint,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let device = index(device)?;
        machine.device(device)?;
        let handle = {
            let mut state = machine.state();
            let handle = state.handle();
            state.contexts.insert(handle, device);
            handle
        };
        push_context(handle);
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxDestroy_v2"))]
unsafe extern "C" fn context_destroy(context: driver::CUcontext) -> driver::CUresult {
    status(|| {
        machine()?
            .state()
            .contexts
            .remove(&context.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        if current_context() == context.addr() {
            pop_context();
        }
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxSynchronize"))]
unsafe extern "C" fn context_synchronize() -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        machine.synchronize_device(machine.current_device()?)
    })
}

pub(crate) fn peer_access(accessor: usize, owner: usize, enable: bool) -> Status {
    let machine = machine()?;
    let (accessor_device, owner_device) = (machine.device(accessor)?, machine.device(owner)?);
    if accessor == owner {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_DEVICE);
    }

    if !machine.options.topology.are_peers(accessor, owner) {
        return Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED);
    }

    let enabled = machine.state().peers.contains(&(accessor, owner));
    match (enable, enabled) {
        (true, true) => Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED),
        (false, false) => Err(driver::CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED),
        (true, false) => {
            machine.wait(accessor_device.enable_peer_access(owner_device))?;
            machine.state().peers.insert((accessor, owner));
            Ok(())
        }
        (false, true) => {
            machine.wait(accessor_device.disable_peer_access(owner_device))?;
            machine.state().peers.remove(&(accessor, owner));
            Ok(())
        }
    }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxEnablePeerAccess"))]
unsafe extern "C" fn enable_peer_access(
    peer: driver::CUcontext,
    _flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        peer_access(
            machine.current_device()?,
            machine.context_device(peer.addr())?,
            true,
        )
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuCtxDisablePeerAccess"))]
unsafe extern "C" fn disable_peer_access(peer: driver::CUcontext) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        peer_access(
            machine.current_device()?,
            machine.context_device(peer.addr())?,
            false,
        )
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuModuleLoadData"))]
unsafe extern "C" fn module_load(
    module: *mut driver::CUmodule,
    image: *const c_void,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if image.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: the caller passes a module image, PTX text or a fatbin.
        let text = unsafe { module_text(image) }?;
        let parsed = ParsedModule::parse(&text).map_err(|error| {
            #[cfg(feature = "c-library")]
            library::report(&format!("the module's PTX does not parse: {error}"));
            #[cfg(not(feature = "c-library"))]
            let _ = error;
            driver::CUresult::CUDA_ERROR_INVALID_PTX
        })?;
        let device = machine.current_device()?;
        let loaded = machine
            .device(device)?
            .load(parsed)
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_PTX)?
            .wait()
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        let handle = {
            let mut state = machine.state();
            let handle = state.handle();
            state.modules.insert(handle, loaded);
            handle
        };
        // SAFETY: `module` is the caller's output slot.
        unsafe { store(module, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg(feature = "c-library")]
pub(crate) unsafe fn module_text(image: *const c_void) -> Result<String, driver::CUresult> {
    if fatbinary::is_blob(image.cast()) {
        // SAFETY: the image starts with a fatbin blob's magic, so it is one.
        return unsafe { fatbinary::blob_ptx(image.cast()) }?
            .ok_or(driver::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU);
    }

    // SAFETY: an image that is not a fatbin is PTX text.
    unsafe { ptx_text(image) }
}

#[cfg(not(feature = "c-library"))]
pub(crate) unsafe fn module_text(image: *const c_void) -> Result<String, driver::CUresult> {
    // SAFETY: Rust users load PTX text.
    unsafe { ptx_text(image) }
}

unsafe fn ptx_text(image: *const c_void) -> Result<String, driver::CUresult> {
    // SAFETY: CUDA takes PTX images as nul-terminated text, which singe-cuda appends.
    unsafe { CStr::from_ptr(image.cast()) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuModuleLoadDataEx"))]
unsafe extern "C" fn module_load_with_options(
    module: *mut driver::CUmodule,
    image: *const c_void,
    _count: c_uint,
    _options: *mut driver::CUjit_option,
    _values: *mut *mut c_void,
) -> driver::CUresult {
    // SAFETY: the caller's arguments meet `cuModuleLoadData`'s requirements, and JIT options have no effect on the emulator.
    unsafe { module_load(module, image) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuModuleGetFunction"))]
unsafe extern "C" fn module_function(
    function: *mut driver::CUfunction,
    module: driver::CUmodule,
    name: *const c_char,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if name.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: the caller passes a nul-terminated kernel name.
        let name = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| driver::CUresult::CUDA_ERROR_NOT_FOUND)?;
        let loaded = machine
            .state()
            .modules
            .get(&module.addr())
            .cloned()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let kernel = loaded
            .kernel(name)
            .map_err(|_| driver::CUresult::CUDA_ERROR_NOT_FOUND)?;
        let handle = {
            let mut state = machine.state();
            let handle = state.handle();
            state.functions.insert(handle, (module.addr(), kernel));
            handle
        };
        // SAFETY: `function` is the caller's output slot.
        unsafe { store(function, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuModuleUnload"))]
unsafe extern "C" fn module_unload(module: driver::CUmodule) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let mut state = machine.state();
        state
            .modules
            .remove(&module.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        state
            .functions
            .retain(|_, (owner, _)| *owner != module.addr());
        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuModuleGetGlobal_v2"))]
unsafe extern "C" fn module_global(
    address: *mut driver::CUdeviceptr,
    bytes: *mut driver::size_t,
    module: driver::CUmodule,
    name: *const c_char,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if name.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: the caller passes a nul-terminated variable name.
        let name = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| driver::CUresult::CUDA_ERROR_NOT_FOUND)?;
        let loaded = machine
            .state()
            .modules
            .get(&module.addr())
            .cloned()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let (found, len) = machine.module_global(&loaded, name)?;
        // CUDA lets either output be null.
        if !address.is_null() {
            // SAFETY: `address` is the caller's output slot.
            unsafe { store(address, found)? };
        }

        if !bytes.is_null() {
            // SAFETY: `bytes` is the caller's output slot.
            unsafe { store(bytes, len)? };
        }
        Ok(())
    })
}

fn kernel(function: driver::CUfunction) -> Result<Kernel, driver::CUresult> {
    machine()?
        .state()
        .functions
        .get(&function.addr())
        .map(|(_, kernel)| kernel.clone())
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)
}

pub(crate) fn resident_blocks(
    kernel: &Kernel,
    block_size: c_int,
    dynamic_shared_bytes: driver::size_t,
) -> Result<c_int, driver::CUresult> {
    let threads = u32::try_from(block_size)
        .ok()
        .filter(|threads| *threads > 0)
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let ctas =
        u32::try_from(target::MAX_RESIDENT_CTAS).expect("the resident CTA bound fits a grid");
    let config = LaunchConfig::create([ctas, 1, 1], [threads, 1, 1], size(dynamic_shared_bytes)?)
        .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let fitting = match kernel.get_resident_ctas(config) {
        Ok(fitting) => fitting,
        Err(SubmitError::ExecutionStateLimit) => 0,
        Err(_) => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
    };
    Ok((MAX_THREADS_PER_BLOCK / block_size)
        .min(c_int::try_from(fitting).expect("the resident CTA count fits a C int")))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuOccupancyMaxActiveBlocksPerMultiprocessor")
)]
unsafe extern "C" fn max_active_blocks(
    blocks: *mut c_int,
    function: driver::CUfunction,
    block_size: c_int,
    dynamic_shared_bytes: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let resident = resident_blocks(&kernel(function)?, block_size, dynamic_shared_bytes)?;
        // SAFETY: `blocks` is the caller's output slot.
        unsafe { store(blocks, resident) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuOccupancyMaxPotentialBlockSize")
)]
unsafe extern "C" fn max_potential_block_size(
    grid_size: *mut c_int,
    block_size: *mut c_int,
    function: driver::CUfunction,
    shared_bytes_of: driver::CUoccupancyB2DSize,
    dynamic_shared_bytes: driver::size_t,
    block_size_limit: c_int,
) -> driver::CUresult {
    status(|| {
        let kernel = kernel(function)?;
        let limit = if block_size_limit <= 0 {
            MAX_THREADS_PER_BLOCK
        } else {
            block_size_limit.min(MAX_THREADS_PER_BLOCK)
        };
        // As CUDA does, try each whole number of warps from the limit down and keep the first block size with the most resident threads.
        let candidates = (1..=limit / WARP_THREADS)
            .rev()
            .map(|warps| warps * WARP_THREADS);
        let mut best = (0, 0, 0);
        for threads in iter::once(limit)
            .filter(|limit| *limit < WARP_THREADS)
            .chain(candidates)
        {
            // SAFETY: the caller passes a function that maps a block size to its dynamic shared memory.
            let shared = shared_bytes_of.map_or(dynamic_shared_bytes, |shared_bytes_of| unsafe {
                shared_bytes_of(threads)
            });
            let blocks = resident_blocks(&kernel, threads, shared)?;
            if blocks * threads > best.0 {
                best = (blocks * threads, threads, blocks);
            }
        }

        let (_, threads, blocks) = best;
        // SAFETY: `grid_size` is the caller's output slot.
        unsafe { store(grid_size, blocks) }?;
        // SAFETY: `block_size` is the caller's output slot.
        unsafe { store(block_size, threads) }
    })
}

pub(crate) fn function_attribute(
    key: usize,
    kernel: &Kernel,
    attribute: driver::CUfunction_attribute,
) -> Result<c_int, driver::CUresult> {
    if let Some(&value) = machine()?
        .state()
        .function_attributes
        .get(&(key, attribute))
    {
        return Ok(value);
    }

    let compiled = kernel.compiled();
    let bytes =
        |count: u64| c_int::try_from(count).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    Ok(match attribute {
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK => {
            let requirements = compiled.launch_requirements();
            let limit = requirements.required_block().map_or_else(
                || requirements.maximum_threads().unwrap_or(u64::MAX),
                |block| block.into_iter().map(u64::from).product(),
            );
            c_int::try_from(limit).map_or(MAX_THREADS_PER_BLOCK, |limit| {
                limit.min(MAX_THREADS_PER_BLOCK)
            })
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES => {
            bytes(compiled.static_shared_bytes())?
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES => {
            bytes(compiled.const_bytes())?
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES => {
            bytes(compiled.local_bytes())?
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS => REGISTERS_PER_THREAD,
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PTX_VERSION => PTX_VERSION,
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_BINARY_VERSION => BINARY_VERSION,
        // As in CUDA, dynamic shared memory past 48 KiB needs an opt-in, and the emulated device has no more.
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
            (MAX_SHARED_BYTES - bytes(compiled.static_shared_bytes())?).max(0)
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => -1,
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_CACHE_MODE_CA
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE => 0,
        _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
    })
}

pub(crate) fn set_function_attribute(
    key: usize,
    kernel: &Kernel,
    attribute: driver::CUfunction_attribute,
    value: c_int,
) -> Status {
    let is_valid = match attribute {
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
            let static_bytes = c_int::try_from(kernel.compiled().static_shared_bytes())
                .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
            value >= 0 && value.saturating_add(static_bytes) <= MAX_SHARED_BYTES
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => {
            (-1..=100).contains(&value)
        }
        driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        | driver::CUfunction_attribute::CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE => {
            value >= 0
        }
        _ => false,
    };
    if !is_valid {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    machine()?
        .state()
        .function_attributes
        .insert((key, attribute), value);
    Ok(())
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuFuncGetAttribute"))]
unsafe extern "C" fn function_get_attribute(
    value: *mut c_int,
    attribute: driver::CUfunction_attribute,
    function: driver::CUfunction,
) -> driver::CUresult {
    status(|| {
        let found = function_attribute(function.addr(), &kernel(function)?, attribute)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, found) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuFuncSetAttribute"))]
unsafe extern "C" fn function_set_attribute(
    function: driver::CUfunction,
    attribute: driver::CUfunction_attribute,
    value: c_int,
) -> driver::CUresult {
    status(|| set_function_attribute(function.addr(), &kernel(function)?, attribute, value))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuFuncGetParamCount"))]
unsafe extern "C" fn function_parameter_count(
    function: driver::CUfunction,
    count: *mut driver::size_t,
) -> driver::CUresult {
    status(|| {
        let kernel = kernel(function)?;
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, kernel.parameters().len() as driver::size_t) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuFuncGetParamInfo"))]
unsafe extern "C" fn function_parameter_info(
    function: driver::CUfunction,
    parameter: driver::size_t,
    offset: *mut driver::size_t,
    bytes: *mut driver::size_t,
) -> driver::CUresult {
    status(|| {
        let kernel = kernel(function)?;
        let layout = kernel
            .parameters()
            .get(size(parameter)?)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `offset` and `bytes` are the caller's output slots.
        unsafe {
            store(offset, layout.byte_offset())?;
            store(bytes, layout.storage().byte_len())
        }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLaunchKernel"))]
unsafe extern "C" fn launch_kernel(
    function: driver::CUfunction,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_bytes: c_uint,
    stream: driver::CUstream,
    arguments: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> driver::CUresult {
    status(|| {
        if !extra.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }

        // SAFETY: the caller passes one argument pointer per kernel parameter.
        unsafe {
            launch(
                &kernel(function)?,
                Launch {
                    grid: [grid_x, grid_y, grid_z],
                    block: [block_x, block_y, block_z],
                    shared_bytes,
                    stream,
                    cooperative: false,
                },
                arguments,
            )
        }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLaunchKernelEx"))]
unsafe extern "C" fn launch_with_config(
    config: *const driver::CUlaunchConfig,
    function: driver::CUfunction,
    arguments: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> driver::CUresult {
    status(|| {
        // SAFETY: the caller passes a valid launch configuration.
        let config =
            unsafe { config.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if !extra.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }

        // SAFETY: the caller passes `numAttrs` attributes at `attrs`.
        let cooperative = unsafe { is_cooperative(config.attrs, config.numAttrs) }?;
        // SAFETY: the caller passes one argument pointer per kernel parameter.
        unsafe {
            launch(
                &kernel(function)?,
                Launch {
                    grid: [config.gridDimX, config.gridDimY, config.gridDimZ],
                    block: [config.blockDimX, config.blockDimY, config.blockDimZ],
                    shared_bytes: config.sharedMemBytes,
                    stream: config.hStream,
                    cooperative,
                },
                arguments,
            )
        }
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Launch {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) shared_bytes: c_uint,
    pub(crate) stream: driver::CUstream,
    pub(crate) cooperative: bool,
}

pub(crate) unsafe fn is_cooperative(
    attributes: *const driver::CUlaunchAttribute,
    count: c_uint,
) -> Result<bool, driver::CUresult> {
    if count == 0 {
        return Ok(false);
    }

    if attributes.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    // SAFETY: the caller passes `count` attributes at `attributes`.
    let attributes = unsafe { slice::from_raw_parts(attributes, count as usize) };
    let mut cooperative = false;
    for attribute in attributes {
        match attribute.id {
            driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_COOPERATIVE => {
                // SAFETY: the identifier selects the `cooperative` field.
                cooperative = unsafe { attribute.value.cooperative } != 0;
            }
            driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
                // SAFETY: the identifier selects the `clusterDim` field.
                let cluster = unsafe { attribute.value.clusterDim };
                if cluster.x > 1 || cluster.y > 1 || cluster.z > 1 {
                    return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
                }
            }
            // These attributes tune scheduling, caching, or priority, which change no result the emulator computes.
            driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_IGNORE
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PRIORITY
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING
            | driver::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE => {}
            _ => return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED),
        }
    }
    Ok(cooperative)
}

pub(crate) unsafe fn launch(
    kernel: &Kernel,
    launch: Launch,
    arguments: *mut *mut c_void,
) -> Status {
    let parameters = kernel.parameters();
    if !parameters.is_empty() && arguments.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    let mut values = Vec::with_capacity(parameters.len());
    for (position, parameter) in parameters.iter().enumerate() {
        // SAFETY: the caller passes one argument pointer per kernel parameter.
        let argument = unsafe { *arguments.add(position) };
        if argument.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let len = size(parameter.storage().byte_len())?;
        // SAFETY: the caller passes each argument pointer valid for reads of its parameter's size.
        let bytes = unsafe { slice::from_raw_parts(argument.cast::<u8>(), len) };
        values.push(KernelArg::raw(bytes.to_vec()));
    }

    let config = LaunchConfig::create(launch.grid, launch.block, launch.shared_bytes as usize)
        .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let kernel = kernel.clone();
    let device = kernel.module().device();
    machine()?.enqueue(launch.stream, device, move |stream| {
        let submitted = if launch.cooperative {
            kernel.launch_cooperative_on(stream, config, values.clone())
        } else {
            kernel.launch_on(stream, config, values.clone())
        };
        drop(
            submitted
                .map_err(|error| match error {
                    SubmitError::ExecutionStateLimit => {
                        #[cfg(feature = "c-library")]
                        library::report(&format!(
                            "one CTA of kernel `{}` with block {:?} does not fit the emulator's execution storage",
                            kernel.name(),
                            launch.block,
                        ));
                        driver::CUresult::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
                    }
                    SubmitError::CooperativeLaunchTooLarge { .. } => {
                        driver::CUresult::CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE
                    }
                    error => submit_status(&error),
                })?,
        );
        Ok(())
    })
}

pub(crate) fn synchronize_stream(handle: driver::CUstream) -> Status {
    let machine = machine()?;
    if is_default_stream(handle) {
        return machine.synchronize_legacy(machine.runtime_device()?);
    }

    let device = machine.runtime_device()?;
    machine.refuse_capture(handle, device)?;
    let synchronized = machine.wait(machine.stream(handle, device)?.synchronize());
    machine.flush_printed();
    synchronized
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuStreamSynchronize"))]
unsafe extern "C" fn stream_synchronize(stream: driver::CUstream) -> driver::CUresult {
    status(|| synchronize_stream(stream))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemAlloc_v2"))]
unsafe extern "C" fn memory_allocate(
    address: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let allocated = machine.allocate(machine.current_device()?, bytes)?;
        // SAFETY: `address` is the caller's output slot.
        unsafe { store(address, allocated) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemFree_v2"))]
unsafe extern "C" fn memory_free(address: driver::CUdeviceptr) -> driver::CUresult {
    status(|| machine()?.free(address))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemAllocManaged"))]
unsafe extern "C" fn memory_allocate_managed(
    address: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let allocated = machine()?.allocate_managed(bytes, flags)?;
        // SAFETY: `address` is the caller's output slot.
        unsafe { store(address, allocated) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemAllocHost_v2"))]
unsafe extern "C" fn memory_allocate_host(
    address: *mut *mut c_void,
    bytes: driver::size_t,
) -> driver::CUresult {
    status(|| runtime_api::allocate_pinned(address, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemHostAlloc"))]
unsafe extern "C" fn memory_host_allocate(
    address: *mut *mut c_void,
    bytes: driver::size_t,
    _flags: c_uint,
) -> driver::CUresult {
    status(|| runtime_api::allocate_pinned(address, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemFreeHost"))]
unsafe extern "C" fn memory_free_host(address: *mut c_void) -> driver::CUresult {
    status(|| machine()?.free_host(address.addr() as u64, HostKind::Pinned))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuMemHostGetDevicePointer_v2")
)]
unsafe extern "C" fn memory_host_device_pointer(
    device_pointer: *mut driver::CUdeviceptr,
    host_pointer: *mut c_void,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let address = machine()?.host_device_pointer(host_pointer.addr() as u64, flags)?;
        // SAFETY: `device_pointer` is the caller's output slot.
        unsafe { store(device_pointer, address) }
    })
}

/// Copies `count` bytes between unified addresses in `stream`'s order on the current device.
///
/// # Safety
///
/// Host ranges must be valid for `count` bytes until the copy completes.
unsafe fn copy(destination: u64, source: u64, count: u64, stream: driver::CUstream) -> Status {
    let machine = machine()?;
    let device = machine.current_device()?;
    let (to, from) = (machine.side(destination), machine.side(source));
    // SAFETY: the caller guarantees the host ranges.
    unsafe { machine.copy((destination, to), (source, from), count, stream, device) }
}

/// Copies `count` bytes between unified addresses on the current device's legacy stream, then waits.
///
/// # Safety
///
/// Host ranges must be valid for `count` bytes.
unsafe fn copy_now(destination: u64, source: u64, count: u64) -> Status {
    // SAFETY: the caller guarantees the host ranges, and the copy completes before this returns.
    unsafe { copy(destination, source, count, ptr::null_mut())? };
    let machine = machine()?;
    machine.synchronize_legacy(machine.current_device()?)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemcpy"))]
unsafe extern "C" fn memory_copy(
    destination: driver::CUdeviceptr,
    source: driver::CUdeviceptr,
    count: driver::size_t,
) -> driver::CUresult {
    // SAFETY: the caller passes ranges valid for `count` bytes.
    status(|| unsafe { copy_now(destination, source, count) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemcpyAsync"))]
unsafe extern "C" fn memory_copy_async(
    destination: driver::CUdeviceptr,
    source: driver::CUdeviceptr,
    count: driver::size_t,
    stream: driver::CUstream,
) -> driver::CUresult {
    // SAFETY: the caller passes ranges valid for `count` bytes until the copy completes.
    status(|| unsafe { copy(destination, source, count, stream) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemcpyHtoD_v2"))]
unsafe extern "C" fn copy_to_device(
    destination: driver::CUdeviceptr,
    source: *const c_void,
    count: driver::size_t,
) -> driver::CUresult {
    // SAFETY: the caller passes a host source valid for `count` bytes.
    status(|| unsafe { copy_now(destination, source.addr() as u64, count) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemcpyDtoH_v2"))]
unsafe extern "C" fn copy_to_host(
    destination: *mut c_void,
    source: driver::CUdeviceptr,
    count: driver::size_t,
) -> driver::CUresult {
    // SAFETY: the caller passes a host destination valid for `count` bytes.
    status(|| unsafe { copy_now(destination.addr() as u64, source, count) })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuMemGetAllocationGranularity")
)]
unsafe extern "C" fn allocation_granularity(
    granularity: *mut driver::size_t,
    _properties: *const driver::CUmemAllocationProp,
    _option: driver::CUmemAllocationGranularity_flags,
) -> driver::CUresult {
    // SAFETY: `granularity` is the caller's output slot.
    status(|| unsafe { store(granularity, GRANULARITY as driver::size_t) })
}

pub(crate) fn location_device(location: driver::CUmemLocation) -> Result<usize, driver::CUresult> {
    if location.type_ != driver::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE {
        return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }
    // SAFETY: a device location stores its ordinal in `id`.
    index(unsafe { location.__bindgen_anon_1.id })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemCreate"))]
unsafe extern "C" fn physical_create(
    handle: *mut driver::CUmemGenericAllocationHandle,
    bytes: driver::size_t,
    properties: *const driver::CUmemAllocationProp,
    _flags: c_ulonglong,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        // SAFETY: the caller passes valid allocation properties.
        let properties =
            unsafe { properties.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let device = location_device(properties.location)?;
        machine.device(device)?;
        if bytes == 0 || !bytes.is_multiple_of(GRANULARITY) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let len = size(bytes)?;
        let physical = machine
            .host(move |memory| memory.allocate_physical(device, len))
            .map_err(|_| driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        machine.state().physical.insert(
            physical,
            Physical {
                released: false,
                mappings: 0,
                handle_types: properties.requestedHandleTypes,
                location: properties.location,
                // The emulator stores memory uncompressed, so it grants no compression, as a GPU without it does.
                flags: driver::CUmemAllocationProp_st__bindgen_ty_1 {
                    compressionType: 0,
                    ..properties.allocFlags
                },
            },
        );
        // SAFETY: `handle` is the caller's output slot.
        unsafe { store(handle, physical) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cuMemGetAllocationPropertiesFromHandle")
)]
unsafe extern "C" fn physical_properties(
    properties: *mut driver::CUmemAllocationProp,
    handle: driver::CUmemGenericAllocationHandle,
) -> driver::CUresult {
    status(|| {
        let filled = machine()?
            .state()
            .physical
            .get(&handle)
            .map(|physical| driver::CUmemAllocationProp {
                type_: driver::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
                requestedHandleTypes: physical.handle_types,
                location: physical.location,
                win32HandleMetaData: ptr::null_mut(),
                allocFlags: physical.flags,
            })
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `properties` is the caller's output slot.
        unsafe { store(properties, filled) }
    })
}

/// Frees physical memory that is released and no longer mapped.
fn collect_physical(handle: u64) -> Status {
    let machine = machine()?;
    let unused = machine
        .state()
        .physical
        .get(&handle)
        .is_some_and(|physical| physical.released && physical.mappings == 0);
    if unused {
        machine.host(move |memory| memory.free(handle))?;
        machine.state().physical.remove(&handle);
    }
    Ok(())
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemRelease"))]
unsafe extern "C" fn physical_release(
    handle: driver::CUmemGenericAllocationHandle,
) -> driver::CUresult {
    status(|| {
        machine()?
            .state()
            .physical
            .get_mut(&handle)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .released = true;
        collect_physical(handle)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemAddressReserve"))]
unsafe extern "C" fn address_reserve(
    address: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
    alignment: driver::size_t,
    _hint: driver::CUdeviceptr,
    _flags: c_ulonglong,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let alignment = alignment.max(GRANULARITY);
        if bytes == 0 || !alignment.is_power_of_two() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let reserved = machine
            .host(move |memory| memory.reserve(bytes, alignment))
            .map_err(|_| driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        machine.state().reservations.insert(reserved, bytes);
        // SAFETY: `address` is the caller's output slot.
        unsafe { store(address, reserved) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemAddressFree"))]
unsafe extern "C" fn address_free(
    address: driver::CUdeviceptr,
    _bytes: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if !machine.state().reservations.contains_key(&address) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        machine.host(move |memory| memory.free_reservation(address))?;
        machine.state().reservations.remove(&address);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemMap"))]
unsafe extern "C" fn map(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
    offset: driver::size_t,
    handle: driver::CUmemGenericAllocationHandle,
    _flags: c_ulonglong,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if !machine.state().physical.contains_key(&handle) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_HANDLE);
        }

        machine
            .host(move |memory| memory.map(address, bytes, handle, offset))
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let mut state = machine.state();
        state.mappings.insert(address, (bytes, handle));
        if let Some(physical) = state.physical.get_mut(&handle) {
            physical.mappings += 1;
        }

        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemUnmap"))]
unsafe extern "C" fn unmap(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        machine
            .host(move |memory| memory.unmap(address, bytes))
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let handles: Vec<u64> = {
            let mut state = machine.state();
            let starts: Vec<u64> = state
                .mappings
                .range(address..address.saturating_add(bytes))
                .map(|(start, _)| *start)
                .collect();
            let mut handles = Vec::new();
            for start in starts {
                if let Some((_, handle)) = state.mappings.remove(&start) {
                    if let Some(physical) = state.physical.get_mut(&handle) {
                        physical.mappings -= 1;
                    }

                    handles.push(handle);
                }
            }

            drop(state);
            handles
        };
        handles.into_iter().try_for_each(collect_physical)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemSetAccess"))]
unsafe extern "C" fn set_access(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
    descriptors: *const driver::CUmemAccessDesc,
    count: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        if descriptors.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: the caller passes `count` access descriptors.
        let descriptors = unsafe { slice::from_raw_parts(descriptors, size(count)?) };
        let mut changes = Vec::with_capacity(descriptors.len());
        for descriptor in descriptors {
            let device = location_device(descriptor.location)?;
            machine.device(device)?;
            changes.push((
                device,
                descriptor.flags != driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE,
            ));
        }

        machine
            .host(move |memory| {
                changes.into_iter().try_for_each(|(device, allowed)| {
                    memory.set_access(address, bytes, device, allowed)
                })
            })
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuMemGetAccess"))]
unsafe extern "C" fn get_access(
    flags: *mut c_ulonglong,
    location: *const driver::CUmemLocation,
    address: driver::CUdeviceptr,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        // SAFETY: the caller passes a valid location.
        let location =
            unsafe { location.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let device = location_device(*location)?;
        let allowed = machine
            .host(move |memory| memory.has_access(address, device))
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let value = if allowed {
            driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE.0
        } else {
            driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE.0
        };
        // SAFETY: `flags` is the caller's output slot.
        unsafe { store(flags, c_ulonglong::from(value)) }
    })
}

/// Returns the name and description of a CUDA status.
pub(crate) fn describe(error: driver::CUresult) -> (&'static CStr, &'static CStr) {
    match error {
        driver::CUresult::CUDA_SUCCESS => (c"CUDA_SUCCESS", c"no error"),
        driver::CUresult::CUDA_ERROR_INVALID_VALUE => {
            (c"CUDA_ERROR_INVALID_VALUE", c"invalid argument")
        }
        driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY => {
            (c"CUDA_ERROR_OUT_OF_MEMORY", c"out of memory")
        }
        driver::CUresult::CUDA_ERROR_NOT_INITIALIZED => (
            c"CUDA_ERROR_NOT_INITIALIZED",
            c"the emulator is not installed",
        ),
        driver::CUresult::CUDA_ERROR_INVALID_DEVICE => {
            (c"CUDA_ERROR_INVALID_DEVICE", c"invalid device ordinal")
        }
        driver::CUresult::CUDA_ERROR_INVALID_IMAGE => (
            c"CUDA_ERROR_INVALID_IMAGE",
            c"device kernel image is invalid",
        ),
        driver::CUresult::CUDA_ERROR_INVALID_CONTEXT => {
            (c"CUDA_ERROR_INVALID_CONTEXT", c"invalid device context")
        }
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED => (
            c"CUDA_ERROR_PEER_ACCESS_UNSUPPORTED",
            c"peer access is not supported between these two devices",
        ),
        driver::CUresult::CUDA_ERROR_INVALID_PTX => {
            (c"CUDA_ERROR_INVALID_PTX", c"a PTX JIT compilation failed")
        }
        driver::CUresult::CUDA_ERROR_INVALID_HANDLE => {
            (c"CUDA_ERROR_INVALID_HANDLE", c"invalid resource handle")
        }
        driver::CUresult::CUDA_ERROR_NOT_FOUND => {
            (c"CUDA_ERROR_NOT_FOUND", c"named symbol not found")
        }
        driver::CUresult::CUDA_ERROR_NOT_READY => (c"CUDA_ERROR_NOT_READY", c"device not ready"),
        driver::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS => (
            c"CUDA_ERROR_ILLEGAL_ADDRESS",
            c"an illegal memory access was encountered",
        ),
        driver::CUresult::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => (
            c"CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
            c"too many resources requested for launch",
        ),
        driver::CUresult::CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE => (
            c"CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE",
            c"too many blocks in cooperative launch",
        ),
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => (
            c"CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED",
            c"peer access is already enabled",
        ),
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => (
            c"CUDA_ERROR_PEER_ACCESS_NOT_ENABLED",
            c"peer access has not been enabled",
        ),
        driver::CUresult::CUDA_ERROR_ASSERT => {
            (c"CUDA_ERROR_ASSERT", c"device-side assert triggered")
        }
        driver::CUresult::CUDA_ERROR_LAUNCH_FAILED => {
            (c"CUDA_ERROR_LAUNCH_FAILED", c"unspecified launch failure")
        }
        driver::CUresult::CUDA_ERROR_NOT_SUPPORTED => {
            (c"CUDA_ERROR_NOT_SUPPORTED", c"operation not supported")
        }
        _ => (c"CUDA_ERROR_UNKNOWN", c"unknown error"),
    }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuGetErrorString"))]
unsafe extern "C" fn error_string(
    error: driver::CUresult,
    text: *mut *const c_char,
) -> driver::CUresult {
    // SAFETY: `text` is the caller's output slot.
    status(|| unsafe { store(text, describe(error).1.as_ptr()) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuGetErrorName"))]
unsafe extern "C" fn error_name(
    error: driver::CUresult,
    text: *mut *const c_char,
) -> driver::CUresult {
    // SAFETY: `text` is the caller's output slot.
    status(|| unsafe { store(text, describe(error).0.as_ptr()) })
}
