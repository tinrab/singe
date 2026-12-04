use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void},
    ptr,
    task::Poll,
    time::Instant,
};

use singe_cuda_sys::{driver, runtime};
use singe_ptx::emulator::Stream;

use crate::{
    driver_api::{
        MAX_SHARED_BYTES, VERSION, attribute_value, describe, name_of, peer_access,
        synchronize_stream,
    },
    graph,
    machine::{
        Machine, Recorded, Status, index, machine, provide_symbols, set_current_context, store,
        submit_status,
    },
    memory::{HostKind, Side},
    pitched, pool,
};

pub(crate) const INVALID_SYMBOL: driver::CUresult = driver::CUresult(13);

pub(crate) const MISSING_CONFIGURATION: driver::CUresult = driver::CUresult(52);

pub(crate) const INVALID_DEVICE_FUNCTION: driver::CUresult = driver::CUresult(98);

const INVALID_DEVICE_ID: c_int = -2;

const DEVICE_MAP_HOST: c_uint = 0x08;

thread_local! {
    static LAST_ERROR: Cell<driver::CUresult> = const { Cell::new(driver::CUresult::CUDA_SUCCESS) };
}

/// Runs `body` and turns its result into a CUDA status, keeping a failure for `cudaGetLastError`.
pub(crate) fn status(body: impl FnOnce() -> Status) -> runtime::cudaError_t {
    match body() {
        Ok(()) => driver::CUresult::CUDA_SUCCESS,
        Err(error) => {
            if error != driver::CUresult::CUDA_ERROR_NOT_READY {
                LAST_ERROR.set(error);
            }
            error
        }
    }
}

pub(crate) fn provide(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cudaGetDeviceCount => device_count,
        cudaGetDevice => get_device,
        cudaSetDevice => set_device,
        cudaDeviceSynchronize => device_synchronize,
        cudaDeviceCanAccessPeer => can_access_peer,
        cudaDeviceGetP2PAttribute => peer_attribute,
        cudaDeviceEnablePeerAccess => enable_peer_access,
        cudaDeviceDisablePeerAccess => disable_peer_access,
        cudaRuntimeGetVersion => version,
        cudaDriverGetVersion => driver_version,
        cudaGetLastError => last_error,
        cudaPeekAtLastError => peek_error,
        cudaGetErrorString => error_string,
        cudaGetErrorName => error_name,
        cudaStreamCreate => stream_create,
        cudaStreamCreateWithFlags => stream_create_with_flags,
        cudaStreamCreateWithPriority => stream_create_with_priority,
        cudaStreamDestroy => stream_destroy,
        cudaStreamSynchronize => stream_synchronize,
        cudaStreamQuery => stream_query,
        cudaStreamIsCapturing => stream_is_capturing,
        cudaStreamWaitEvent => stream_wait_event,
        cudaEventCreate => event_create,
        cudaEventCreateWithFlags => event_create_with_flags,
        cudaEventRecord => event_record,
        cudaEventRecordWithFlags => event_record_with_flags,
        cudaEventQuery => event_query,
        cudaEventSynchronize => event_synchronize,
        cudaEventDestroy => event_destroy,
        cudaEventElapsedTime => event_elapsed_time,
        cudaMalloc => malloc,
        cudaMallocAsync => malloc_async,
        cudaFree => free,
        cudaFreeAsync => free_async,
        cudaMemcpy => memcpy,
        cudaMemcpyAsync => memcpy_async,
        cudaMemset => memset,
        cudaMemsetAsync => memset_async,
        cudaGetDeviceProperties => device_properties,
        cudaDeviceGetAttribute => device_attribute,
        cudaDeviceGetStreamPriorityRange => stream_priority_range,
        cudaMemGetInfo => memory_info,
        cudaMallocHost => malloc_host,
        cudaHostAlloc => host_alloc,
        cudaFreeHost => free_host,
        cudaMallocManaged => malloc_managed,
        cudaDeviceGetDefaultMemPool => pool::default_pool,
        cudaDeviceGetMemPool => pool::current_pool,
        cudaDeviceSetMemPool => pool::set_current_pool,
        cudaMemPoolCreate => pool::create,
        cudaMemPoolDestroy => pool::destroy,
        cudaMemPoolSetAttribute => pool::set_attribute,
        cudaMemPoolGetAttribute => pool::get_attribute,
        cudaMemPoolSetAccess => pool::set_access,
        cudaMemPoolGetAccess => pool::get_access,
        cudaMemPoolTrimTo => pool::trim,
        cudaMallocFromPoolAsync => pool::allocate_async,
        cudaHostGetDevicePointer => host_device_pointer,
        cudaMemPrefetchAsync => prefetch_async,
        cudaMemAdvise => advise,
        cudaStreamAttachMemAsync => stream_attach_memory,
        cudaHostRegister => host_register,
        cudaHostUnregister => host_unregister,
        cudaLaunchHostFunc => launch_host_function,
        cudaStreamGetFlags => stream_get_flags,
        cudaStreamGetPriority => stream_get_priority,
        cudaStreamGetDevice => stream_get_device,
        cudaStreamGetId => stream_get_id,
        cudaStreamSetAttribute => stream_set_attribute,
        cudaStreamGetAttribute => stream_get_attribute,
        cudaCtxResetPersistingL2Cache => reset_persisting_cache,
        cudaProfilerStart => profiler_start,
        cudaProfilerStop => profiler_stop,
        cudaDeviceGetLimit => device_get_limit,
        cudaDeviceSetLimit => device_set_limit,
        cudaSetDeviceFlags => set_device_flags,
        cudaGetDeviceFlags => get_device_flags,
        cudaDeviceReset => device_reset,
        cudaPointerGetAttributes => pointer_attributes,
        cudaMallocPitch => pitched::malloc_pitch,
        cudaMalloc3D => pitched::malloc_3d,
        cudaMemcpy2D => pitched::memcpy_2d,
        cudaMemcpy2DAsync => pitched::memcpy_2d_async,
        cudaMemcpy3D => pitched::memcpy_3d,
        cudaMemcpy3DAsync => pitched::memcpy_3d_async,
        cudaMemcpy3DPeer => pitched::memcpy_3d_peer,
        cudaMemcpy3DPeerAsync => pitched::memcpy_3d_peer_async,
        cudaMemset2D => pitched::memset_2d,
        cudaMemset2DAsync => pitched::memset_2d_async,
        cudaMemset3D => pitched::memset_3d,
        cudaMemset3DAsync => pitched::memset_3d_async,
        cudaStreamBeginCapture => graph::begin_capture,
        cudaStreamEndCapture => graph::end_capture,
        cudaGraphCreate => graph::graph_create,
        cudaGraphAddEmptyNode => graph::add_empty_node,
        cudaGraphAddMemcpyNode => graph::add_memcpy_node,
        cudaGraphAddMemcpyNode1D => graph::add_memcpy_node_1d,
        cudaGraphAddMemsetNode => graph::add_memset_node,
        cudaGraphAddHostNode => graph::add_host_node,
        cudaGraphAddMemAllocNode => graph::add_memory_allocation_node,
        cudaGraphAddMemFreeNode => graph::add_memory_free_node,
        cudaGraphAddDependencies => graph::add_dependencies,
        cudaGraphGetNodes => graph::get_nodes,
        cudaGraphInstantiate => graph::graph_instantiate,
        cudaGraphInstantiateWithFlags => graph::graph_instantiate_with_flags,
        cudaGraphExecUpdate => graph::graph_executable_update,
        cudaGraphLaunch => graph::graph_launch,
        cudaGraphUpload => graph::graph_upload,
        cudaGraphExecDestroy => graph::graph_executable_destroy,
        cudaGraphDestroy => graph::graph_destroy,
        cudaDeviceGetGraphMemAttribute => graph::get_graph_memory_attribute,
        cudaDeviceSetGraphMemAttribute => graph::set_graph_memory_attribute,
        cudaDeviceGraphMemTrim => graph::trim_graph_memory,
    )
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetDeviceProperties"))]
unsafe extern "C" fn device_properties(
    properties: *mut runtime::cudaDeviceProp,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        machine.device(index(device)?)?;
        let attribute = |attribute| attribute_value(attribute, device);
        let mut filled = runtime::cudaDeviceProp::default();
        for (slot, byte) in filled.name.iter_mut().zip(name_of(device).bytes()) {
            *slot = byte.cast_signed();
        }

        filled.totalGlobalMem = machine.options.device_storage_bytes as driver::size_t;
        filled.sharedMemPerBlock = MAX_SHARED_BYTES as driver::size_t;
        filled.sharedMemPerBlockOptin = MAX_SHARED_BYTES as driver::size_t;
        filled.sharedMemPerMultiprocessor = MAX_SHARED_BYTES as driver::size_t;
        filled.regsPerBlock =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK)?;
        filled.regsPerMultiprocessor = filled.regsPerBlock;
        filled.warpSize = attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
        filled.memPitch = c_int::MAX as driver::size_t;
        filled.maxThreadsPerBlock =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        filled.maxThreadsPerMultiProcessor = filled.maxThreadsPerBlock;
        filled.maxThreadsDim = [
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
        ];
        filled.maxGridSize = [
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
        ];
        filled.totalConstMem =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY)?
                as driver::size_t;
        filled.major =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        filled.multiProcessorCount =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        filled.maxBlocksPerMultiProcessor =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)?;
        filled.concurrentKernels = 1;
        filled.unifiedAddressing = 1;
        filled.canMapHostMemory = 1;
        filled.managedMemory = 1;
        filled.cooperativeLaunch = 1;
        filled.l2CacheSize = attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;
        filled.persistingL2CacheMaxSize =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)?;
        filled.accessPolicyMaxWindowSize =
            attribute(runtime::cudaDeviceAttr::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)?;
        filled.pciBusID = device;
        // SAFETY: `properties` is the caller's output slot.
        unsafe { store(properties, filled) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceGetAttribute"))]
unsafe extern "C" fn device_attribute(
    value: *mut c_int,
    attribute: runtime::cudaDeviceAttr,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let result = attribute_value(attribute, device)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceGetStreamPriorityRange")
)]
unsafe extern "C" fn stream_priority_range(
    least: *mut c_int,
    greatest: *mut c_int,
) -> runtime::cudaError_t {
    status(|| {
        // CUDA lets either output be null.
        if !least.is_null() {
            // SAFETY: `least` is the caller's output slot.
            unsafe { store(least, 0)? };
        }

        if !greatest.is_null() {
            // SAFETY: `greatest` is the caller's output slot.
            unsafe { store(greatest, 0)? };
        }
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemGetInfo"))]
unsafe extern "C" fn memory_info(
    free: *mut driver::size_t,
    total: *mut driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let used: u64 = machine
            .state()
            .allocations
            .values()
            .filter(|(owner, _)| *owner == device)
            .map(|(_, bytes)| bytes)
            .sum();
        let capacity = machine.options.device_storage_bytes as driver::size_t;
        // SAFETY: `free` and `total` are the caller's output slots.
        unsafe {
            store(free, capacity.saturating_sub(used))?;
            store(total, capacity)
        }
    })
}

pub(crate) fn allocate_pinned(address: *mut *mut c_void, bytes: driver::size_t) -> Status {
    let allocated = machine()?.allocate_host(bytes, HostKind::Pinned)?;
    store_host_pointer(address, allocated)
}

fn store_host_pointer(address: *mut *mut c_void, allocated: u64) -> Status {
    let allocated = usize::try_from(allocated).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
    // SAFETY: `address` is the caller's output slot.
    unsafe { store(address, ptr::with_exposed_provenance_mut(allocated)) }
}

pub(crate) fn store_device_pointer(address: *mut *mut c_void, allocated: u64) -> Status {
    let allocated = usize::try_from(allocated).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
    // SAFETY: `address` is the caller's output slot.
    unsafe { store(address, ptr::without_provenance_mut(allocated)) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMallocHost"))]
unsafe extern "C" fn malloc_host(
    address: *mut *mut c_void,
    bytes: driver::size_t,
) -> runtime::cudaError_t {
    status(|| allocate_pinned(address, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaHostAlloc"))]
unsafe extern "C" fn host_alloc(
    address: *mut *mut c_void,
    bytes: driver::size_t,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| allocate_pinned(address, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaFreeHost"))]
unsafe extern "C" fn free_host(address: *mut c_void) -> runtime::cudaError_t {
    status(|| machine()?.free_host(address.addr() as u64, HostKind::Pinned))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMallocManaged"))]
unsafe extern "C" fn malloc_managed(
    address: *mut *mut c_void,
    bytes: driver::size_t,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| store_host_pointer(address, machine()?.allocate_managed(bytes, flags)?))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaHostGetDevicePointer")
)]
unsafe extern "C" fn host_device_pointer(
    device_pointer: *mut *mut c_void,
    host_pointer: *mut c_void,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        machine()?.host_device_pointer(host_pointer.addr() as u64, flags)?;
        // SAFETY: `device_pointer` is the caller's output slot.
        unsafe { store(device_pointer, host_pointer) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPrefetchAsync"))]
unsafe extern "C" fn prefetch_async(
    address: *const c_void,
    bytes: driver::size_t,
    _location: runtime::cudaMemLocation,
    _flags: c_uint,
    _stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| machine()?.require_managed(address.addr() as u64, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemAdvise"))]
unsafe extern "C" fn advise(
    address: *const c_void,
    bytes: driver::size_t,
    _advice: runtime::cudaMemoryAdvise,
    _location: runtime::cudaMemLocation,
) -> runtime::cudaError_t {
    status(|| machine()?.require_managed(address.addr() as u64, bytes))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaStreamAttachMemAsync")
)]
unsafe extern "C" fn stream_attach_memory(
    _stream: runtime::cudaStream_t,
    address: *mut c_void,
    bytes: driver::size_t,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        if !matches!(
            driver::CUmemAttach_flags(flags),
            driver::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL
                | driver::CUmemAttach_flags::CU_MEM_ATTACH_HOST
                | driver::CUmemAttach_flags::CU_MEM_ATTACH_SINGLE
        ) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // A length of zero attaches the whole allocation.
        machine()?.require_managed(address.addr() as u64, bytes)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaHostRegister"))]
unsafe extern "C" fn host_register(
    _address: *mut c_void,
    _bytes: driver::size_t,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| machine().map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaHostUnregister"))]
unsafe extern "C" fn host_unregister(_address: *mut c_void) -> runtime::cudaError_t {
    status(|| machine().map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaLaunchHostFunc"))]
pub(crate) unsafe extern "C" fn launch_host_function(
    handle: runtime::cudaStream_t,
    function: runtime::cudaHostFn_t,
    data: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        let function = function.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let machine = machine()?;
        let data = data.expose_provenance();
        machine.enqueue(handle, machine.runtime_device()?, move |stream| {
            drop(
                stream
                    .host_task(move |_| {
                        // SAFETY: the caller passes a function that takes `data`, and CUDA runs it after the stream's earlier work, once per submission.
                        unsafe { function(ptr::with_exposed_provenance_mut(data)) };
                        Poll::Ready(Ok(()))
                    })
                    .map_err(|error| submit_status(&error))?,
            );
            Ok(())
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetDeviceCount"))]
unsafe extern "C" fn device_count(count: *mut c_int) -> runtime::cudaError_t {
    status(|| {
        let value = c_int::try_from(machine()?.devices.len())
            .map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, value) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetDevice"))]
unsafe extern "C" fn get_device(device: *mut c_int) -> runtime::cudaError_t {
    status(|| {
        let current = machine()?.runtime_device()?;
        let current = c_int::try_from(current).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, current) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaSetDevice"))]
unsafe extern "C" fn set_device(device: c_int) -> runtime::cudaError_t {
    status(|| {
        set_current_context(machine()?.primary_context(index(device)?)?);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceSynchronize"))]
unsafe extern "C" fn device_synchronize() -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        machine.synchronize_device(machine.runtime_device()?)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceCanAccessPeer"))]
pub(crate) unsafe extern "C" fn can_access_peer(
    result: *mut c_int,
    device: c_int,
    peer: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let (device, peer) = (index(device)?, index(peer)?);
        machine.device(device)?;
        machine.device(peer)?;
        // SAFETY: `result` is the caller's output slot.
        unsafe {
            store(
                result,
                c_int::from(machine.options.topology.are_peers(device, peer)),
            )
        }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceGetP2PAttribute")
)]
unsafe extern "C" fn peer_attribute(
    value: *mut c_int,
    attribute: driver::CUdevice_P2PAttribute,
    source: c_int,
    destination: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let (source, destination) = (index(source)?, index(destination)?);
        machine.device(source)?;
        machine.device(destination)?;
        let peers = machine.options.topology.are_peers(source, destination);
        let result = match attribute {
            driver::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED
            | driver::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED => {
                c_int::from(peers)
            }
            _ => 0,
        };
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceEnablePeerAccess")
)]
unsafe extern "C" fn enable_peer_access(peer: c_int, _flags: c_uint) -> runtime::cudaError_t {
    status(|| peer_access(machine()?.runtime_device()?, index(peer)?, true))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceDisablePeerAccess")
)]
unsafe extern "C" fn disable_peer_access(peer: c_int) -> runtime::cudaError_t {
    status(|| peer_access(machine()?.runtime_device()?, index(peer)?, false))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaRuntimeGetVersion"))]
unsafe extern "C" fn version(value: *mut c_int) -> runtime::cudaError_t {
    // SAFETY: `value` is the caller's output slot.
    status(|| unsafe { store(value, VERSION) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDriverGetVersion"))]
unsafe extern "C" fn driver_version(value: *mut c_int) -> runtime::cudaError_t {
    // SAFETY: the caller passes an output slot, as `cudaRuntimeGetVersion` takes.
    unsafe { version(value) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetLastError"))]
unsafe extern "C" fn last_error() -> runtime::cudaError_t {
    LAST_ERROR.replace(driver::CUresult::CUDA_SUCCESS)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaPeekAtLastError"))]
unsafe extern "C" fn peek_error() -> runtime::cudaError_t {
    LAST_ERROR.get()
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetErrorString"))]
unsafe extern "C" fn error_string(error: runtime::cudaError_t) -> *const c_char {
    match error {
        INVALID_SYMBOL => c"invalid device symbol".as_ptr(),
        MISSING_CONFIGURATION => c"__global__ function call is not configured".as_ptr(),
        INVALID_DEVICE_FUNCTION => c"invalid device function".as_ptr(),
        driver::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => {
            c"no kernel image is available for execution on the device".as_ptr()
        }
        _ => describe(error).1.as_ptr(),
    }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetErrorName"))]
unsafe extern "C" fn error_name(error: runtime::cudaError_t) -> *const c_char {
    let name = match error {
        driver::CUresult::CUDA_SUCCESS => c"cudaSuccess",
        driver::CUresult::CUDA_ERROR_INVALID_VALUE => c"cudaErrorInvalidValue",
        driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY => c"cudaErrorMemoryAllocation",
        driver::CUresult::CUDA_ERROR_NOT_INITIALIZED => c"cudaErrorInitializationError",
        INVALID_SYMBOL => c"cudaErrorInvalidSymbol",
        MISSING_CONFIGURATION => c"cudaErrorMissingConfiguration",
        INVALID_DEVICE_FUNCTION => c"cudaErrorInvalidDeviceFunction",
        driver::CUresult::CUDA_ERROR_INVALID_DEVICE => c"cudaErrorInvalidDevice",
        driver::CUresult::CUDA_ERROR_NO_DEVICE => c"cudaErrorNoDevice",
        driver::CUresult::CUDA_ERROR_INVALID_IMAGE => c"cudaErrorInvalidKernelImage",
        driver::CUresult::CUDA_ERROR_INVALID_CONTEXT => c"cudaErrorDeviceUninitialized",
        driver::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => c"cudaErrorNoKernelImageForDevice",
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED => c"cudaErrorPeerAccessUnsupported",
        driver::CUresult::CUDA_ERROR_INVALID_PTX => c"cudaErrorInvalidPtx",
        driver::CUresult::CUDA_ERROR_INVALID_HANDLE => c"cudaErrorInvalidResourceHandle",
        driver::CUresult::CUDA_ERROR_NOT_FOUND => c"cudaErrorSymbolNotFound",
        driver::CUresult::CUDA_ERROR_NOT_READY => c"cudaErrorNotReady",
        driver::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS => c"cudaErrorIllegalAddress",
        driver::CUresult::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => c"cudaErrorLaunchOutOfResources",
        driver::CUresult::CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE => {
            c"cudaErrorCooperativeLaunchTooLarge"
        }
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
            c"cudaErrorPeerAccessAlreadyEnabled"
        }
        driver::CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => c"cudaErrorPeerAccessNotEnabled",
        driver::CUresult::CUDA_ERROR_ASSERT => c"cudaErrorAssert",
        driver::CUresult::CUDA_ERROR_LAUNCH_FAILED => c"cudaErrorLaunchFailure",
        driver::CUresult::CUDA_ERROR_NOT_SUPPORTED => c"cudaErrorNotSupported",
        driver::CUresult::CUDA_ERROR_ILLEGAL_STATE => c"cudaErrorIllegalState",
        driver::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
            c"cudaErrorStreamCaptureUnsupported"
        }
        _ => c"cudaErrorUnknown",
    };
    name.as_ptr()
}

pub(crate) fn create_stream(handle: *mut runtime::cudaStream_t, flags: c_uint) -> Status {
    let machine = machine()?;
    let stream = machine
        .device(machine.runtime_device()?)?
        .create_stream()
        .map_err(|error| submit_status(&error))?;
    let key = {
        let mut state = machine.state();
        let key = state.handle();
        if flags & runtime::cudaStreamNonBlocking != 0 {
            state.non_blocking.insert(stream.id());
        }

        state.streams.insert(key, stream);
        key
    };
    // SAFETY: `handle` is the caller's output slot.
    unsafe { store(handle, ptr::without_provenance_mut(key)) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamCreate"))]
unsafe extern "C" fn stream_create(handle: *mut runtime::cudaStream_t) -> runtime::cudaError_t {
    status(|| create_stream(handle, 0))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaStreamCreateWithFlags")
)]
unsafe extern "C" fn stream_create_with_flags(
    handle: *mut runtime::cudaStream_t,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| create_stream(handle, flags))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaStreamCreateWithPriority")
)]
unsafe extern "C" fn stream_create_with_priority(
    handle: *mut runtime::cudaStream_t,
    flags: c_uint,
    _priority: c_int,
) -> runtime::cudaError_t {
    status(|| create_stream(handle, flags))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamDestroy"))]
unsafe extern "C" fn stream_destroy(handle: runtime::cudaStream_t) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let (stream, released) = {
            let mut state = machine.state();
            let stream = state
                .streams
                .remove(&handle.addr())
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            state.queries.remove(&stream.id());
            state.non_blocking.remove(&stream.id());
            let released = state.leave_capture(stream.id());
            drop(state);
            (stream, released)
        };
        machine.wait(stream.synchronize())?;
        machine.free_released(released)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamSynchronize"))]
pub(crate) unsafe extern "C" fn stream_synchronize(
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| synchronize_stream(handle))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamQuery"))]
pub(crate) unsafe extern "C" fn stream_query(
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        machine.refuse_capture(handle, device)?;
        let id = machine.named_stream(handle, device)?.id();
        let pending = machine.state().queries.get(&id).cloned();
        let event = if let Some(event) = pending {
            event
        } else {
            let (event, submission) = machine
                .stream(handle, device)?
                .record_event()
                .map_err(|error| submit_status(&error))?;
            drop(submission);
            machine.state().queries.insert(id, event.clone());
            event
        };

        let Some(result) = event.status() else {
            return Err(driver::CUresult::CUDA_ERROR_NOT_READY);
        };
        machine.state().queries.remove(&id);
        result.map_err(|error| machine.keep_fault(error))
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamIsCapturing"))]
pub(crate) unsafe extern "C" fn stream_is_capturing(
    handle: runtime::cudaStream_t,
    capture: *mut driver::CUstreamCaptureStatus,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let is_capturing = machine
            .refuse_capture(handle, machine.runtime_device()?)
            .is_err();
        let value = if is_capturing {
            driver::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
        } else {
            driver::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        };
        // SAFETY: `capture` is the caller's output slot.
        unsafe { store(capture, value) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamWaitEvent"))]
pub(crate) unsafe extern "C" fn stream_wait_event(
    handle: runtime::cudaStream_t,
    event: runtime::cudaEvent_t,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let captured = machine.state().captured_events.get(&event.addr()).copied();
        match (captured, machine.capture_origin(handle, device)?) {
            (Some(origin), None) => {
                let id = machine.named_stream(handle, device)?.id();
                machine.state().join_capture(id, origin);
                return Ok(());
            }
            (Some(origin), Some(joined)) if origin == joined => return Ok(()),
            (_, Some(_)) => return Err(driver::CUresult::CUDA_ERROR_STREAM_CAPTURE_ISOLATION),
            (None, None) => {}
        }

        let stream = machine.stream(handle, device)?;
        let recorded = machine
            .state()
            .events
            .get(&event.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .as_ref()
            .map(|recorded| recorded.event.clone());
        if let Some(event) = recorded {
            drop(
                stream
                    .wait_event(&event)
                    .map_err(|error| submit_status(&error))?,
            );
        }
        Ok(())
    })
}

fn create_event(handle: *mut runtime::cudaEvent_t) -> Status {
    let machine = machine()?;
    let key = {
        let mut state = machine.state();
        let key = state.handle();
        state.events.insert(key, None);
        key
    };
    // SAFETY: `handle` is the caller's output slot.
    unsafe { store(handle, ptr::without_provenance_mut(key)) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventCreate"))]
unsafe extern "C" fn event_create(handle: *mut runtime::cudaEvent_t) -> runtime::cudaError_t {
    status(|| create_event(handle))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaEventCreateWithFlags")
)]
unsafe extern "C" fn event_create_with_flags(
    handle: *mut runtime::cudaEvent_t,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| create_event(handle))
}

fn record(event: runtime::cudaEvent_t, handle: runtime::cudaStream_t) -> Status {
    let machine = machine()?;
    let device = machine.runtime_device()?;
    if !machine.state().events.contains_key(&event.addr()) {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_HANDLE);
    }

    // An event recorded in a capture marks a point in the capture for other streams to join it from.
    if let Some(origin) = machine.capture_origin(handle, device)? {
        machine.state().captured_events.insert(event.addr(), origin);
        return Ok(());
    }

    let stream = machine.stream(handle, device)?;
    machine.state().captured_events.remove(&event.addr());

    let (recorded, submission) = stream
        .record_event()
        .map_err(|error| submit_status(&error))?;
    drop(submission);
    machine.state().events.insert(
        event.addr(),
        Some(Recorded {
            event: recorded,
            time: Instant::now(),
        }),
    );
    Ok(())
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventRecord"))]
pub(crate) unsafe extern "C" fn event_record(
    event: runtime::cudaEvent_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| record(event, stream))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaEventRecordWithFlags")
)]
pub(crate) unsafe extern "C" fn event_record_with_flags(
    event: runtime::cudaEvent_t,
    stream: runtime::cudaStream_t,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| record(event, stream))
}

fn recorded(event: runtime::cudaEvent_t) -> Result<Option<Recorded>, driver::CUresult> {
    machine()?
        .state()
        .events
        .get(&event.addr())
        .cloned()
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventQuery"))]
unsafe extern "C" fn event_query(event: runtime::cudaEvent_t) -> runtime::cudaError_t {
    status(|| match recorded(event)? {
        None => Ok(()),
        Some(recorded) => match recorded.event.status() {
            None => Err(driver::CUresult::CUDA_ERROR_NOT_READY),
            Some(result) => {
                let machine = machine()?;
                result.map_err(|error| machine.keep_fault(error))
            }
        },
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventSynchronize"))]
unsafe extern "C" fn event_synchronize(event: runtime::cudaEvent_t) -> runtime::cudaError_t {
    status(|| match recorded(event)? {
        None => Ok(()),
        Some(recorded) => {
            let machine = machine()?;
            let waited = recorded
                .event
                .wait()
                .map_err(|error| machine.keep_fault(error));
            machine.flush_printed();
            waited
        }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventDestroy"))]
unsafe extern "C" fn event_destroy(event: runtime::cudaEvent_t) -> runtime::cudaError_t {
    status(|| {
        machine()?
            .state()
            .events
            .remove(&event.addr())
            .map(|_| ())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaEventElapsedTime"))]
unsafe extern "C" fn event_elapsed_time(
    milliseconds: *mut f32,
    start: runtime::cudaEvent_t,
    end: runtime::cudaEvent_t,
) -> runtime::cudaError_t {
    status(|| {
        let (Some(start), Some(end)) = (recorded(start)?, recorded(end)?) else {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_HANDLE);
        };
        if start.event.status().is_none() || end.event.status().is_none() {
            return Err(driver::CUresult::CUDA_ERROR_NOT_READY);
        }

        let elapsed = end.time.saturating_duration_since(start.time).as_secs_f32() * 1000.0;
        // SAFETY: `milliseconds` is the caller's output slot.
        unsafe { store(milliseconds, elapsed) }
    })
}

fn allocate(address: *mut *mut c_void, bytes: driver::size_t) -> Status {
    let machine = machine()?;
    let allocated = machine.allocate(machine.runtime_device()?, bytes)?;
    store_device_pointer(address, allocated)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMalloc"))]
unsafe extern "C" fn malloc(
    address: *mut *mut c_void,
    bytes: driver::size_t,
) -> runtime::cudaError_t {
    status(|| allocate(address, bytes))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMallocAsync"))]
pub(crate) unsafe extern "C" fn malloc_async(
    address: *mut *mut c_void,
    bytes: driver::size_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let allocated = match machine.capture_allocation(stream, device, bytes)? {
            Some(captured) => captured,
            None => machine.allocate_from_pool(machine.current_pool(device)?, bytes)?,
        };
        store_device_pointer(address, allocated)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaFree"))]
unsafe extern "C" fn free(address: *mut c_void) -> runtime::cudaError_t {
    status(|| machine()?.free(address.addr() as u64))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaFreeAsync"))]
pub(crate) unsafe extern "C" fn free_async(
    address: *mut c_void,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let address = address.addr() as u64;
        if machine.is_capturing(stream, device)? {
            return machine.capture_free(stream, device, address);
        }

        machine.wait(machine.stream(stream, device)?.synchronize())?;
        machine.free(address)
    })
}

/// Returns the sides of a copy of `kind`, inferring them from the addresses for `cudaMemcpyDefault`.
pub(crate) fn sides(
    kind: runtime::cudaMemcpyKind,
    destination: u64,
    source: u64,
) -> Result<(Side, Side), driver::CUresult> {
    let machine = machine()?;
    Ok(match kind {
        runtime::cudaMemcpyKind::cudaMemcpyHostToHost => (Side::Host, Side::Host),
        runtime::cudaMemcpyKind::cudaMemcpyHostToDevice => (Side::Device, Side::Host),
        runtime::cudaMemcpyKind::cudaMemcpyDeviceToHost => (Side::Host, Side::Device),
        runtime::cudaMemcpyKind::cudaMemcpyDeviceToDevice => (Side::Device, Side::Device),
        runtime::cudaMemcpyKind::cudaMemcpyDefault => {
            (machine.side(destination), machine.side(source))
        }
        _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
    })
}

/// Copies `count` bytes in `stream`'s order.
///
/// # Safety
///
/// Host ranges must be valid for `count` bytes until the copy completes.
pub(crate) unsafe fn copy(
    destination: *mut c_void,
    source: *const c_void,
    count: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> Status {
    let machine = machine()?;
    let (to, from) = (destination.addr() as u64, source.addr() as u64);
    let (to_side, from_side) = sides(kind, to, from)?;
    // SAFETY: the caller guarantees the host ranges.
    unsafe {
        machine.copy(
            (to, to_side),
            (from, from_side),
            count,
            stream,
            machine.runtime_device()?,
        )
    }
}

pub(crate) unsafe fn copy_and_wait(
    destination: *mut c_void,
    source: *const c_void,
    count: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the host ranges, and the copy completes before this returns.
    unsafe { copy(destination, source, count, kind, stream)? };
    synchronize_stream(stream)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy"))]
unsafe extern "C" fn memcpy(
    destination: *mut c_void,
    source: *const c_void,
    count: driver::size_t,
    kind: runtime::cudaMemcpyKind,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes ranges valid for `count` bytes.
    status(|| unsafe { copy_and_wait(destination, source, count, kind, ptr::null_mut()) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpyAsync"))]
pub(crate) unsafe extern "C" fn memcpy_async(
    destination: *mut c_void,
    source: *const c_void,
    count: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes ranges valid for `count` bytes until the copy completes.
    status(|| unsafe { copy(destination, source, count, kind, stream) })
}

pub(crate) fn fill(
    address: *mut c_void,
    value: c_int,
    count: driver::size_t,
    stream: runtime::cudaStream_t,
) -> Status {
    let machine = machine()?;
    machine.fill(
        address.addr() as u64,
        value as u8,
        count,
        stream,
        machine.runtime_device()?,
    )
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemset"))]
unsafe extern "C" fn memset(
    address: *mut c_void,
    value: c_int,
    count: driver::size_t,
) -> runtime::cudaError_t {
    status(|| fill(address, value, count, ptr::null_mut()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemsetAsync"))]
pub(crate) unsafe extern "C" fn memset_async(
    address: *mut c_void,
    value: c_int,
    count: driver::size_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| fill(address, value, count, stream))
}

fn store_stream_value<T>(
    handle: runtime::cudaStream_t,
    output: *mut T,
    value: impl FnOnce(&Machine, &Stream) -> Result<T, driver::CUresult>,
) -> Status {
    let machine = machine()?;
    let stream = machine.named_stream(handle, machine.runtime_device()?)?;
    let value = value(machine, &stream)?;
    // SAFETY: `output` is the caller's output slot.
    unsafe { store(output, value) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamGetFlags"))]
pub(crate) unsafe extern "C" fn stream_get_flags(
    handle: runtime::cudaStream_t,
    flags: *mut c_uint,
) -> runtime::cudaError_t {
    status(|| {
        store_stream_value(handle, flags, |machine, stream| {
            if machine.state().non_blocking.contains(&stream.id()) {
                Ok(runtime::cudaStreamNonBlocking)
            } else {
                Ok(0)
            }
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamGetPriority"))]
pub(crate) unsafe extern "C" fn stream_get_priority(
    handle: runtime::cudaStream_t,
    priority: *mut c_int,
) -> runtime::cudaError_t {
    status(|| store_stream_value(handle, priority, |_, _| Ok(0)))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamGetDevice"))]
pub(crate) unsafe extern "C" fn stream_get_device(
    handle: runtime::cudaStream_t,
    device: *mut c_int,
) -> runtime::cudaError_t {
    status(|| {
        store_stream_value(handle, device, |_, stream| {
            c_int::try_from(stream.device()).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamGetId"))]
pub(crate) unsafe extern "C" fn stream_get_id(
    handle: runtime::cudaStream_t,
    id: *mut c_ulonglong,
) -> runtime::cudaError_t {
    status(|| store_stream_value(handle, id, |_, stream| Ok(stream.id())))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamSetAttribute"))]
pub(crate) unsafe extern "C" fn stream_set_attribute(
    handle: runtime::cudaStream_t,
    _attribute: runtime::cudaLaunchAttributeID,
    _value: *const runtime::cudaLaunchAttributeValue,
) -> runtime::cudaError_t {
    // Stream attributes tune caching and scheduling, which the emulator does not model.
    status(|| {
        let machine = machine()?;
        machine
            .named_stream(handle, machine.runtime_device()?)
            .map(|_| ())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamGetAttribute"))]
pub(crate) unsafe extern "C" fn stream_get_attribute(
    handle: runtime::cudaStream_t,
    _attribute: runtime::cudaLaunchAttributeID,
    value: *mut runtime::cudaLaunchAttributeValue,
) -> runtime::cudaError_t {
    status(|| {
        store_stream_value(handle, value, |_, _| {
            Ok(runtime::cudaLaunchAttributeValue::default())
        })
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaCtxResetPersistingL2Cache")
)]
unsafe extern "C" fn reset_persisting_cache() -> runtime::cudaError_t {
    status(|| machine().map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaProfilerStart"))]
unsafe extern "C" fn profiler_start() -> runtime::cudaError_t {
    status(|| machine().map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaProfilerStop"))]
unsafe extern "C" fn profiler_stop() -> runtime::cudaError_t {
    status(|| machine().map(|_| ()))
}

fn default_limit(limit: runtime::cudaLimit) -> Result<u64, driver::CUresult> {
    Ok(match limit {
        runtime::cudaLimit::cudaLimitStackSize => 1024,
        runtime::cudaLimit::cudaLimitPrintfFifoSize => 1 << 20,
        runtime::cudaLimit::cudaLimitMallocHeapSize => 8 << 20,
        runtime::cudaLimit::cudaLimitDevRuntimeSyncDepth => 2,
        runtime::cudaLimit::cudaLimitDevRuntimePendingLaunchCount => 2048,
        runtime::cudaLimit::cudaLimitMaxL2FetchGranularity => 64,
        runtime::cudaLimit::cudaLimitPersistingL2CacheSize => 0,
        _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceGetLimit"))]
unsafe extern "C" fn device_get_limit(
    value: *mut driver::size_t,
    limit: runtime::cudaLimit,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let set = machine.state().limits.get(&(device, limit.0)).copied();
        let current = match set {
            Some(set) => set,
            None => default_limit(limit)?,
        };
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, current) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceSetLimit"))]
unsafe extern "C" fn device_set_limit(
    limit: runtime::cudaLimit,
    value: driver::size_t,
) -> runtime::cudaError_t {
    // The emulator keeps the value for `cudaDeviceGetLimit`; its stacks, heap, and printf buffer grow as needed.
    status(|| {
        default_limit(limit)?;
        let machine = machine()?;
        let device = machine.runtime_device()?;
        machine.state().limits.insert((device, limit.0), value);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaSetDeviceFlags"))]
unsafe extern "C" fn set_device_flags(flags: c_uint) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        machine.state().device_flags.insert(device, flags);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGetDeviceFlags"))]
unsafe extern "C" fn get_device_flags(flags: *mut c_uint) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        let set = machine.state().device_flags.get(&device).copied();
        // CUDA reports `cudaDeviceMapHost`, which the runtime always enables.
        let value = set.unwrap_or(0) | DEVICE_MAP_HOST;
        // SAFETY: `flags` is the caller's output slot.
        unsafe { store(flags, value) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceReset"))]
unsafe extern "C" fn device_reset() -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let device = machine.runtime_device()?;
        machine.synchronize_device(device)?;
        let owned = {
            let mut state = machine.state();
            // Graph memory goes with the device, so it frees like any other allocation, and the graphs that use it fail when they next run.
            state.forget_graph_memory(device);
            state
                .allocations
                .iter()
                .filter(|(_, (owner, _))| *owner == device)
                .map(|(address, _)| *address)
                .collect::<Vec<_>>()
        };
        for address in owned {
            machine.free(address)?;
        }

        let mut state = machine.state();
        let removed = state
            .streams
            .iter()
            .filter(|(_, stream)| stream.device() == device)
            .map(|(key, stream)| (*key, stream.id()))
            .collect::<Vec<_>>();
        let mut released = Vec::new();
        for (key, id) in removed {
            state.streams.remove(&key);
            state.non_blocking.remove(&id);
            state.queries.remove(&id);
            released.extend(state.leave_capture(id));
        }

        state.per_thread.retain(|(_, owner), _| *owner != device);
        state.limits.retain(|(owner, _), _| *owner != device);
        state.device_flags.remove(&device);
        drop(state);
        machine.free_released(released)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaPointerGetAttributes")
)]
unsafe extern "C" fn pointer_attributes(
    attributes: *mut runtime::cudaPointerAttributes,
    pointer: *const c_void,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let address = pointer.addr() as u64;
        let (allocated, is_device_address, host) = {
            let state = machine.state();
            let allocated = state
                .allocations
                .range(..=address)
                .next_back()
                .filter(|(start, (_, bytes))| address - *start < *bytes)
                .map(|(_, (device, _))| *device);
            let host = state.host_allocation(address).map(|(_, _, kind)| kind);
            (allocated, state.is_device_address(address), host)
        };
        let (memory_type, device) = match (allocated, host) {
            (Some(device), _) => (runtime::cudaMemoryType::cudaMemoryTypeDevice, device),
            (None, _) if is_device_address => (
                runtime::cudaMemoryType::cudaMemoryTypeDevice,
                machine.runtime_device()?,
            ),
            (None, Some(HostKind::Pinned)) => (
                runtime::cudaMemoryType::cudaMemoryTypeHost,
                machine.runtime_device()?,
            ),
            (None, Some(HostKind::Managed)) => (
                runtime::cudaMemoryType::cudaMemoryTypeManaged,
                machine.runtime_device()?,
            ),
            (None, None) => {
                let unregistered = runtime::cudaPointerAttributes {
                    device: INVALID_DEVICE_ID,
                    ..runtime::cudaPointerAttributes::default()
                };
                // SAFETY: `attributes` is the caller's output slot.
                return unsafe { store(attributes, unregistered) };
            }
        };
        let device = c_int::try_from(device).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
        // Host memory is mapped at its own address, so its device pointer is the host pointer.
        let filled = runtime::cudaPointerAttributes {
            type_: memory_type,
            device,
            devicePointer: pointer.cast_mut(),
            hostPointer: if host.is_some() {
                pointer.cast_mut()
            } else {
                ptr::null_mut()
            },
            ..runtime::cudaPointerAttributes::default()
        };
        // SAFETY: `attributes` is the caller's output slot.
        unsafe { store(attributes, filled) }
    })
}
