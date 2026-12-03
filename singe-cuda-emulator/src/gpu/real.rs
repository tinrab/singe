use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulonglong, c_ushort, c_void};

use singe_cuda_sys::{driver, runtime};
use singe_loader::Library;

use crate::InstallError;

pub(crate) static DRIVER: Library = Library::cuda_driver();

pub(crate) static RUNTIME: Library = Library::cuda_runtime();

/// Declares a table of a real library's functions with their binding signatures, each looked up once.
macro_rules! real_functions {
    ($table:ident { $($field:ident = $symbol:ident: fn($($argument:ty),* $(,)?) -> $result:ty;)* }) => {
        pub(crate) struct $table {
            $(pub(crate) $field: unsafe extern "C" fn($($argument),*) -> $result,)*
        }

        impl $table {
            /// Looks up every function in `library`, failing on the first that is missing.
            pub(crate) fn load(library: &'static Library) -> Result<Self, InstallError> {
                library.load().map_err(InstallError::Unavailable)?;
                Ok(Self {
                    $($field: {
                        type Function = unsafe extern "C" fn($($argument),*) -> $result;
                        // SAFETY: `Function` is the signature the bindings declare for the symbol.
                        unsafe { library.symbol::<Function>(singe_loader::symbol_name!($symbol)) }
                            .ok_or(InstallError::Missing(stringify!($symbol)))?
                    },)*
                })
            }
        }
    };
}

real_functions!(Driver {
    init = cuInit: fn(c_uint) -> driver::CUresult;
    device_get = cuDeviceGet: fn(*mut driver::CUdevice, c_int) -> driver::CUresult;
    device_name = cuDeviceGetName: fn(*mut c_char, c_int, driver::CUdevice) -> driver::CUresult;
    device_uuid = cuDeviceGetUuid_v2: fn(*mut driver::CUuuid, driver::CUdevice) -> driver::CUresult;
    device_attribute = cuDeviceGetAttribute: fn(*mut c_int, driver::CUdevice_attribute, driver::CUdevice) -> driver::CUresult;
    primary_retain = cuDevicePrimaryCtxRetain: fn(*mut driver::CUcontext, driver::CUdevice) -> driver::CUresult;
    device_resource = cuDeviceGetDevResource: fn(driver::CUdevice, *mut driver::CUdevResource, driver::CUdevResourceType) -> driver::CUresult;
    split_by_count = cuDevSmResourceSplitByCount: fn(*mut driver::CUdevResource, *mut c_uint, *const driver::CUdevResource, *mut driver::CUdevResource, c_uint, c_uint) -> driver::CUresult;
    generate_description = cuDevResourceGenerateDesc: fn(*mut driver::CUdevResourceDesc, *mut driver::CUdevResource, c_uint) -> driver::CUresult;
    green_create = cuGreenCtxCreate: fn(*mut driver::CUgreenCtx, driver::CUdevResourceDesc, driver::CUdevice, c_uint) -> driver::CUresult;
    green_destroy = cuGreenCtxDestroy: fn(driver::CUgreenCtx) -> driver::CUresult;
    green_resource = cuGreenCtxGetDevResource: fn(driver::CUgreenCtx, *mut driver::CUdevResource, driver::CUdevResourceType) -> driver::CUresult;
    green_stream_create = cuGreenCtxStreamCreate: fn(*mut driver::CUstream, driver::CUgreenCtx, c_uint, c_int) -> driver::CUresult;
    context_from_green = cuCtxFromGreenCtx: fn(*mut driver::CUcontext, driver::CUgreenCtx) -> driver::CUresult;
    context_current = cuCtxGetCurrent: fn(*mut driver::CUcontext) -> driver::CUresult;
    context_set_current = cuCtxSetCurrent: fn(driver::CUcontext) -> driver::CUresult;
    context_push = cuCtxPushCurrent_v2: fn(driver::CUcontext) -> driver::CUresult;
    context_pop = cuCtxPopCurrent_v2: fn(*mut driver::CUcontext) -> driver::CUresult;
    context_synchronize = cuCtxSynchronize: fn() -> driver::CUresult;
    stream_context = cuStreamGetCtx: fn(driver::CUstream, *mut driver::CUcontext) -> driver::CUresult;
    memory_info = cuMemGetInfo_v2: fn(*mut driver::size_t, *mut driver::size_t) -> driver::CUresult;
    allocate = cuMemAlloc_v2: fn(*mut driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    allocate_pitch = cuMemAllocPitch_v2: fn(*mut driver::CUdeviceptr, *mut driver::size_t, driver::size_t, driver::size_t, c_uint) -> driver::CUresult;
    allocate_managed = cuMemAllocManaged: fn(*mut driver::CUdeviceptr, driver::size_t, c_uint) -> driver::CUresult;
    allocate_async = cuMemAllocAsync: fn(*mut driver::CUdeviceptr, driver::size_t, driver::CUstream) -> driver::CUresult;
    allocate_from_pool = cuMemAllocFromPoolAsync: fn(*mut driver::CUdeviceptr, driver::size_t, driver::CUmemoryPool, driver::CUstream) -> driver::CUresult;
    free = cuMemFree_v2: fn(driver::CUdeviceptr) -> driver::CUresult;
    free_async = cuMemFreeAsync: fn(driver::CUdeviceptr, driver::CUstream) -> driver::CUresult;
    physical_create = cuMemCreate: fn(*mut driver::CUmemGenericAllocationHandle, driver::size_t, *const driver::CUmemAllocationProp, c_ulonglong) -> driver::CUresult;
    physical_release = cuMemRelease: fn(driver::CUmemGenericAllocationHandle) -> driver::CUresult;
    granularity = cuMemGetAllocationGranularity: fn(*mut driver::size_t, *const driver::CUmemAllocationProp, driver::CUmemAllocationGranularity_flags) -> driver::CUresult;
    set_access = cuMemSetAccess: fn(driver::CUdeviceptr, driver::size_t, *const driver::CUmemAccessDesc, driver::size_t) -> driver::CUresult;
    get_access = cuMemGetAccess: fn(*mut c_ulonglong, *const driver::CUmemLocation, driver::CUdeviceptr) -> driver::CUresult;
    reserve = cuMemAddressReserve: fn(*mut driver::CUdeviceptr, driver::size_t, driver::size_t, driver::CUdeviceptr, c_ulonglong) -> driver::CUresult;
    free_reservation = cuMemAddressFree: fn(driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    map = cuMemMap: fn(driver::CUdeviceptr, driver::size_t, driver::size_t, driver::CUmemGenericAllocationHandle, c_ulonglong) -> driver::CUresult;
    unmap = cuMemUnmap: fn(driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    pool_create = cuMemPoolCreate: fn(*mut driver::CUmemoryPool, *const driver::CUmemPoolProps) -> driver::CUresult;
    pool_set_access = cuMemPoolSetAccess: fn(driver::CUmemoryPool, *const driver::CUmemAccessDesc, driver::size_t) -> driver::CUresult;
    pool_get_access = cuMemPoolGetAccess: fn(*mut driver::CUmemAccess_flags, driver::CUmemoryPool, *mut driver::CUmemLocation) -> driver::CUresult;
    default_pool = cuMemGetDefaultMemPool: fn(*mut driver::CUmemoryPool, *mut driver::CUmemLocation, driver::CUmemAllocationType) -> driver::CUresult;
    get_pool = cuMemGetMemPool: fn(*mut driver::CUmemoryPool, *mut driver::CUmemLocation, driver::CUmemAllocationType) -> driver::CUresult;
    set_pool = cuMemSetMemPool: fn(*mut driver::CUmemLocation, driver::CUmemAllocationType, driver::CUmemoryPool) -> driver::CUresult;
    device_default_pool = cuDeviceGetDefaultMemPool: fn(*mut driver::CUmemoryPool, driver::CUdevice) -> driver::CUresult;
    device_pool = cuDeviceGetMemPool: fn(*mut driver::CUmemoryPool, driver::CUdevice) -> driver::CUresult;
    device_set_pool = cuDeviceSetMemPool: fn(driver::CUdevice, driver::CUmemoryPool) -> driver::CUresult;
    advise = cuMemAdvise_v2: fn(driver::CUdeviceptr, driver::size_t, driver::CUmem_advise, driver::CUmemLocation) -> driver::CUresult;
    prefetch = cuMemPrefetchAsync_v2: fn(driver::CUdeviceptr, driver::size_t, driver::CUmemLocation, c_uint, driver::CUstream) -> driver::CUresult;
    pointer_attribute = cuPointerGetAttribute: fn(*mut c_void, driver::CUpointer_attribute, driver::CUdeviceptr) -> driver::CUresult;
    pointer_attributes = cuPointerGetAttributes: fn(c_uint, *mut driver::CUpointer_attribute, *mut *mut c_void, driver::CUdeviceptr) -> driver::CUresult;
    kernel_attribute = cuKernelGetAttribute: fn(*mut c_int, driver::CUfunction_attribute, driver::CUkernel, driver::CUdevice) -> driver::CUresult;
    kernel_set_attribute = cuKernelSetAttribute: fn(driver::CUfunction_attribute, c_int, driver::CUkernel, driver::CUdevice) -> driver::CUresult;
    kernel_set_cache_config = cuKernelSetCacheConfig: fn(driver::CUkernel, driver::CUfunc_cache, driver::CUdevice) -> driver::CUresult;
    proc_address = cuGetProcAddress_v2: fn(*const c_char, *mut *mut c_void, c_int, driver::cuuint64_t, *mut driver::CUdriverProcAddressQueryResult) -> driver::CUresult;
    host_allocate = cuMemHostAlloc: fn(*mut *mut c_void, driver::size_t, c_uint) -> driver::CUresult;
    host_device_pointer = cuMemHostGetDevicePointer_v2: fn(*mut driver::CUdeviceptr, *mut c_void, c_uint) -> driver::CUresult;
    host_free = cuMemFreeHost: fn(*mut c_void) -> driver::CUresult;
    event_create = cuEventCreate: fn(*mut driver::CUevent, c_uint) -> driver::CUresult;
    event_record = cuEventRecord: fn(driver::CUevent, driver::CUstream) -> driver::CUresult;
    event_query = cuEventQuery: fn(driver::CUevent) -> driver::CUresult;
    event_destroy = cuEventDestroy_v2: fn(driver::CUevent) -> driver::CUresult;
    stream_wait_event = cuStreamWaitEvent: fn(driver::CUstream, driver::CUevent, c_uint) -> driver::CUresult;
    stream_synchronize = cuStreamSynchronize: fn(driver::CUstream) -> driver::CUresult;
    stream_destroy = cuStreamDestroy_v2: fn(driver::CUstream) -> driver::CUresult;
    stream_wait_value = cuStreamWaitValue32_v2: fn(driver::CUstream, driver::CUdeviceptr, driver::cuuint32_t, c_uint) -> driver::CUresult;
    stream_write_value = cuStreamWriteValue32_v2: fn(driver::CUstream, driver::CUdeviceptr, driver::cuuint32_t, c_uint) -> driver::CUresult;
    stream_is_capturing = cuStreamIsCapturing: fn(driver::CUstream, *mut driver::CUstreamCaptureStatus) -> driver::CUresult;
    stream_capture_info = cuStreamGetCaptureInfo_v3: fn(driver::CUstream, *mut driver::CUstreamCaptureStatus, *mut driver::cuuint64_t, *mut driver::CUgraph, *mut *const driver::CUgraphNode, *mut *const driver::CUgraphEdgeData, *mut driver::size_t) -> driver::CUresult;
    user_object_create = cuUserObjectCreate: fn(*mut driver::CUuserObject, *mut c_void, driver::CUhostFn, c_uint, c_uint) -> driver::CUresult;
    user_object_release = cuUserObjectRelease: fn(driver::CUuserObject, c_uint) -> driver::CUresult;
    graph_retain_user_object = cuGraphRetainUserObject: fn(driver::CUgraph, driver::CUuserObject, c_uint, c_uint) -> driver::CUresult;
    copy_async = cuMemcpyAsync: fn(driver::CUdeviceptr, driver::CUdeviceptr, driver::size_t, driver::CUstream) -> driver::CUresult;
    copy_to_device = cuMemcpyHtoD_v2: fn(driver::CUdeviceptr, *const c_void, driver::size_t) -> driver::CUresult;
    set_32 = cuMemsetD32Async: fn(driver::CUdeviceptr, c_uint, driver::size_t, driver::CUstream) -> driver::CUresult;
    set_16 = cuMemsetD16Async: fn(driver::CUdeviceptr, c_ushort, driver::size_t, driver::CUstream) -> driver::CUresult;
    set_8 = cuMemsetD8Async: fn(driver::CUdeviceptr, c_uchar, driver::size_t, driver::CUstream) -> driver::CUresult;
    module_load = cuModuleLoadData: fn(*mut driver::CUmodule, *const c_void) -> driver::CUresult;
    module_function = cuModuleGetFunction: fn(*mut driver::CUfunction, driver::CUmodule, *const c_char) -> driver::CUresult;
    launch = cuLaunchKernel: fn(driver::CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, driver::CUstream, *mut *mut c_void, *mut *mut c_void) -> driver::CUresult;
});

real_functions!(Runtime {
    device_properties = cudaGetDeviceProperties: fn(*mut runtime::cudaDeviceProp, c_int) -> runtime::cudaError_t;
    malloc = cudaMalloc: fn(*mut *mut c_void, driver::size_t) -> runtime::cudaError_t;
    malloc_pitch = cudaMallocPitch: fn(*mut *mut c_void, *mut driver::size_t, driver::size_t, driver::size_t) -> runtime::cudaError_t;
    malloc_3d = cudaMalloc3D: fn(*mut runtime::cudaPitchedPtr, runtime::cudaExtent) -> runtime::cudaError_t;
    malloc_managed = cudaMallocManaged: fn(*mut *mut c_void, driver::size_t, c_uint) -> runtime::cudaError_t;
    malloc_async = cudaMallocAsync: fn(*mut *mut c_void, driver::size_t, runtime::cudaStream_t) -> runtime::cudaError_t;
    malloc_from_pool = cudaMallocFromPoolAsync: fn(*mut *mut c_void, driver::size_t, driver::CUmemoryPool, runtime::cudaStream_t) -> runtime::cudaError_t;
    free = cudaFree: fn(*mut c_void) -> runtime::cudaError_t;
    free_async = cudaFreeAsync: fn(*mut c_void, runtime::cudaStream_t) -> runtime::cudaError_t;
    memcpy = cudaMemcpy: fn(*mut c_void, *const c_void, driver::size_t, runtime::cudaMemcpyKind) -> runtime::cudaError_t;
    memcpy_async = cudaMemcpyAsync: fn(*mut c_void, *const c_void, driver::size_t, runtime::cudaMemcpyKind, runtime::cudaStream_t) -> runtime::cudaError_t;
    pointer_attributes = cudaPointerGetAttributes: fn(*mut runtime::cudaPointerAttributes, *const c_void) -> runtime::cudaError_t;
    device_default_pool = cudaDeviceGetDefaultMemPool: fn(*mut driver::CUmemoryPool, c_int) -> runtime::cudaError_t;
    device_pool = cudaDeviceGetMemPool: fn(*mut driver::CUmemoryPool, c_int) -> runtime::cudaError_t;
    device_set_pool = cudaDeviceSetMemPool: fn(c_int, driver::CUmemoryPool) -> runtime::cudaError_t;
    driver_entry_point = cudaGetDriverEntryPoint: fn(*const c_char, *mut *mut c_void, c_ulonglong, *mut runtime::cudaDriverEntryPointQueryResult) -> runtime::cudaError_t;
    driver_entry_point_by_version = cudaGetDriverEntryPointByVersion: fn(*const c_char, *mut *mut c_void, c_uint, c_ulonglong, *mut runtime::cudaDriverEntryPointQueryResult) -> runtime::cudaError_t;
    graph_add_allocation = cudaGraphAddMemAllocNode: fn(*mut runtime::cudaGraphNode_t, runtime::cudaGraph_t, *const runtime::cudaGraphNode_t, driver::size_t, *mut runtime::cudaMemAllocNodeParams) -> runtime::cudaError_t;
});
