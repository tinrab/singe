use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulonglong, c_ushort, c_void};

use singe_cuda_sys::{
    driver::{
        CUcontext, CUdevResource, CUdevResourceDesc, CUdevResourceType, CUdevice,
        CUdevice_attribute, CUdeviceptr, CUdriverProcAddressQueryResult, CUevent, CUfunc_cache,
        CUfunction, CUfunction_attribute, CUgraph, CUgraphEdgeData, CUgraphNode, CUgreenCtx,
        CUhostFn, CUkernel, CUmem_advise, CUmemAccess_flags, CUmemAccessDesc,
        CUmemAllocationGranularity_flags, CUmemAllocationProp, CUmemAllocationType,
        CUmemGenericAllocationHandle, CUmemLocation, CUmemPoolProps, CUmemoryPool, CUmodule,
        CUpointer_attribute, CUresult, CUstream, CUstreamCaptureStatus, CUuserObject, CUuuid,
        cuuint32_t, cuuint64_t, size_t,
    },
    runtime::{
        cudaDeviceProp, cudaDriverEntryPointQueryResult, cudaError_t, cudaExtent, cudaGraph_t,
        cudaGraphNode_t, cudaMemAllocNodeParams, cudaMemcpyKind, cudaPitchedPtr,
        cudaPointerAttributes, cudaStream_t,
    },
};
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
    init = cuInit: fn(c_uint) -> CUresult;
    device_get = cuDeviceGet: fn(*mut CUdevice, c_int) -> CUresult;
    device_name = cuDeviceGetName: fn(*mut c_char, c_int, CUdevice) -> CUresult;
    device_uuid = cuDeviceGetUuid_v2: fn(*mut CUuuid, CUdevice) -> CUresult;
    device_attribute = cuDeviceGetAttribute: fn(*mut c_int, CUdevice_attribute, CUdevice) -> CUresult;
    primary_retain = cuDevicePrimaryCtxRetain: fn(*mut CUcontext, CUdevice) -> CUresult;
    device_resource = cuDeviceGetDevResource: fn(CUdevice, *mut CUdevResource, CUdevResourceType) -> CUresult;
    split_by_count = cuDevSmResourceSplitByCount: fn(*mut CUdevResource, *mut c_uint, *const CUdevResource, *mut CUdevResource, c_uint, c_uint) -> CUresult;
    generate_description = cuDevResourceGenerateDesc: fn(*mut CUdevResourceDesc, *mut CUdevResource, c_uint) -> CUresult;
    green_create = cuGreenCtxCreate: fn(*mut CUgreenCtx, CUdevResourceDesc, CUdevice, c_uint) -> CUresult;
    green_destroy = cuGreenCtxDestroy: fn(CUgreenCtx) -> CUresult;
    green_resource = cuGreenCtxGetDevResource: fn(CUgreenCtx, *mut CUdevResource, CUdevResourceType) -> CUresult;
    green_stream_create = cuGreenCtxStreamCreate: fn(*mut CUstream, CUgreenCtx, c_uint, c_int) -> CUresult;
    context_from_green = cuCtxFromGreenCtx: fn(*mut CUcontext, CUgreenCtx) -> CUresult;
    context_current = cuCtxGetCurrent: fn(*mut CUcontext) -> CUresult;
    context_set_current = cuCtxSetCurrent: fn(CUcontext) -> CUresult;
    context_push = cuCtxPushCurrent_v2: fn(CUcontext) -> CUresult;
    context_pop = cuCtxPopCurrent_v2: fn(*mut CUcontext) -> CUresult;
    context_synchronize = cuCtxSynchronize: fn() -> CUresult;
    stream_context = cuStreamGetCtx: fn(CUstream, *mut CUcontext) -> CUresult;
    memory_info = cuMemGetInfo_v2: fn(*mut size_t, *mut size_t) -> CUresult;
    allocate = cuMemAlloc_v2: fn(*mut CUdeviceptr, size_t) -> CUresult;
    allocate_pitch = cuMemAllocPitch_v2: fn(*mut CUdeviceptr, *mut size_t, size_t, size_t, c_uint) -> CUresult;
    allocate_managed = cuMemAllocManaged: fn(*mut CUdeviceptr, size_t, c_uint) -> CUresult;
    allocate_async = cuMemAllocAsync: fn(*mut CUdeviceptr, size_t, CUstream) -> CUresult;
    allocate_from_pool = cuMemAllocFromPoolAsync: fn(*mut CUdeviceptr, size_t, CUmemoryPool, CUstream) -> CUresult;
    free = cuMemFree_v2: fn(CUdeviceptr) -> CUresult;
    free_async = cuMemFreeAsync: fn(CUdeviceptr, CUstream) -> CUresult;
    physical_create = cuMemCreate: fn(*mut CUmemGenericAllocationHandle, size_t, *const CUmemAllocationProp, c_ulonglong) -> CUresult;
    physical_release = cuMemRelease: fn(CUmemGenericAllocationHandle) -> CUresult;
    granularity = cuMemGetAllocationGranularity: fn(*mut size_t, *const CUmemAllocationProp, CUmemAllocationGranularity_flags) -> CUresult;
    set_access = cuMemSetAccess: fn(CUdeviceptr, size_t, *const CUmemAccessDesc, size_t) -> CUresult;
    get_access = cuMemGetAccess: fn(*mut c_ulonglong, *const CUmemLocation, CUdeviceptr) -> CUresult;
    reserve = cuMemAddressReserve: fn(*mut CUdeviceptr, size_t, size_t, CUdeviceptr, c_ulonglong) -> CUresult;
    free_reservation = cuMemAddressFree: fn(CUdeviceptr, size_t) -> CUresult;
    map = cuMemMap: fn(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, c_ulonglong) -> CUresult;
    unmap = cuMemUnmap: fn(CUdeviceptr, size_t) -> CUresult;
    pool_create = cuMemPoolCreate: fn(*mut CUmemoryPool, *const CUmemPoolProps) -> CUresult;
    pool_set_access = cuMemPoolSetAccess: fn(CUmemoryPool, *const CUmemAccessDesc, size_t) -> CUresult;
    pool_get_access = cuMemPoolGetAccess: fn(*mut CUmemAccess_flags, CUmemoryPool, *mut CUmemLocation) -> CUresult;
    default_pool = cuMemGetDefaultMemPool: fn(*mut CUmemoryPool, *mut CUmemLocation, CUmemAllocationType) -> CUresult;
    get_pool = cuMemGetMemPool: fn(*mut CUmemoryPool, *mut CUmemLocation, CUmemAllocationType) -> CUresult;
    set_pool = cuMemSetMemPool: fn(*mut CUmemLocation, CUmemAllocationType, CUmemoryPool) -> CUresult;
    device_default_pool = cuDeviceGetDefaultMemPool: fn(*mut CUmemoryPool, CUdevice) -> CUresult;
    device_pool = cuDeviceGetMemPool: fn(*mut CUmemoryPool, CUdevice) -> CUresult;
    device_set_pool = cuDeviceSetMemPool: fn(CUdevice, CUmemoryPool) -> CUresult;
    advise = cuMemAdvise_v2: fn(CUdeviceptr, size_t, CUmem_advise, CUmemLocation) -> CUresult;
    prefetch = cuMemPrefetchAsync_v2: fn(CUdeviceptr, size_t, CUmemLocation, c_uint, CUstream) -> CUresult;
    pointer_attribute = cuPointerGetAttribute: fn(*mut c_void, CUpointer_attribute, CUdeviceptr) -> CUresult;
    pointer_attributes = cuPointerGetAttributes: fn(c_uint, *mut CUpointer_attribute, *mut *mut c_void, CUdeviceptr) -> CUresult;
    kernel_attribute = cuKernelGetAttribute: fn(*mut c_int, CUfunction_attribute, CUkernel, CUdevice) -> CUresult;
    kernel_set_attribute = cuKernelSetAttribute: fn(CUfunction_attribute, c_int, CUkernel, CUdevice) -> CUresult;
    kernel_set_cache_config = cuKernelSetCacheConfig: fn(CUkernel, CUfunc_cache, CUdevice) -> CUresult;
    proc_address = cuGetProcAddress_v2: fn(*const c_char, *mut *mut c_void, c_int, cuuint64_t, *mut CUdriverProcAddressQueryResult) -> CUresult;
    host_allocate = cuMemHostAlloc: fn(*mut *mut c_void, size_t, c_uint) -> CUresult;
    host_device_pointer = cuMemHostGetDevicePointer_v2: fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult;
    host_free = cuMemFreeHost: fn(*mut c_void) -> CUresult;
    event_create = cuEventCreate: fn(*mut CUevent, c_uint) -> CUresult;
    event_record = cuEventRecord: fn(CUevent, CUstream) -> CUresult;
    event_query = cuEventQuery: fn(CUevent) -> CUresult;
    event_destroy = cuEventDestroy_v2: fn(CUevent) -> CUresult;
    stream_wait_event = cuStreamWaitEvent: fn(CUstream, CUevent, c_uint) -> CUresult;
    stream_synchronize = cuStreamSynchronize: fn(CUstream) -> CUresult;
    stream_destroy = cuStreamDestroy_v2: fn(CUstream) -> CUresult;
    stream_wait_value = cuStreamWaitValue32_v2: fn(CUstream, CUdeviceptr, cuuint32_t, c_uint) -> CUresult;
    stream_write_value = cuStreamWriteValue32_v2: fn(CUstream, CUdeviceptr, cuuint32_t, c_uint) -> CUresult;
    stream_is_capturing = cuStreamIsCapturing: fn(CUstream, *mut CUstreamCaptureStatus) -> CUresult;
    stream_capture_info = cuStreamGetCaptureInfo_v3: fn(CUstream, *mut CUstreamCaptureStatus, *mut cuuint64_t, *mut CUgraph, *mut *const CUgraphNode, *mut *const CUgraphEdgeData, *mut size_t) -> CUresult;
    user_object_create = cuUserObjectCreate: fn(*mut CUuserObject, *mut c_void, CUhostFn, c_uint, c_uint) -> CUresult;
    user_object_release = cuUserObjectRelease: fn(CUuserObject, c_uint) -> CUresult;
    graph_retain_user_object = cuGraphRetainUserObject: fn(CUgraph, CUuserObject, c_uint, c_uint) -> CUresult;
    copy_async = cuMemcpyAsync: fn(CUdeviceptr, CUdeviceptr, size_t, CUstream) -> CUresult;
    copy_to_device = cuMemcpyHtoD_v2: fn(CUdeviceptr, *const c_void, size_t) -> CUresult;
    set_32 = cuMemsetD32Async: fn(CUdeviceptr, c_uint, size_t, CUstream) -> CUresult;
    set_16 = cuMemsetD16Async: fn(CUdeviceptr, c_ushort, size_t, CUstream) -> CUresult;
    set_8 = cuMemsetD8Async: fn(CUdeviceptr, c_uchar, size_t, CUstream) -> CUresult;
    module_load = cuModuleLoadData: fn(*mut CUmodule, *const c_void) -> CUresult;
    module_function = cuModuleGetFunction: fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
    launch = cuLaunchKernel: fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void) -> CUresult;
});

real_functions!(Runtime {
    device_properties = cudaGetDeviceProperties: fn(*mut cudaDeviceProp, c_int) -> cudaError_t;
    malloc = cudaMalloc: fn(*mut *mut c_void, size_t) -> cudaError_t;
    malloc_pitch = cudaMallocPitch: fn(*mut *mut c_void, *mut size_t, size_t, size_t) -> cudaError_t;
    malloc_3d = cudaMalloc3D: fn(*mut cudaPitchedPtr, cudaExtent) -> cudaError_t;
    malloc_managed = cudaMallocManaged: fn(*mut *mut c_void, size_t, c_uint) -> cudaError_t;
    malloc_async = cudaMallocAsync: fn(*mut *mut c_void, size_t, cudaStream_t) -> cudaError_t;
    malloc_from_pool = cudaMallocFromPoolAsync: fn(*mut *mut c_void, size_t, CUmemoryPool, cudaStream_t) -> cudaError_t;
    free = cudaFree: fn(*mut c_void) -> cudaError_t;
    free_async = cudaFreeAsync: fn(*mut c_void, cudaStream_t) -> cudaError_t;
    memcpy = cudaMemcpy: fn(*mut c_void, *const c_void, size_t, cudaMemcpyKind) -> cudaError_t;
    memcpy_async = cudaMemcpyAsync: fn(*mut c_void, *const c_void, size_t, cudaMemcpyKind, cudaStream_t) -> cudaError_t;
    pointer_attributes = cudaPointerGetAttributes: fn(*mut cudaPointerAttributes, *const c_void) -> cudaError_t;
    device_default_pool = cudaDeviceGetDefaultMemPool: fn(*mut CUmemoryPool, c_int) -> cudaError_t;
    device_pool = cudaDeviceGetMemPool: fn(*mut CUmemoryPool, c_int) -> cudaError_t;
    device_set_pool = cudaDeviceSetMemPool: fn(c_int, CUmemoryPool) -> cudaError_t;
    driver_entry_point = cudaGetDriverEntryPoint: fn(*const c_char, *mut *mut c_void, c_ulonglong, *mut cudaDriverEntryPointQueryResult) -> cudaError_t;
    driver_entry_point_by_version = cudaGetDriverEntryPointByVersion: fn(*const c_char, *mut *mut c_void, c_uint, c_ulonglong, *mut cudaDriverEntryPointQueryResult) -> cudaError_t;
    graph_add_allocation = cudaGraphAddMemAllocNode: fn(*mut cudaGraphNode_t, cudaGraph_t, *const cudaGraphNode_t, size_t, *mut cudaMemAllocNodeParams) -> cudaError_t;
});
