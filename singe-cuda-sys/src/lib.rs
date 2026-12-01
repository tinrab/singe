//! Low-level FFI bindings for the CUDA driver and runtime APIs, NVRTC, NVVM, nvJitLink, NVTX, and the CUDA profiler.
//!
//! Most users want the safe crate, `singe-cuda`.
//!
//! # Bindings
//!
//! | Binds                                   | Header               | Module            | Feature          |
//! | --------------------------------------- | -------------------- | ----------------- | ---------------- |
//! | The CUDA driver API                     | `cuda.h`             | [`driver`]        | `driver_13_4`    |
//! | The CUDA runtime API                    | `cuda_runtime_api.h` | [`runtime`]       | `runtime_13_4`   |
//! | CUDA profiler start and stop            | `cudaProfiler.h`     | [`profiler`]      | `driver_13_4`    |
//! | Data types shared by the CUDA libraries | `library_types.h`    | [`library_types`] | `runtime_13_4`   |
//! | NVRTC, which compiles CUDA C++          | `nvrtc.h`            | [`nvrtc`]         | `nvrtc_13_4`     |
//! | NVVM, which compiles NVVM IR            | `nvvm.h`             | [`nvvm`]          | `nvvm_13_4`      |
//! | nvJitLink, which links device code      | `nvJitLink.h`        | [`nvjitlink`]     | `nvjitlink_13_4` |
//! | NVTX annotations                        | `nvToolsExt.h`       | [`nvtx`]          | `nvtx_3`         |
//!
//! Every feature is on by default.
//! The bindings are generated with bindgen from the CUDA 13.4 and NVTX 3 headers.
//!
//! # Loading
//!
//! Nothing links at build time.
//! [`singe_loader`] loads each library on the first call of one of its functions, or up front with [`load_driver`], [`load_runtime`], [`load_nvrtc`], [`load_nvvm`], [`load_nvjitlink`], or [`load_nvtx`].
//! When a library or one of its symbols is missing, a function that returns a status returns an error status, and [`take_absence`] reports what was missing.
//! A function without a status returns zero, null, or nothing instead.
//! [`provide_driver`] and [`provide_runtime`] serve the driver and runtime from an in-process implementation instead, such as `singe-cuda-emulator`.
#![allow(
    deprecated,
    non_camel_case_types,
    non_snake_case,
    unnecessary_transmutes,
    unused_imports,
    unused_qualifications,
    non_upper_case_globals,
    unsafe_op_in_unsafe_fn,
    unpredictable_function_pointer_comparisons,
    missing_debug_implementations,
    unnameable_types,
    unreachable_pub,
    clippy::correctness,
    clippy::suspicious,
    clippy::complexity,
    clippy::perf,
    clippy::style,
    clippy::absolute_paths,
    clippy::pedantic,
    clippy::nursery,
    clippy::undocumented_unsafe_blocks,
    reason = "generated bindings preserve upstream ABI conventions and documentation"
)]

#[cfg(not(any(
    feature = "driver_13_4",
    feature = "runtime_13_4",
    feature = "nvrtc_13_4",
    feature = "nvvm_13_4",
    feature = "nvtx_3",
    feature = "nvjitlink_13_4"
)))]
compile_error!("singe-cuda-sys requires a version feature, such as `driver_13_4`");

#[cfg(feature = "driver")]
/// CUDA Driver API declarations for contexts, memory, kernels, and graphs.
pub mod driver {

    #[cfg(feature = "driver_13_4")]
    include!("driver_sys_13040.rs");

    #[cfg(feature = "driver_13_4")]
    pub use self::{
        cuArray3DCreate_v2 as cuArray3DCreate, cuArray3DGetDescriptor_v2 as cuArray3DGetDescriptor,
        cuArrayCreate_v2 as cuArrayCreate, cuArrayGetDescriptor_v2 as cuArrayGetDescriptor,
        cuCtxCreate_v4 as cuCtxCreate, cuCtxDestroy_v2 as cuCtxDestroy,
        cuCtxPopCurrent_v2 as cuCtxPopCurrent, cuCtxPushCurrent_v2 as cuCtxPushCurrent,
        cuDeviceGetUuid_v2 as cuDeviceGetUuid,
        cuDevicePrimaryCtxRelease_v2 as cuDevicePrimaryCtxRelease,
        cuDevicePrimaryCtxReset_v2 as cuDevicePrimaryCtxReset,
        cuDevicePrimaryCtxSetFlags_v2 as cuDevicePrimaryCtxSetFlags,
        cuDeviceTotalMem_v2 as cuDeviceTotalMem, cuEventDestroy_v2 as cuEventDestroy,
        cuEventElapsedTime_v2 as cuEventElapsedTime, cuGetProcAddress_v2 as cuGetProcAddress,
        cuGraphAddDependencies_v2 as cuGraphAddDependencies,
        cuGraphAddKernelNode_v2 as cuGraphAddKernelNode, cuGraphAddNode_v2 as cuGraphAddNode,
        cuGraphExecKernelNodeSetParams_v2 as cuGraphExecKernelNodeSetParams,
        cuGraphExecUpdate_v2 as cuGraphExecUpdate, cuGraphGetEdges_v2 as cuGraphGetEdges,
        cuGraphKernelNodeGetParams_v2 as cuGraphKernelNodeGetParams,
        cuGraphKernelNodeSetParams_v2 as cuGraphKernelNodeSetParams,
        cuGraphNodeGetDependencies_v2 as cuGraphNodeGetDependencies,
        cuGraphNodeGetDependentNodes_v2 as cuGraphNodeGetDependentNodes,
        cuGraphRemoveDependencies_v2 as cuGraphRemoveDependencies,
        cuGraphicsResourceGetMappedPointer_v2 as cuGraphicsResourceGetMappedPointer,
        cuGraphicsResourceSetMapFlags_v2 as cuGraphicsResourceSetMapFlags,
        cuIpcOpenMemHandle_v2 as cuIpcOpenMemHandle, cuLinkAddData_v2 as cuLinkAddData,
        cuLinkAddFile_v2 as cuLinkAddFile, cuLinkCreate_v2 as cuLinkCreate,
        cuMemAdvise_v2 as cuMemAdvise, cuMemAlloc_v2 as cuMemAlloc,
        cuMemAllocHost_v2 as cuMemAllocHost, cuMemAllocPitch_v2 as cuMemAllocPitch,
        cuMemFree_v2 as cuMemFree, cuMemGetAddressRange_v2 as cuMemGetAddressRange,
        cuMemGetInfo_v2 as cuMemGetInfo, cuMemHostGetDevicePointer_v2 as cuMemHostGetDevicePointer,
        cuMemHostRegister_v2 as cuMemHostRegister, cuMemPrefetchAsync_v2 as cuMemPrefetchAsync,
        cuMemcpy2D_v2 as cuMemcpy2D, cuMemcpy2DAsync_v2 as cuMemcpy2DAsync,
        cuMemcpy2DUnaligned_v2 as cuMemcpy2DUnaligned, cuMemcpy3D_v2 as cuMemcpy3D,
        cuMemcpy3DAsync_v2 as cuMemcpy3DAsync, cuMemcpy3DBatchAsync_v2 as cuMemcpy3DBatchAsync,
        cuMemcpyAtoA_v2 as cuMemcpyAtoA, cuMemcpyAtoD_v2 as cuMemcpyAtoD,
        cuMemcpyAtoH_v2 as cuMemcpyAtoH, cuMemcpyAtoHAsync_v2 as cuMemcpyAtoHAsync,
        cuMemcpyBatchAsync_v2 as cuMemcpyBatchAsync, cuMemcpyDtoA_v2 as cuMemcpyDtoA,
        cuMemcpyDtoD_v2 as cuMemcpyDtoD, cuMemcpyDtoDAsync_v2 as cuMemcpyDtoDAsync,
        cuMemcpyDtoH_v2 as cuMemcpyDtoH, cuMemcpyDtoHAsync_v2 as cuMemcpyDtoHAsync,
        cuMemcpyHtoA_v2 as cuMemcpyHtoA, cuMemcpyHtoAAsync_v2 as cuMemcpyHtoAAsync,
        cuMemcpyHtoD_v2 as cuMemcpyHtoD, cuMemcpyHtoDAsync_v2 as cuMemcpyHtoDAsync,
        cuMemsetD2D8_v2 as cuMemsetD2D8, cuMemsetD2D16_v2 as cuMemsetD2D16,
        cuMemsetD2D32_v2 as cuMemsetD2D32, cuMemsetD8_v2 as cuMemsetD8,
        cuMemsetD16_v2 as cuMemsetD16, cuMemsetD32_v2 as cuMemsetD32,
        cuModuleGetGlobal_v2 as cuModuleGetGlobal, cuStreamBatchMemOp_v2 as cuStreamBatchMemOp,
        cuStreamBeginCapture_v2 as cuStreamBeginCapture, cuStreamDestroy_v2 as cuStreamDestroy,
        cuStreamGetCaptureInfo_v3 as cuStreamGetCaptureInfo,
        cuStreamUpdateCaptureDependencies_v2 as cuStreamUpdateCaptureDependencies,
        cuStreamWaitValue32_v2 as cuStreamWaitValue32,
        cuStreamWaitValue64_v2 as cuStreamWaitValue64,
        cuStreamWriteValue32_v2 as cuStreamWriteValue32,
        cuStreamWriteValue64_v2 as cuStreamWriteValue64,
        cuTexRefSetAddress2D_v3 as cuTexRefSetAddress2D,
    };
}

#[cfg(feature = "driver")]
/// CUDA profiler start and stop declarations.
pub mod profiler {
    #[cfg(feature = "driver_13_4")]
    include!("profiler_sys_13040.rs");
}

/// Scalar data types and library property enums shared by NVIDIA libraries.
pub mod library_types {

    #[cfg(feature = "runtime_13_4")]
    include!("library_types_sys_13040.rs");
}

/// CUDA runtime linking library.
#[cfg(feature = "nvjitlink_13_4")]
pub mod nvjitlink {
    include!("nvjitlink_sys_13040.rs");
}

#[cfg(feature = "nvrtc")]
/// NVRTC runtime compilation declarations.
pub mod nvrtc {

    #[cfg(feature = "nvrtc_13_4")]
    include!("nvrtc_sys_13040.rs");
}

#[cfg(feature = "nvvm")]
/// NVVM IR compilation and version-query declarations.
pub mod nvvm {

    #[cfg(feature = "nvvm_13_4")]
    include!("nvvm_sys_13040.rs");
}

#[cfg(feature = "nvtx")]
/// NVTX event annotation declarations.
pub mod nvtx {

    #[cfg(feature = "nvtx_3")]
    include!("nvtx_sys_3.rs");
}

#[cfg(feature = "runtime")]
/// CUDA Runtime API declarations and driver-compatible handle aliases.
pub mod runtime {

    // These types have type definitions in `driver_types.h`.
    #[cfg(feature = "driver_13_4")]
    #[rustfmt::skip]
    pub use crate::driver::{
        // --- Core handles & pointers ---
        cudaError_enum as cudaError_t,
        CUevent as cudaEvent_t,
        CUfunction as cudaFunction_t,
        CUstream as cudaStream_t,
        CUuuid as cudaUUID_t,
        CUuserObject as cudaUserObject_t,

        // --- Array & memory Types ---
        CUarray as cudaArray_t,
        CUmipmappedArray as cudaMipmappedArray_t,
        CUmemoryPool as cudaMemPool_t,

        // --- Texture & surface types ---
        CUgraphicsResource as cudaGraphicsResource_t,

        // --- Memory/semaphore types ---
        CUexternalMemory as cudaExternalMemory_t,
        CUexternalSemaphore as cudaExternalSemaphore_t,

        // --- Graph types ---
        CUgraph as cudaGraph_t,
        CUgraphNode as cudaGraphNode_t,
        CUgraphExec as cudaGraphExec_t,

        CUkernel as cudaKernel_t,
        CUlibrary as cudaLibrary_t,
        CUgraphConditionalHandle as cudaGraphConditionalHandle,
        CUasyncCallbackHandle as cudaAsyncCallbackHandle_t,
    };

    // These types are defined both in `driver_types.h` and `cuda.h` and might not be interchangeable.
    // Types of different layouts should not be imported here.
    #[cfg(feature = "driver_13_4")]
    #[rustfmt::skip]
    pub use crate::driver::{
        // --- Core Handles & Pointers ---
        CUflushGPUDirectRDMAWritesScope as cudaFlushGPUDirectRDMAWritesScope,
        CUflushGPUDirectRDMAWritesTarget as cudaFlushGPUDirectRDMAWritesTarget,

        // --- Array & memory Types ---
        CUDA_MEMSET_NODE_PARAMS as cudaMemsetParams,
        CUDA_HOST_NODE_PARAMS as cudaHostNodeParams,
        CUDA_EXT_SEM_SIGNAL_NODE_PARAMS as cudaExternalSemaphoreSignalNodeParams,
        CUDA_EXT_SEM_WAIT_NODE_PARAMS as cudaExternalSemaphoreWaitNodeParams,
        CUDA_MEM_ALLOC_NODE_PARAMS as cudaMemAllocNodeParams,
        CUDA_ARRAY_MEMORY_REQUIREMENTS as cudaArrayMemoryRequirements,
        CUDA_ARRAY_SPARSE_PROPERTIES as cudaArraySparseProperties,
        CUDA_MEMCPY3D_BATCH_OP as cudaMemcpy3DBatchOp,

        CUmemcpyAttributes as cudaMemcpyAttributes,
        CUmemPoolProps as cudaMemPoolProps,
        CUmemPoolPtrExportData as cudaMemPoolPtrExportData,
        CUmemAllocationHandleType as cudaMemAllocationHandleType,
        CUmemPool_attribute as cudaMemPoolAttr,
        CUsharedconfig as cudaSharedMemConfig,
        CUmemLocation as cudaMemLocation,
        CUmemAccessDesc as cudaMemAccessDesc,
        CUmem_range_attribute as cudaMemRangeAttribute,
        CUmem_advise as cudaMemoryAdvise,
        CUmemAccess_flags as cudaMemAccessFlags,

        // --- IPC Types ---
        CUipcEventHandle as cudaIpcEventHandle_t,
        CUipcMemHandle as cudaIpcMemHandle_t,

        // --- Graph Types ---
        CUgraphExecUpdateResult as cudaGraphExecUpdateResult,
        CUgraphMem_attribute as cudaGraphMemAttributeType,
        CUgraphNodeType as cudaGraphNodeType,
        CUgraphEdgeData as cudaGraphEdgeData,

        CUgraphNodeParams as cudaGraphNodeParams,
        CUgraphExecUpdateResultInfo as cudaGraphExecUpdateResultInfo,
        CUDA_GRAPH_INSTANTIATE_PARAMS as cudaGraphInstantiateParams,

        // --- Function Pointer Types ---
        CUhostFn as cudaHostFn_t,
        CUasyncCallback as cudaAsyncCallback,

        // --- Enums ---
        CUdevice_attribute as cudaDeviceAttr,
        CUfunction_attribute as cudaFuncAttribute,
        CUjit_option as cudaJitOption,
        CUdevice_P2PAttribute as cudaDeviceP2PAttr,
        CUlibraryOption as cudaLibraryOption,
        CUdriverProcAddressQueryResult as cudaDriverEntryPointQueryResult,

        // --- Other types ---
        CUfunc_cache as cudaFuncCache,
        CUstreamCaptureMode as cudaStreamCaptureMode,
        CUstreamCaptureStatus as cudaStreamCaptureStatus,
        // CUextent3D as cudaExtent,
    };

    /// Pointer to a CUDA array handle in this runtime binding.
    pub type cudaArray_const_t = *const crate::driver::CUarray;

    /// Pointer to an immutable native CUDA mipmapped-array object.
    pub type cudaMipmappedArray_const_t = *const crate::driver::CUmipmappedArray_st;

    /// Stream capture status used by graph recapture operations.
    pub type cudaGraphRecaptureStatus = cudaStreamCaptureStatus;

    #[cfg(feature = "runtime_13_4")]
    include!("driver_types_sys_13040.rs");

    #[cfg(feature = "runtime_13_4")]
    include!("runtime_sys_13040.rs");
}

pub use singe_loader::{Absence, LoadError, Provider, take_absence};

static DRIVER: singe_loader::Library = singe_loader::Library::cuda_driver();

/// Loads the CUDA driver now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_driver() -> Result<(), LoadError> {
    DRIVER.load()
}

/// Serves the CUDA driver's functions from `provider`, such as an emulator, instead of loading the driver.
///
/// # Errors
///
/// Returns [`LoadError::AlreadyLoaded`] if a driver function was already called or the driver was already provided.
pub fn provide_driver(provider: Provider) -> Result<(), LoadError> {
    DRIVER.provide(provider)
}

#[must_use]
pub fn is_driver_resolved() -> bool {
    DRIVER.is_resolved()
}

static RUNTIME: singe_loader::Library = singe_loader::Library::cuda_runtime();

/// Loads the CUDA runtime now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_runtime() -> Result<(), LoadError> {
    RUNTIME.load()
}

/// Serves the CUDA runtime's functions from `provider`, such as an emulator, instead of loading the runtime.
///
/// # Errors
///
/// Returns [`LoadError::AlreadyLoaded`] if a runtime function was already called or the runtime was already provided.
pub fn provide_runtime(provider: Provider) -> Result<(), LoadError> {
    RUNTIME.provide(provider)
}

#[must_use]
pub fn is_runtime_resolved() -> bool {
    RUNTIME.is_resolved()
}

static NVRTC: singe_loader::Library = singe_loader::Library::nvrtc();

/// Loads NVRTC now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_nvrtc() -> Result<(), LoadError> {
    NVRTC.load()
}

/// Returns the path of each NVRTC file, loading NVRTC first if it is not loaded yet.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn nvrtc_paths() -> Result<Vec<std::path::PathBuf>, LoadError> {
    NVRTC.paths()
}

static NVJITLINK: singe_loader::Library = singe_loader::Library::nvjitlink();

/// Loads nvJitLink now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_nvjitlink() -> Result<(), LoadError> {
    NVJITLINK.load()
}

static NVVM: singe_loader::Library = singe_loader::Library::nvvm();

/// Loads NVVM now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_nvvm() -> Result<(), LoadError> {
    NVVM.load()
}

static NVTX: singe_loader::Library = singe_loader::Library::nvtx();

/// Loads NVTX now, instead of on the first call of one of its functions.
///
/// # Errors
///
/// Returns an error if the library has no files on this platform or one of its files would not load.
pub fn load_nvtx() -> Result<(), LoadError> {
    NVTX.load()
}

#[cfg(feature = "driver_13_4")]
singe_loader::missing_status!(
    driver::CUresult,
    library: driver::CUresult::CUDA_ERROR_SHARED_OBJECT_INIT_FAILED,
    symbol: driver::CUresult::CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND,
);

#[cfg(feature = "runtime_13_4")]
impl singe_loader::Missing for runtime::cudaChannelFormatDesc {
    fn missing(_: singe_loader::Absence) -> Self {
        Self {
            x: 0,
            y: 0,
            z: 0,
            w: 0,
            f: runtime::cudaChannelFormatKind::cudaChannelFormatKindSigned,
        }
    }
}

#[cfg(feature = "nvrtc_13_4")]
singe_loader::missing_status!(
    nvrtc::nvrtcResult,
    library: nvrtc::nvrtcResult::NVRTC_ERROR_INTERNAL_ERROR,
    symbol: nvrtc::nvrtcResult::NVRTC_ERROR_INTERNAL_ERROR,
);

#[cfg(feature = "nvjitlink_13_4")]
singe_loader::missing_status!(
    nvjitlink::nvJitLinkResult,
    library: nvjitlink::nvJitLinkResult::NVJITLINK_ERROR_INTERNAL,
    symbol: nvjitlink::nvJitLinkResult::NVJITLINK_ERROR_OUTDATED_LIBRARY,
);

#[cfg(feature = "nvvm_13_4")]
singe_loader::missing_status!(
    nvvm::nvvmResult,
    library: nvvm::nvvmResult::NVVM_ERROR_PROGRAM_CREATION_FAILURE,
    symbol: nvvm::nvvmResult::NVVM_ERROR_PROGRAM_CREATION_FAILURE,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_it_works() {
        #[cfg(feature = "driver")]
        {
            let mut version = 0;
            // SAFETY: the version query writes only into the local output locations.
            unsafe {
                driver::cuDriverGetVersion(&mut version);
            }
            assert_ne!(version, 0);
            println!("CUDA driver version: {}", version);
        }

        #[cfg(feature = "runtime")]
        {
            let mut version = 0;
            // SAFETY: the version query writes only into the local output locations.
            unsafe {
                runtime::cudaRuntimeGetVersion(&mut version);
            }
            assert_ne!(version, 0);
            println!("CUDA runtime version: {}", version);
        }

        #[cfg(feature = "nvrtc")]
        {
            let mut major = 0;
            let mut minor = 0;
            // SAFETY: the version query writes only into the local output locations.
            unsafe {
                nvrtc::nvrtcVersion(&mut major, &mut minor);
            }
            assert_ne!(major, 0);
            println!("NVRTC version: {}.{}", major, minor);
        }

        #[cfg(feature = "nvtx")]
        {
            assert_eq!(nvtx::NVTX_VERSION, 3);
            println!("NVTX version: {}", nvtx::NVTX_VERSION);
        }
    }
}
