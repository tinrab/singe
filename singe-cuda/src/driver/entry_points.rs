use std::{ffi, ffi::CStr, mem, ptr};

use singe_core::CudaVersion;
use singe_cuda_sys::driver;

use crate::{
    driver::version as driver_version,
    error::{Error, Result, Status},
    try_ffi,
};

// Entry points introduced in CUDA 13.3 and 13.4 may be absent in the installed driver.
// Resolve their exact ABI; no older entry point is substituted.

pub(crate) fn ensure_supported() -> Result<()> {
    ensure_version(13040)
}

fn ensure_version(version: i32) -> Result<()> {
    let required =
        CudaVersion::from_raw(version).ok_or_else(|| Error::out_of_range("cuda driver version"))?;
    if driver_version()? < required {
        return Err(Status::CallRequiresNewerDriver.into());
    }
    Ok(())
}

fn address(name: &CStr, version: i32) -> Result<*mut ffi::c_void> {
    ensure_version(version)?;
    let mut pointer = ptr::null_mut();
    let mut status = driver::CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_SUCCESS;
    // SAFETY: `name` is NUL-terminated, and the outputs are writable locals.
    unsafe {
        try_ffi!(driver::cuGetProcAddress(
            name.as_ptr(),
            &raw mut pointer,
            version,
            0,
            &raw mut status
        ))?;
    }

    if status != driver::CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_SUCCESS
        || pointer.is_null()
    {
        return Err(Status::NotSupported.into());
    }
    Ok(pointer)
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuDeviceGetFabricClusterUuid(
    uuid: *mut driver::CUuuid,
    dev: driver::CUdevice,
) -> Result<()> {
    let pointer = address(c"cuDeviceGetFabricClusterUuid", 13040)?;
    // SAFETY: `pointer` is the driver's `cuDeviceGetFabricClusterUuid` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(*mut driver::CUuuid, driver::CUdevice) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `uuid` valid for `cuDeviceGetFabricClusterUuid` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(uuid, dev)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuDeviceGetCliqueCount(
    count: *mut driver::size_t,
    dev: driver::CUdevice,
) -> Result<()> {
    let pointer = address(c"cuDeviceGetCliqueCount", 13040)?;
    // SAFETY: `pointer` is the driver's `cuDeviceGetCliqueCount` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(*mut driver::size_t, driver::CUdevice) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `count` valid for `cuDeviceGetCliqueCount` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(count, dev)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuDeviceGetCliqueInfo(
    cliqueInfo: *mut driver::CUcliqueInfo,
    count: *mut driver::size_t,
    dev: driver::CUdevice,
) -> Result<()> {
    let pointer = address(c"cuDeviceGetCliqueInfo", 13040)?;
    // SAFETY: `pointer` is the driver's `cuDeviceGetCliqueInfo` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                *mut driver::CUcliqueInfo,
                *mut driver::size_t,
                driver::CUdevice,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `cliqueInfo`, `count` valid for `cuDeviceGetCliqueInfo` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(cliqueInfo, count, dev)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuMemGetLocationInfo(
    ptr: driver::CUdeviceptr,
    size: driver::size_t,
    summaryGranularity: driver::size_t,
    samplingGranularity: driver::size_t,
    location_out: *mut driver::CUmemLocation,
) -> Result<()> {
    let pointer = address(c"cuMemGetLocationInfo", 13040)?;
    // SAFETY: `pointer` is the driver's `cuMemGetLocationInfo` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUdeviceptr,
                driver::size_t,
                driver::size_t,
                driver::size_t,
                *mut driver::CUmemLocation,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `location_out` valid for `cuMemGetLocationInfo` to read or write, as this function's call sites state.
    unsafe {
        try_ffi!(function(
            ptr,
            size,
            summaryGranularity,
            samplingGranularity,
            location_out
        ))
    }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuGraphAddNode_v3(
    phGraphNode: *mut driver::CUgraphNode,
    hGraph: driver::CUgraph,
    dependencies: *const driver::CUgraphNode,
    dependencyData: *const driver::CUgraphEdgeData,
    numDependencies: driver::size_t,
    nodeParams: *mut driver::CUgraphNodeParams,
) -> Result<()> {
    let pointer = address(c"cuGraphAddNode", 13040)?;
    // SAFETY: `pointer` is the driver's `cuGraphAddNode` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                *mut driver::CUgraphNode,
                driver::CUgraph,
                *const driver::CUgraphNode,
                *const driver::CUgraphEdgeData,
                driver::size_t,
                *mut driver::CUgraphNodeParams,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `phGraphNode`, `dependencies`, `dependencyData`, `nodeParams` valid for `cuGraphAddNode` to read or write, as this function's call sites state.
    unsafe {
        try_ffi!(function(
            phGraphNode,
            hGraph,
            dependencies,
            dependencyData,
            numDependencies,
            nodeParams
        ))
    }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuGraphNodeSetParams_v2(
    hNode: driver::CUgraphNode,
    nodeParams: *mut driver::CUgraphNodeParams,
) -> Result<()> {
    let pointer = address(c"cuGraphNodeSetParams", 13040)?;
    // SAFETY: `pointer` is the driver's `cuGraphNodeSetParams` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUgraphNode,
                *mut driver::CUgraphNodeParams,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `nodeParams` valid for `cuGraphNodeSetParams` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(hNode, nodeParams)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuCheckpointOperationComplete(
    handle: driver::CUcheckpointOperationHandle,
) -> Result<()> {
    let pointer = address(c"cuCheckpointOperationComplete", 13040)?;
    // SAFETY: `pointer` is the driver's `cuCheckpointOperationComplete` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(driver::CUcheckpointOperationHandle) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuCheckpointOperationComplete` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe { try_ffi!(function(handle)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointIdReserve(
    baseLeId: *mut driver::CUlogicalEndpointId,
    count: driver::cuuint32_t,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointIdReserve", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointIdReserve` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                *mut driver::CUlogicalEndpointId,
                driver::cuuint32_t,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `baseLeId` valid for `cuLogicalEndpointIdReserve` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(baseLeId, count)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointIdRelease(
    baseLeId: driver::CUlogicalEndpointId,
    count: driver::cuuint32_t,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointIdRelease", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointIdRelease` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                driver::cuuint32_t,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuLogicalEndpointIdRelease` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe { try_ffi!(function(baseLeId, count)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointCreate(
    leId: driver::CUlogicalEndpointId,
    prop: *const driver::CUlogicalEndpointProp,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointCreate", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointCreate` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                *const driver::CUlogicalEndpointProp,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `prop` valid for `cuLogicalEndpointCreate` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(leId, prop)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointAddDevice(
    leId: driver::CUlogicalEndpointId,
    dev: driver::CUdevice,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointAddDevice", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointAddDevice` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(driver::CUlogicalEndpointId, driver::CUdevice) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuLogicalEndpointAddDevice` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe { try_ffi!(function(leId, dev)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointDestroy(leId: driver::CUlogicalEndpointId) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointDestroy", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointDestroy` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(driver::CUlogicalEndpointId) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuLogicalEndpointDestroy` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe { try_ffi!(function(leId)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointBindAddr(
    leId: driver::CUlogicalEndpointId,
    dev: driver::CUdevice,
    offset: driver::cuuint64_t,
    ptr: *mut ffi::c_void,
    size: driver::cuuint64_t,
    flags: ffi::c_ulonglong,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointBindAddr", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointBindAddr` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                driver::CUdevice,
                driver::cuuint64_t,
                *mut ffi::c_void,
                driver::cuuint64_t,
                ffi::c_ulonglong,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `ptr` valid for `cuLogicalEndpointBindAddr` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(leId, dev, offset, ptr, size, flags)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointBindMem(
    leId: driver::CUlogicalEndpointId,
    dev: driver::CUdevice,
    offset: driver::cuuint64_t,
    memHandle: driver::CUmemGenericAllocationHandle,
    memOffset: driver::cuuint64_t,
    size: driver::cuuint64_t,
    flags: ffi::c_ulonglong,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointBindMem", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointBindMem` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                driver::CUdevice,
                driver::cuuint64_t,
                driver::CUmemGenericAllocationHandle,
                driver::cuuint64_t,
                driver::cuuint64_t,
                ffi::c_ulonglong,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuLogicalEndpointBindMem` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe {
        try_ffi!(function(
            leId, dev, offset, memHandle, memOffset, size, flags
        ))
    }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointUnbind(
    leId: driver::CUlogicalEndpointId,
    dev: driver::CUdevice,
    offset: driver::cuuint64_t,
    size: driver::cuuint64_t,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointUnbind", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointUnbind` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                driver::CUdevice,
                driver::cuuint64_t,
                driver::cuuint64_t,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: `cuLogicalEndpointUnbind` receives only values, and the caller passes identifiers and handles that are live for the call.
    unsafe { try_ffi!(function(leId, dev, offset, size)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointExport(
    handle: *mut ffi::c_void,
    leId: driver::CUlogicalEndpointId,
    handleType: driver::CUlogicalEndpointIpcHandleType,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointExport", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointExport` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                *mut ffi::c_void,
                driver::CUlogicalEndpointId,
                driver::CUlogicalEndpointIpcHandleType,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `handle` valid for `cuLogicalEndpointExport` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(handle, leId, handleType)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointImport(
    leId: driver::CUlogicalEndpointId,
    handle: *const ffi::c_void,
    handleType: driver::CUlogicalEndpointIpcHandleType,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointImport", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointImport` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                *const ffi::c_void,
                driver::CUlogicalEndpointIpcHandleType,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `handle` valid for `cuLogicalEndpointImport` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(leId, handle, handleType)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointGetLimits(
    bindAlignment: *mut driver::cuuint64_t,
    maxSize: *mut driver::cuuint64_t,
    prop: *const driver::CUlogicalEndpointProp,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointGetLimits", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointGetLimits` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                *mut driver::cuuint64_t,
                *mut driver::cuuint64_t,
                *const driver::CUlogicalEndpointProp,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `bindAlignment`, `maxSize`, `prop` valid for `cuLogicalEndpointGetLimits` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(bindAlignment, maxSize, prop)) }
}

#[expect(non_snake_case, reason = "names mirror the upstream C API")]
pub(crate) unsafe fn cuLogicalEndpointQuery(
    leId: driver::CUlogicalEndpointId,
    count: driver::cuuint32_t,
    queryStatus: *mut ffi::c_int,
) -> Result<()> {
    let pointer = address(c"cuLogicalEndpointQuery", 13030)?;
    // SAFETY: `pointer` is the driver's `cuLogicalEndpointQuery` entry point resolved for this exact ABI version, so it has this function type.
    let function = unsafe {
        mem::transmute::<
            *mut ffi::c_void,
            unsafe extern "C" fn(
                driver::CUlogicalEndpointId,
                driver::cuuint32_t,
                *mut ffi::c_int,
            ) -> driver::CUresult,
        >(pointer)
    };
    // SAFETY: the caller passes `queryStatus` valid for `cuLogicalEndpointQuery` to read or write, as this function's call sites state.
    unsafe { try_ffi!(function(leId, count, queryStatus)) }
}
