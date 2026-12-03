use std::{
    ffi::{c_int, c_void},
    ptr,
};

use singe_cuda_sys::{driver, runtime};

use crate::{
    driver_api::synchronize_stream,
    machine::{Status, machine, size, store},
    runtime_api::{sides, status},
};

const PITCH_ALIGNMENT: u64 = 512;

fn pitch_of(width: driver::size_t) -> Result<u64, driver::CUresult> {
    width
        .checked_next_multiple_of(PITCH_ALIGNMENT)
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)
}

fn allocate(bytes: u64) -> Result<*mut c_void, driver::CUresult> {
    let machine = machine()?;
    let address = machine.allocate(machine.runtime_device()?, bytes)?;
    Ok(ptr::without_provenance_mut(size(address)?))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMallocPitch"))]
pub(crate) unsafe extern "C" fn malloc_pitch(
    address: *mut *mut c_void,
    pitch: *mut driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let row = pitch_of(width)?;
        let bytes = row
            .checked_mul(height)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let allocated = allocate(bytes)?;
        // SAFETY: `address` and `pitch` are the caller's output slots.
        unsafe {
            store(address, allocated)?;
            store(pitch, row)
        }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMalloc3D"))]
pub(crate) unsafe extern "C" fn malloc_3d(
    pitched: *mut runtime::cudaPitchedPtr,
    extent: runtime::cudaExtent,
) -> runtime::cudaError_t {
    status(|| {
        let row = pitch_of(extent.width)?;
        let bytes = row
            .checked_mul(extent.height)
            .and_then(|plane| plane.checked_mul(extent.depth))
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let filled = runtime::cudaPitchedPtr {
            ptr: allocate(bytes)?,
            pitch: row,
            xsize: extent.width,
            ysize: extent.height,
        };
        // SAFETY: `pitched` is the caller's output slot.
        unsafe { store(pitched, filled) }
    })
}

#[derive(Clone, Copy)]
struct Rows {
    address: u64,
    pitch: u64,
    plane: u64,
}

impl Rows {
    fn at(
        pitched: &runtime::cudaPitchedPtr,
        position: &runtime::cudaPos,
    ) -> Result<Self, driver::CUresult> {
        let plane = pitched
            .pitch
            .checked_mul(pitched.ysize)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let address = (pitched.ptr.addr() as u64)
            .checked_add(position.z.saturating_mul(plane))
            .and_then(|address| address.checked_add(position.y.saturating_mul(pitched.pitch)))
            .and_then(|address| address.checked_add(position.x))
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        Ok(Self {
            address,
            pitch: pitched.pitch,
            plane,
        })
    }

    fn row(self, y: u64, z: u64) -> u64 {
        self.address + z * self.plane + y * self.pitch
    }
}

unsafe fn copy_rows(
    destination: Rows,
    source: Rows,
    extent: &runtime::cudaExtent,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> Status {
    let machine = machine()?;
    let device = machine.runtime_device()?;
    let (to_side, from_side) = sides(kind, destination.address, source.address)?;
    for z in 0..extent.depth {
        for y in 0..extent.height {
            // SAFETY: the caller guarantees the host rows.
            unsafe {
                machine.copy(
                    (destination.row(y, z), to_side),
                    (source.row(y, z), from_side),
                    extent.width,
                    stream,
                    device,
                )?;
            }
        }
    }
    Ok(())
}

unsafe fn copy_2d(
    destination: *mut c_void,
    destination_pitch: driver::size_t,
    source: *const c_void,
    source_pitch: driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> Status {
    if height > 1 && (width > destination_pitch || width > source_pitch) {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    let rows = |address: u64, pitch| Rows {
        address,
        pitch,
        plane: 0,
    };
    let extent = runtime::cudaExtent {
        width,
        height,
        depth: 1,
    };
    // SAFETY: the caller guarantees the host rows.
    unsafe {
        copy_rows(
            rows(destination.addr() as u64, destination_pitch),
            rows(source.addr() as u64, source_pitch),
            &extent,
            kind,
            stream,
        )
    }
}

pub(crate) unsafe fn copy_2d_and_wait(
    destination: *mut c_void,
    destination_pitch: driver::size_t,
    source: *const c_void,
    source_pitch: driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the host rows, and the copy completes before this returns.
    unsafe {
        copy_2d(
            destination,
            destination_pitch,
            source,
            source_pitch,
            width,
            height,
            kind,
            stream,
        )?;
    }
    synchronize_stream(stream)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy2D"))]
pub(crate) unsafe extern "C" fn memcpy_2d(
    destination: *mut c_void,
    destination_pitch: driver::size_t,
    source: *const c_void,
    source_pitch: driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
    kind: runtime::cudaMemcpyKind,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes rows valid for `width` bytes.
    status(|| unsafe {
        copy_2d_and_wait(
            destination,
            destination_pitch,
            source,
            source_pitch,
            width,
            height,
            kind,
            ptr::null_mut(),
        )
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy2DAsync"))]
pub(crate) unsafe extern "C" fn memcpy_2d_async(
    destination: *mut c_void,
    destination_pitch: driver::size_t,
    source: *const c_void,
    source_pitch: driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
    kind: runtime::cudaMemcpyKind,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes rows valid for `width` bytes until the copy completes.
    status(|| unsafe {
        copy_2d(
            destination,
            destination_pitch,
            source,
            source_pitch,
            width,
            height,
            kind,
            stream,
        )
    })
}

unsafe fn copy_3d(
    parameters: *const runtime::cudaMemcpy3DParms,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller passes null or valid parameters.
    let parameters =
        unsafe { parameters.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if !parameters.srcArray.is_null() || !parameters.dstArray.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }

    // SAFETY: the caller guarantees the host rows.
    unsafe {
        copy_rows(
            Rows::at(&parameters.dstPtr, &parameters.dstPos)?,
            Rows::at(&parameters.srcPtr, &parameters.srcPos)?,
            &parameters.extent,
            parameters.kind,
            stream,
        )
    }
}

pub(crate) unsafe fn copy_3d_and_wait(
    parameters: *const runtime::cudaMemcpy3DParms,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the parameters, and the copy completes before this returns.
    unsafe { copy_3d(parameters, stream)? };
    synchronize_stream(stream)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy3D"))]
pub(crate) unsafe extern "C" fn memcpy_3d(
    parameters: *const runtime::cudaMemcpy3DParms,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes valid parameters.
    status(|| unsafe { copy_3d_and_wait(parameters, ptr::null_mut()) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy3DAsync"))]
pub(crate) unsafe extern "C" fn memcpy_3d_async(
    parameters: *const runtime::cudaMemcpy3DParms,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes valid parameters whose host rows stay valid until the copy completes.
    status(|| unsafe { copy_3d(parameters, stream) })
}

unsafe fn copy_3d_peer(
    parameters: *const runtime::cudaMemcpy3DPeerParms,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller passes null or valid parameters.
    let parameters =
        unsafe { parameters.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if !parameters.srcArray.is_null() || !parameters.dstArray.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }

    // Unified addressing names both devices' memory, so the copy needs no device numbers.
    // SAFETY: both sides are device memory.
    unsafe {
        copy_rows(
            Rows::at(&parameters.dstPtr, &parameters.dstPos)?,
            Rows::at(&parameters.srcPtr, &parameters.srcPos)?,
            &parameters.extent,
            runtime::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
            stream,
        )
    }
}

pub(crate) unsafe fn copy_3d_peer_and_wait(
    parameters: *const runtime::cudaMemcpy3DPeerParms,
    stream: runtime::cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the parameters.
    unsafe { copy_3d_peer(parameters, stream)? };
    synchronize_stream(stream)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy3DPeer"))]
pub(crate) unsafe extern "C" fn memcpy_3d_peer(
    parameters: *const runtime::cudaMemcpy3DPeerParms,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes valid parameters.
    status(|| unsafe { copy_3d_peer_and_wait(parameters, ptr::null_mut()) })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemcpy3DPeerAsync"))]
pub(crate) unsafe extern "C" fn memcpy_3d_peer_async(
    parameters: *const runtime::cudaMemcpy3DPeerParms,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    // SAFETY: the caller passes valid parameters.
    status(|| unsafe { copy_3d_peer(parameters, stream) })
}

fn fill_rows(
    rows: Rows,
    value: c_int,
    extent: &runtime::cudaExtent,
    stream: runtime::cudaStream_t,
) -> Status {
    let machine = machine()?;
    let device = machine.runtime_device()?;
    for z in 0..extent.depth {
        for y in 0..extent.height {
            machine.fill(rows.row(y, z), value as u8, extent.width, stream, device)?;
        }
    }
    Ok(())
}

pub(crate) fn fill_2d(
    address: *mut c_void,
    pitch: driver::size_t,
    value: c_int,
    width: driver::size_t,
    height: driver::size_t,
    stream: runtime::cudaStream_t,
) -> Status {
    if height > 1 && width > pitch {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    let rows = Rows {
        address: address.addr() as u64,
        pitch,
        plane: 0,
    };
    let extent = runtime::cudaExtent {
        width,
        height,
        depth: 1,
    };
    fill_rows(rows, value, &extent, stream)
}

pub(crate) fn fill_3d(
    pitched: &runtime::cudaPitchedPtr,
    value: c_int,
    extent: &runtime::cudaExtent,
    stream: runtime::cudaStream_t,
) -> Status {
    fill_rows(
        Rows::at(pitched, &runtime::cudaPos::default())?,
        value,
        extent,
        stream,
    )
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemset2D"))]
pub(crate) unsafe extern "C" fn memset_2d(
    address: *mut c_void,
    pitch: driver::size_t,
    value: c_int,
    width: driver::size_t,
    height: driver::size_t,
) -> runtime::cudaError_t {
    status(|| fill_2d(address, pitch, value, width, height, ptr::null_mut()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemset2DAsync"))]
pub(crate) unsafe extern "C" fn memset_2d_async(
    address: *mut c_void,
    pitch: driver::size_t,
    value: c_int,
    width: driver::size_t,
    height: driver::size_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| fill_2d(address, pitch, value, width, height, stream))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemset3D"))]
pub(crate) unsafe extern "C" fn memset_3d(
    pointer: runtime::cudaPitchedPtr,
    value: c_int,
    extent: runtime::cudaExtent,
) -> runtime::cudaError_t {
    status(|| fill_3d(&pointer, value, &extent, ptr::null_mut()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemset3DAsync"))]
pub(crate) unsafe extern "C" fn memset_3d_async(
    pointer: runtime::cudaPitchedPtr,
    value: c_int,
    extent: runtime::cudaExtent,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| fill_3d(&pointer, value, &extent, stream))
}
