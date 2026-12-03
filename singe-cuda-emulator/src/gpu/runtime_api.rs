use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void},
    ptr,
};

use singe_cuda_sys::{driver, runtime};

use crate::{
    gpu::{
        Gpu, check, device_index,
        driver_api::{self, entry_point, physical_access},
        gpu, legacy, ordinal, real, write_text,
    },
    machine::{Status, index, provide_symbols, status, store},
};

pub(crate) fn provide(name: &CStr) -> Option<*const ()> {
    virtualized(name).or_else(|| {
        // SAFETY: the address is only handed to callers that use the symbol's declared type.
        unsafe { real::RUNTIME.symbol::<*const ()>(name) }
    })
}

fn virtualized(name: &CStr) -> Option<*const ()> {
    legacy::runtime(name).or_else(|| virtualized_device(name))
}

fn virtualized_device(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cudaGetDeviceCount => device_count,
        cudaGetDevice => get_device,
        cudaSetDevice => set_device,
        cudaInitDevice => init_device,
        cudaSetDeviceFlags => set_device_flags,
        cudaGetDeviceFlags => get_device_flags,
        cudaChooseDevice => choose_device,
        cudaGetDeviceProperties => device_properties,
        cudaDeviceGetAttribute => device_attribute,
        cudaDeviceGetPCIBusId => pci_bus_id,
        cudaDeviceGetByPCIBusId => device_by_pci_bus_id,
        cudaDeviceCanAccessPeer => can_access_peer,
        cudaDeviceGetP2PAttribute => peer_attribute,
        cudaDeviceEnablePeerAccess => enable_peer_access,
        cudaDeviceDisablePeerAccess => disable_peer_access,
        cudaMemGetInfo => memory_info,
        cudaPointerGetAttributes => pointer_attributes,
        cudaDeviceSynchronize => device_synchronize,
        cudaDeviceReset => device_reset,
        cudaMalloc => malloc,
        cudaMallocPitch => malloc_pitch,
        cudaMalloc3D => malloc_3d,
        cudaMallocManaged => malloc_managed,
        cudaMallocAsync => malloc_async,
        cudaMallocFromPoolAsync => malloc_from_pool,
        cudaFree => free,
        cudaFreeAsync => free_async,
        cudaMemcpyPeer => memcpy_peer,
        cudaMemcpyPeerAsync => memcpy_peer_async,
        cudaDeviceGetDefaultMemPool => device_default_pool,
        cudaDeviceGetMemPool => device_pool,
        cudaDeviceSetMemPool => device_set_pool,
        cudaMemPoolCreate => pool_create,
        cudaMemPoolSetAccess => pool_set_access,
        cudaMemPoolGetAccess => pool_get_access,
        cudaMemAdvise => advise,
        cudaMemPrefetchAsync => prefetch,
        cudaStreamGetDevice => stream_device,
        cudaGetDriverEntryPoint => driver_entry_point,
        cudaGetDriverEntryPointByVersion => driver_entry_point_by_version,
        cudaGraphAddMemAllocNode => graph_add_allocation,
    )
}

impl Gpu {
    /// Runs a real runtime call, then puts back device 0's context if the runtime made the real primary context current.
    pub(crate) fn runtime_call(&self, call: impl FnOnce() -> driver::CUresult) -> Status {
        let status = call();
        self.current_context()?;
        check(status)
    }
}

unsafe extern "C" fn device_count(count: *mut c_int) -> runtime::cudaError_t {
    status(|| {
        let value = ordinal(gpu()?.devices.len())?;
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, value) }
    })
}

unsafe extern "C" fn get_device(device: *mut c_int) -> runtime::cudaError_t {
    status(|| {
        let current = ordinal(gpu()?.runtime_device()?)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, current) }
    })
}

unsafe extern "C" fn set_device(device: c_int) -> runtime::cudaError_t {
    status(|| {
        let (gpu, device) = device_index(device)?;
        gpu.set_current_context(gpu.devices[device].context)
    })
}

unsafe extern "C" fn init_device(
    device: c_int,
    device_flags: c_uint,
    _flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, device) = device_index(device)?;
        gpu.state().flags[device] = device_flags;
        Ok(())
    })
}

unsafe extern "C" fn set_device_flags(flags: c_uint) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        gpu.state().flags[device] = flags;
        Ok(())
    })
}

unsafe extern "C" fn get_device_flags(flags: *mut c_uint) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        let value = gpu.state().flags[device];
        // SAFETY: `flags` is the caller's output slot.
        unsafe { store(flags, value) }
    })
}

unsafe extern "C" fn choose_device(
    device: *mut c_int,
    _properties: *const runtime::cudaDeviceProp,
) -> runtime::cudaError_t {
    status(|| {
        gpu()?;
        // SAFETY: `device` is the caller's output slot; every virtual device matches equally.
        unsafe { store(device, 0) }
    })
}

unsafe extern "C" fn device_properties(
    properties: *mut runtime::cudaDeviceProp,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, device) = device_index(device)?;
        if properties.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: `properties` is the caller's output structure.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.device_properties)(properties, gpu.options.physical_device)
        })?;
        // SAFETY: the real runtime filled the caller's structure.
        let properties = unsafe { &mut *properties };
        let name = gpu.name(device);
        let len = name.len().min(properties.name.len() - 1);
        properties.name.fill(0);
        for (slot, byte) in properties.name.iter_mut().zip(&name.as_bytes()[..len]) {
            *slot = c_char::from_ne_bytes([*byte]);
        }

        properties.uuid = gpu.uuid(device);
        let (_, total) = gpu.memory(device)?;
        properties.totalGlobalMem = total;
        properties.multiProcessorCount = gpu.devices[device].sms;
        properties.pciDeviceID = gpu.pci_slot(device);
        Ok(())
    })
}

unsafe extern "C" fn device_attribute(
    value: *mut c_int,
    attribute: runtime::cudaDeviceAttr,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let result = gpu.attribute(attribute, device)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

unsafe extern "C" fn pci_bus_id(
    id: *mut c_char,
    len: c_int,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, device) = device_index(device)?;
        // SAFETY: `id` is the caller's buffer of `len` bytes.
        unsafe { write_text(id, len, &gpu.pci_bus_id(device)) }
    })
}

unsafe extern "C" fn device_by_pci_bus_id(
    device: *mut c_int,
    id: *const c_char,
) -> runtime::cudaError_t {
    // SAFETY: the runtime's arguments have the driver function's types and requirements.
    unsafe { driver_api::device_by_pci_bus_id(device, id) }
}

unsafe extern "C" fn can_access_peer(
    result: *mut c_int,
    device: c_int,
    peer: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let value = gpu()?.can_access_peer(index(device)?, index(peer)?)?;
        // SAFETY: `result` is the caller's output slot.
        unsafe { store(result, c_int::from(value)) }
    })
}

unsafe extern "C" fn peer_attribute(
    value: *mut c_int,
    attribute: driver::CUdevice_P2PAttribute,
    source: c_int,
    destination: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let result = gpu()?.peer_attribute(attribute, index(source)?, index(destination)?)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

unsafe extern "C" fn enable_peer_access(peer: c_int, _flags: c_uint) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        gpu.enable_peer_access(gpu.runtime_device()?, index(peer)?)
    })
}

unsafe extern "C" fn disable_peer_access(peer: c_int) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        gpu.disable_peer_access(gpu.runtime_device()?, index(peer)?)
    })
}

unsafe extern "C" fn memory_info(
    free: *mut driver::size_t,
    total: *mut driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let (available, budget) = gpu.memory(gpu.runtime_device()?)?;
        // SAFETY: `free` and `total` are the caller's output slots.
        unsafe {
            store(free, available)?;
            store(total, budget)
        }
    })
}

unsafe extern "C" fn pointer_attributes(
    attributes: *mut runtime::cudaPointerAttributes,
    pointer: *const c_void,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        if attributes.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: `attributes` is the caller's output structure.
        gpu.runtime_call(|| unsafe { (gpu.runtime.pointer_attributes)(attributes, pointer) })?;
        // SAFETY: the real runtime filled the caller's structure.
        let attributes = unsafe { &mut *attributes };
        if attributes.device >= 0 {
            attributes.device = ordinal(gpu.reported_device(pointer.addr() as u64)?)?;
        }
        Ok(())
    })
}

unsafe extern "C" fn device_synchronize() -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        gpu.synchronize_device(gpu.runtime_device()?)
    })
}

/// Waits for the current device, frees what the providers allocated on it, and forgets its peer access and flags.
///
/// The real device is shared by every virtual device, so it is never reset.
unsafe extern "C" fn device_reset() -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        gpu.synchronize_device(device)?;
        let addresses: Vec<u64> = gpu
            .state()
            .allocations
            .iter()
            .filter(|(_, (owner, _))| *owner == device)
            .map(|(address, _)| *address)
            .collect();
        for address in addresses {
            // SAFETY: the address is an allocation the providers made, and the device's work has finished.
            check(unsafe { (gpu.driver.free)(address) })?;
            gpu.forget(address);
        }

        let mut state = gpu.state();
        state
            .peers
            .retain(|(accessor, owner)| *accessor != device && *owner != device);
        state.flags[device] = 0;
        drop(state);
        Ok(())
    })
}

/// Runs a real runtime allocation that writes its pointer to a local slot, and returns the address.
fn allocated(
    allocation: impl FnOnce(*mut *mut c_void) -> driver::CUresult,
) -> Result<u64, driver::CUresult> {
    let mut pointer = ptr::null_mut();
    check(allocation(&raw mut pointer))?;
    Ok(pointer.addr() as u64)
}

/// Stores an address to the caller's pointer slot.
///
/// # Safety
///
/// `slot` must be null or valid for a write of a pointer.
unsafe fn store_pointer(slot: *mut *mut c_void, address: u64) -> Status {
    let address = usize::try_from(address).map_err(|_| driver::CUresult::CUDA_ERROR_UNKNOWN)?;
    // SAFETY: the caller guarantees the slot.
    unsafe { store(slot, ptr::with_exposed_provenance_mut(address)) }
}

unsafe extern "C" fn malloc(
    pointer: *mut *mut c_void,
    bytes: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.runtime.malloc)(slot, bytes) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store_pointer(pointer, address) }
    })
}

unsafe extern "C" fn malloc_pitch(
    pointer: *mut *mut c_void,
    pitch: *mut driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        let mut row_bytes = 0;
        // SAFETY: the allocation writes the local slots.
        let address = allocated(|slot| unsafe {
            (gpu.runtime.malloc_pitch)(slot, &raw mut row_bytes, width, height)
        })?;
        gpu.adopt(device, address, row_bytes * height, || {
            // SAFETY: the allocation was just made and is not in use.
            unsafe { (gpu.driver.free)(address) };
        })?;
        // SAFETY: `pointer` and `pitch` are the caller's output slots.
        unsafe {
            store_pointer(pointer, address)?;
            store(pitch, row_bytes)
        }
    })
}

unsafe extern "C" fn malloc_3d(
    pitched: *mut runtime::cudaPitchedPtr,
    extent: runtime::cudaExtent,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        if pitched.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let rows = extent.height * extent.depth;
        // SAFETY: `pitched` is the caller's output structure.
        check(unsafe { (gpu.runtime.malloc_3d)(pitched, extent) })?;
        // SAFETY: the real runtime filled the caller's structure.
        let allocation = unsafe { pitched.read() };
        let address = allocation.ptr.addr() as u64;
        gpu.adopt(device, address, allocation.pitch * rows, || {
            // SAFETY: the allocation was just made and is not in use.
            unsafe { (gpu.driver.free)(address) };
        })
    })
}

unsafe extern "C" fn malloc_managed(
    pointer: *mut *mut c_void,
    bytes: driver::size_t,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.runtime_device()?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.runtime.malloc_managed)(slot, bytes, flags) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store_pointer(pointer, address) }
    })
}

unsafe extern "C" fn malloc_async(
    pointer: *mut *mut c_void,
    bytes: driver::size_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.stream_device(stream)?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.runtime.malloc_async)(slot, bytes, stream) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store_pointer(pointer, address) }
    })
}

unsafe extern "C" fn malloc_from_pool(
    pointer: *mut *mut c_void,
    bytes: driver::size_t,
    pool: driver::CUmemoryPool,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.stream_device(stream)?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.runtime.malloc_from_pool)(slot, bytes, pool, stream) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store_pointer(pointer, address) }
    })
}

unsafe extern "C" fn free(pointer: *mut c_void) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the real runtime validates the pointer.
        gpu.runtime_call(|| unsafe { (gpu.runtime.free)(pointer) })?;
        gpu.forget(pointer.addr() as u64);
        Ok(())
    })
}

unsafe extern "C" fn free_async(
    pointer: *mut c_void,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the real runtime validates the pointer and stream.
        check(unsafe { (gpu.runtime.free_async)(pointer, stream) })?;
        gpu.forget(pointer.addr() as u64);
        Ok(())
    })
}

unsafe extern "C" fn memcpy_peer(
    destination: *mut c_void,
    destination_device: c_int,
    source: *const c_void,
    source_device: c_int,
    bytes: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        device_index(destination_device)?;
        let (gpu, _) = device_index(source_device)?;
        // SAFETY: every virtual device shares one address space, so the copy is an ordinary one.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.memcpy)(
                destination,
                source,
                bytes,
                runtime::cudaMemcpyKind::cudaMemcpyDefault,
            )
        })
    })
}

unsafe extern "C" fn memcpy_peer_async(
    destination: *mut c_void,
    destination_device: c_int,
    source: *const c_void,
    source_device: c_int,
    bytes: driver::size_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        device_index(destination_device)?;
        let (gpu, _) = device_index(source_device)?;
        // SAFETY: every virtual device shares one address space, so the copy is an ordinary one.
        check(unsafe {
            (gpu.runtime.memcpy_async)(
                destination,
                source,
                bytes,
                runtime::cudaMemcpyKind::cudaMemcpyDefault,
                stream,
            )
        })
    })
}

unsafe extern "C" fn device_default_pool(
    pool: *mut driver::CUmemoryPool,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: `pool` is the caller's output slot; the device is the real one.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.device_default_pool)(pool, gpu.options.physical_device)
        })
    })
}

unsafe extern "C" fn device_pool(
    pool: *mut driver::CUmemoryPool,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: `pool` is the caller's output slot; the device is the real one.
        gpu.runtime_call(|| unsafe { (gpu.runtime.device_pool)(pool, gpu.options.physical_device) })
    })
}

unsafe extern "C" fn device_set_pool(
    device: c_int,
    pool: driver::CUmemoryPool,
) -> runtime::cudaError_t {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: the real runtime validates the pool; the device is the real one.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.device_set_pool)(gpu.options.physical_device, pool)
        })
    })
}

unsafe extern "C" fn pool_create(
    pool: *mut driver::CUmemoryPool,
    properties: *const driver::CUmemPoolProps,
) -> runtime::cudaError_t {
    // SAFETY: the runtime's arguments have the driver function's types and requirements.
    unsafe { driver_api::pool_create(pool, properties) }
}

unsafe extern "C" fn pool_set_access(
    pool: driver::CUmemoryPool,
    descriptors: *const driver::CUmemAccessDesc,
    count: driver::size_t,
) -> runtime::cudaError_t {
    // SAFETY: the runtime's arguments have the driver function's types and requirements.
    unsafe { driver_api::pool_set_access(pool, descriptors, count) }
}

unsafe extern "C" fn pool_get_access(
    flags: *mut driver::CUmemAccess_flags,
    pool: driver::CUmemoryPool,
    location: *mut driver::CUmemLocation,
) -> runtime::cudaError_t {
    // SAFETY: the runtime's arguments have the driver function's types and requirements.
    unsafe { driver_api::pool_get_access(flags, pool, location) }
}

unsafe extern "C" fn advise(
    pointer: *const c_void,
    bytes: driver::size_t,
    advice: driver::CUmem_advise,
    location: driver::CUmemLocation,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let location = gpu.physical_location(location)?;
        // SAFETY: the driver validates the range.
        check(unsafe { (gpu.driver.advise)(pointer.addr() as u64, bytes, advice, location) })
    })
}

unsafe extern "C" fn prefetch(
    pointer: *const c_void,
    bytes: driver::size_t,
    location: driver::CUmemLocation,
    flags: c_uint,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        let location = gpu.physical_location(location)?;
        // SAFETY: the driver validates the range and stream.
        check(unsafe {
            (gpu.driver.prefetch)(pointer.addr() as u64, bytes, location, flags, stream)
        })
    })
}

unsafe extern "C" fn stream_device(
    stream: runtime::cudaStream_t,
    device: *mut c_int,
) -> runtime::cudaError_t {
    status(|| {
        let found = ordinal(gpu()?.stream_device(stream)?)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, found) }
    })
}

/// Replaces an entry point the real runtime returned with the virtualized driver function, if there is one.
///
/// # Safety
///
/// `symbol` must be null or nul-terminated, and `function` null or the slot the real runtime wrote.
unsafe fn virtualize_entry_point(symbol: *const c_char, function: *mut *mut c_void) {
    if symbol.is_null() || function.is_null() {
        return;
    }

    // SAFETY: the caller guarantees both pointers.
    unsafe { function.write(entry_point(CStr::from_ptr(symbol), function.read())) };
}

unsafe extern "C" fn driver_entry_point(
    symbol: *const c_char,
    function: *mut *mut c_void,
    flags: c_ulonglong,
    result: *mut runtime::cudaDriverEntryPointQueryResult,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller's arguments go to the real runtime unchanged.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.driver_entry_point)(symbol, function, flags, result)
        })?;
        // SAFETY: the real runtime accepted the symbol and wrote the slot.
        unsafe { virtualize_entry_point(symbol, function) };
        Ok(())
    })
}

unsafe extern "C" fn driver_entry_point_by_version(
    symbol: *const c_char,
    function: *mut *mut c_void,
    version: c_uint,
    flags: c_ulonglong,
    result: *mut runtime::cudaDriverEntryPointQueryResult,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller's arguments go to the real runtime unchanged.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.driver_entry_point_by_version)(symbol, function, version, flags, result)
        })?;
        // SAFETY: the real runtime accepted the symbol and wrote the slot.
        unsafe { virtualize_entry_point(symbol, function) };
        Ok(())
    })
}

unsafe extern "C" fn graph_add_allocation(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *mut runtime::cudaMemAllocNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes valid parameters or null.
        let original =
            unsafe { parameters.as_mut() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let mut physical = *original;
        physical.poolProps.location = gpu.physical_location(physical.poolProps.location)?;
        // SAFETY: the parameters name `accessDescCount` descriptors.
        let access =
            unsafe { physical_access(gpu, original.accessDescs, original.accessDescCount) }?;
        physical.accessDescs = if access.is_empty() {
            ptr::null()
        } else {
            access.as_ptr()
        };
        physical.accessDescCount = access.len() as driver::size_t;
        // SAFETY: `physical` and `access` outlive the call, and the other arguments are the caller's.
        gpu.runtime_call(|| unsafe {
            (gpu.runtime.graph_add_allocation)(node, graph, dependencies, count, &raw mut physical)
        })?;
        original.dptr = physical.dptr;
        Ok(())
    })
}
