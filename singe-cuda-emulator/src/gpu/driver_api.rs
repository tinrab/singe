use std::{
    ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void},
    ptr, slice,
};

use singe_cuda_sys::driver;

use crate::{
    gpu::{Gpu, Owned, check, device_index, gpu, handle, legacy, ordinal, real, write_text},
    machine::{Status, index, provide_symbols, status, store},
};

pub(crate) fn provide(name: &CStr) -> Option<*const ()> {
    virtualized(name).or_else(|| {
        // SAFETY: the address is only handed to callers that use the symbol's declared type.
        unsafe { real::DRIVER.symbol::<*const ()>(name) }
    })
}

fn virtualized(name: &CStr) -> Option<*const ()> {
    legacy::driver(name).or_else(|| virtualized_device(name))
}

fn virtualized_device(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cuDeviceGet => device_get,
        cuDeviceGetCount => device_count,
        cuDeviceGetName => device_name,
        cuDeviceGetUuid => device_uuid,
        cuDeviceGetUuid_v2 => device_uuid,
        cuDeviceGetPCIBusId => pci_bus_id,
        cuDeviceGetByPCIBusId => device_by_pci_bus_id,
        cuDeviceGetAttribute => device_attribute,
        cuDeviceTotalMem_v2 => total_memory,
        cuDeviceGetDevResource => device_resource,
        cuDeviceCanAccessPeer => can_access_peer,
        cuDeviceGetP2PAttribute => peer_attribute,
        cuDevicePrimaryCtxRetain => primary_retain,
        cuDevicePrimaryCtxRelease_v2 => primary_release,
        cuDevicePrimaryCtxReset_v2 => primary_reset,
        cuDevicePrimaryCtxGetState => primary_state,
        cuDevicePrimaryCtxSetFlags_v2 => primary_set_flags,
        cuDeviceGetDefaultMemPool => device_default_pool,
        cuDeviceGetMemPool => device_pool,
        cuDeviceSetMemPool => device_set_pool,
        cuCtxCreate_v4 => context_create,
        cuCtxDestroy_v2 => context_destroy,
        cuCtxGetCurrent => context_current,
        cuCtxGetDevice => context_device,
        cuCtxEnablePeerAccess => enable_peer_access,
        cuCtxDisablePeerAccess => disable_peer_access,
        cuGreenCtxCreate => green_create,
        cuGreenCtxDestroy => green_destroy,
        cuCtxFromGreenCtx => context_from_green,
        cuStreamGetCtx => stream_context,
        cuStreamGetDevice => stream_device,
        cuMemGetInfo_v2 => memory_info,
        cuMemAlloc_v2 => allocate,
        cuMemAllocPitch_v2 => allocate_pitch,
        cuMemAllocManaged => allocate_managed,
        cuMemAllocAsync => allocate_async,
        cuMemAllocFromPoolAsync => allocate_from_pool,
        cuMemFree_v2 => free,
        cuMemFreeAsync => free_async,
        cuMemCreate => physical_create,
        cuMemRelease => physical_release,
        cuMemGetAllocationGranularity => granularity,
        cuMemSetAccess => set_access,
        cuMemGetAccess => get_access,
        cuMemPoolCreate => pool_create,
        cuMemPoolSetAccess => pool_set_access,
        cuMemPoolGetAccess => pool_get_access,
        cuMemGetDefaultMemPool => default_pool,
        cuMemGetMemPool => get_pool,
        cuMemSetMemPool => set_pool,
        cuMemAdvise_v2 => advise,
        cuMemPrefetchAsync_v2 => prefetch,
        cuPointerGetAttribute => pointer_attribute,
        cuPointerGetAttributes => pointer_attributes,
        cuKernelGetAttribute => kernel_attribute,
        cuKernelSetAttribute => kernel_set_attribute,
        cuKernelSetCacheConfig => kernel_set_cache_config,
        cuGetProcAddress_v2 => proc_address,
    )
}

impl Gpu {
    /// Creates a context on `device`'s partition: a new green context over the same SMs.
    fn create_context(&self, device: usize) -> Result<usize, driver::CUresult> {
        let source = self.device(device)?.green;
        let mut resource = driver::CUdevResource::default();
        let mut description: driver::CUdevResourceDesc = ptr::null_mut();
        let mut green: driver::CUgreenCtx = ptr::null_mut();
        let mut context: driver::CUcontext = ptr::null_mut();
        // SAFETY: each call writes local output slots from handles the previous calls returned.
        unsafe {
            check((self.driver.green_resource)(
                handle(source),
                &raw mut resource,
                driver::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM,
            ))?;
            check((self.driver.generate_description)(
                &raw mut description,
                &raw mut resource,
                1,
            ))?;
            check((self.driver.green_create)(
                &raw mut green,
                description,
                self.physical,
                driver::CUgreenCtxCreate_flags::CU_GREEN_CTX_DEFAULT_STREAM.0,
            ))?;
            check((self.driver.context_from_green)(&raw mut context, green))?;
        }

        self.state().contexts.insert(
            context.addr(),
            Owned {
                device,
                green: green.addr(),
                is_created: true,
            },
        );
        Ok(context.addr())
    }
}

unsafe extern "C" fn device_get(device: *mut driver::CUdevice, ordinal: c_int) -> driver::CUresult {
    status(|| {
        device_index(ordinal)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, ordinal) }
    })
}

unsafe extern "C" fn device_count(count: *mut c_int) -> driver::CUresult {
    status(|| {
        let value = ordinal(gpu()?.devices.len())?;
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, value) }
    })
}

unsafe extern "C" fn device_name(
    name: *mut c_char,
    len: c_int,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        // SAFETY: `name` is the caller's buffer of `len` bytes.
        unsafe { write_text(name, len, &gpu.name(device)) }
    })
}

unsafe extern "C" fn device_uuid(
    uuid: *mut driver::CUuuid,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        // SAFETY: `uuid` is the caller's output slot.
        unsafe { store(uuid, gpu.uuid(device)) }
    })
}

unsafe extern "C" fn pci_bus_id(
    id: *mut c_char,
    len: c_int,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        // SAFETY: `id` is the caller's buffer of `len` bytes.
        unsafe { write_text(id, len, &gpu.pci_bus_id(device)) }
    })
}

pub(crate) unsafe extern "C" fn device_by_pci_bus_id(
    device: *mut driver::CUdevice,
    id: *const c_char,
) -> driver::CUresult {
    status(|| {
        if id.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: the caller passes a nul-terminated identifier.
        let id = unsafe { CStr::from_ptr(id) }.to_string_lossy();
        let found = gpu()?.device_by_pci_bus_id(&id)?;
        let found =
            c_int::try_from(found).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_DEVICE)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, found) }
    })
}

unsafe extern "C" fn device_attribute(
    value: *mut c_int,
    attribute: driver::CUdevice_attribute,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let result = gpu.attribute(attribute, device)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

unsafe extern "C" fn total_memory(
    bytes: *mut driver::size_t,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let (_, total) = gpu.memory(device)?;
        // SAFETY: `bytes` is the caller's output slot.
        unsafe { store(bytes, total) }
    })
}

unsafe extern "C" fn device_resource(
    device: driver::CUdevice,
    resource: *mut driver::CUdevResource,
    kind: driver::CUdevResourceType,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        if kind == driver::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM {
            let green = gpu.devices[device].green;
            // SAFETY: the caller passes a writable resource; the green context is the device's own.
            return check(unsafe { (gpu.driver.green_resource)(handle(green), resource, kind) });
        }

        // SAFETY: the caller passes a writable resource; the device is the real one.
        check(unsafe { (gpu.driver.device_resource)(gpu.physical, resource, kind) })
    })
}

unsafe extern "C" fn can_access_peer(
    result: *mut c_int,
    device: driver::CUdevice,
    peer: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let value = gpu.can_access_peer(index(device)?, index(peer)?)?;
        // SAFETY: `result` is the caller's output slot.
        unsafe { store(result, c_int::from(value)) }
    })
}

unsafe extern "C" fn peer_attribute(
    value: *mut c_int,
    attribute: driver::CUdevice_P2PAttribute,
    source: driver::CUdevice,
    destination: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let result = gpu()?.peer_attribute(attribute, index(source)?, index(destination)?)?;
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, result) }
    })
}

unsafe extern "C" fn primary_retain(
    context: *mut driver::CUcontext,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        gpu.state().primary_references[device] += 1;
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, handle(gpu.devices[device].context)) }
    })
}

unsafe extern "C" fn primary_release(device: driver::CUdevice) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let mut state = gpu.state();
        let references = &mut state.primary_references[device];
        *references = references
            .checked_sub(1)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        drop(state);
        Ok(())
    })
}

unsafe extern "C" fn primary_reset(device: driver::CUdevice) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        gpu.synchronize_device(device)
    })
}

unsafe extern "C" fn primary_state(
    device: driver::CUdevice,
    flags: *mut c_uint,
    active: *mut c_int,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let value = gpu.state().flags[device];
        // SAFETY: `flags` and `active` are the caller's output slots; a virtual device's context is always active.
        unsafe {
            store(flags, value)?;
            store(active, 1)
        }
    })
}

unsafe extern "C" fn primary_set_flags(
    device: driver::CUdevice,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        gpu.state().flags[device] = flags;
        Ok(())
    })
}

unsafe extern "C" fn device_default_pool(
    pool: *mut driver::CUmemoryPool,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: `pool` is the caller's output slot; the device is the real one.
        check(unsafe { (gpu.driver.device_default_pool)(pool, gpu.physical) })
    })
}

unsafe extern "C" fn device_pool(
    pool: *mut driver::CUmemoryPool,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: `pool` is the caller's output slot; the device is the real one.
        check(unsafe { (gpu.driver.device_pool)(pool, gpu.physical) })
    })
}

unsafe extern "C" fn device_set_pool(
    device: driver::CUdevice,
    pool: driver::CUmemoryPool,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: the driver validates the pool; the device is the real one.
        check(unsafe { (gpu.driver.device_set_pool)(gpu.physical, pool) })
    })
}

unsafe extern "C" fn context_create(
    context: *mut driver::CUcontext,
    _parameters: *mut driver::CUctxCreateParams,
    _flags: c_uint,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        let created = gpu.create_context(device)?;
        // SAFETY: the context was just created.
        check(unsafe { (gpu.driver.context_push)(handle(created)) })?;
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, handle(created)) }
    })
}

unsafe extern "C" fn context_destroy(context: driver::CUcontext) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let owned = gpu
            .state()
            .contexts
            .get(&context.addr())
            .copied()
            .filter(|owned| owned.is_created)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        if gpu.current_context()? == context.addr() {
            let mut popped = ptr::null_mut();
            // SAFETY: the context is current on this thread, so there is one to pop.
            check(unsafe { (gpu.driver.context_pop)(&raw mut popped) })?;
        }

        // SAFETY: the green context was created by the providers and is destroyed once.
        check(unsafe { (gpu.driver.green_destroy)(handle(owned.green)) })?;
        gpu.state().contexts.remove(&context.addr());
        Ok(())
    })
}

unsafe extern "C" fn context_current(context: *mut driver::CUcontext) -> driver::CUresult {
    status(|| {
        let current = gpu()?.current_context()?;
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, handle(current)) }
    })
}

unsafe extern "C" fn context_device(device: *mut driver::CUdevice) -> driver::CUresult {
    status(|| {
        let current = ordinal(gpu()?.current_device()?)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, current) }
    })
}

unsafe extern "C" fn enable_peer_access(
    peer: driver::CUcontext,
    _flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        gpu.enable_peer_access(gpu.current_device()?, gpu.context_device(peer.addr())?)
    })
}

unsafe extern "C" fn disable_peer_access(peer: driver::CUcontext) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        gpu.disable_peer_access(gpu.current_device()?, gpu.context_device(peer.addr())?)
    })
}

unsafe extern "C" fn green_create(
    green: *mut driver::CUgreenCtx,
    description: driver::CUdevResourceDesc,
    device: driver::CUdevice,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let (gpu, device) = device_index(device)?;
        if green.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: `green` is the caller's output slot; the device is the real one.
        check(unsafe { (gpu.driver.green_create)(green, description, gpu.physical, flags) })?;
        // SAFETY: the driver wrote the new green context.
        let created = unsafe { green.read() };
        gpu.state().greens.insert(created.addr(), device);
        Ok(())
    })
}

unsafe extern "C" fn green_destroy(green: driver::CUgreenCtx) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the driver validates the green context.
        check(unsafe { (gpu.driver.green_destroy)(green) })?;
        let mut state = gpu.state();
        state.greens.remove(&green.addr());
        state
            .contexts
            .retain(|_, owned| owned.green != green.addr());
        drop(state);
        Ok(())
    })
}

unsafe extern "C" fn context_from_green(
    context: *mut driver::CUcontext,
    green: driver::CUgreenCtx,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        if context.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // SAFETY: `context` is the caller's output slot; the driver validates the green context.
        check(unsafe { (gpu.driver.context_from_green)(context, green) })?;
        // SAFETY: the driver wrote the green context's context.
        let converted = unsafe { context.read() };
        let mut state = gpu.state();
        if let Some(device) = state.greens.get(&green.addr()).copied() {
            state.contexts.insert(
                converted.addr(),
                Owned {
                    device,
                    green: green.addr(),
                    is_created: false,
                },
            );
        }

        drop(state);
        Ok(())
    })
}

unsafe extern "C" fn stream_context(
    stream: driver::CUstream,
    context: *mut driver::CUcontext,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let found = gpu.stream_context(stream, gpu.runtime_device()?)?;
        // SAFETY: `context` is the caller's output slot.
        unsafe { store(context, handle(found)) }
    })
}

unsafe extern "C" fn stream_device(
    stream: driver::CUstream,
    device: *mut driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let found = ordinal(gpu()?.stream_device(stream)?)?;
        // SAFETY: `device` is the caller's output slot.
        unsafe { store(device, found) }
    })
}

unsafe extern "C" fn memory_info(
    free: *mut driver::size_t,
    total: *mut driver::size_t,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let (available, budget) = gpu.memory(gpu.current_device()?)?;
        // SAFETY: `free` and `total` are the caller's output slots.
        unsafe {
            store(free, available)?;
            store(total, budget)
        }
    })
}

/// Runs a real allocation that writes its address to a local slot, and returns the address.
fn allocated(
    allocation: impl FnOnce(*mut driver::CUdeviceptr) -> driver::CUresult,
) -> Result<u64, driver::CUresult> {
    let mut address = 0;
    check(allocation(&raw mut address))?;
    Ok(address)
}

unsafe extern "C" fn allocate(
    pointer: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.current_device()?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.driver.allocate)(slot, bytes) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, address) }
    })
}

unsafe extern "C" fn allocate_pitch(
    pointer: *mut driver::CUdeviceptr,
    pitch: *mut driver::size_t,
    width: driver::size_t,
    height: driver::size_t,
    element_bytes: c_uint,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.current_device()?;
        let mut row = 0;
        let address = allocated(|slot| {
            // SAFETY: the allocation writes the local slots.
            unsafe { (gpu.driver.allocate_pitch)(slot, &raw mut row, width, height, element_bytes) }
        })?;
        gpu.adopt(device, address, row * height, || {
            // SAFETY: the allocation was just made and is not in use.
            unsafe { (gpu.driver.free)(address) };
        })?;
        // SAFETY: `pointer` and `pitch` are the caller's output slots.
        unsafe {
            store(pointer, address)?;
            store(pitch, row)
        }
    })
}

unsafe extern "C" fn allocate_managed(
    pointer: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.current_device()?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.driver.allocate_managed)(slot, bytes, flags) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, address) }
    })
}

unsafe extern "C" fn allocate_async(
    pointer: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
    stream: driver::CUstream,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.stream_device(stream)?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.driver.allocate_async)(slot, bytes, stream) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, address) }
    })
}

unsafe extern "C" fn allocate_from_pool(
    pointer: *mut driver::CUdeviceptr,
    bytes: driver::size_t,
    pool: driver::CUmemoryPool,
    stream: driver::CUstream,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let device = gpu.stream_device(stream)?;
        let address = gpu.allocate(device, bytes, || {
            // SAFETY: the allocation writes the local slot `allocated` passes.
            allocated(|slot| unsafe { (gpu.driver.allocate_from_pool)(slot, bytes, pool, stream) })
        })?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, address) }
    })
}

unsafe extern "C" fn free(address: driver::CUdeviceptr) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the driver validates the address.
        check(unsafe { (gpu.driver.free)(address) })?;
        gpu.forget(address);
        Ok(())
    })
}

unsafe extern "C" fn free_async(
    address: driver::CUdeviceptr,
    stream: driver::CUstream,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the driver validates the address and stream.
        check(unsafe { (gpu.driver.free_async)(address, stream) })?;
        gpu.forget(address);
        Ok(())
    })
}

/// Copies an allocation property with its device replaced by the real one, and returns the virtual device it named, if any.
///
/// # Safety
///
/// `property` must be null or point to a valid property.
unsafe fn physical_property(
    gpu: &Gpu,
    property: *const driver::CUmemAllocationProp,
) -> Result<(driver::CUmemAllocationProp, Option<usize>), driver::CUresult> {
    // SAFETY: the caller guarantees a valid property or null.
    let mut property = unsafe { property.as_ref() }
        .copied()
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let device = (property.location.type_
        == driver::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE)
        // SAFETY: a device location's union holds its ordinal.
        .then(|| index(unsafe { property.location.__bindgen_anon_1.id }))
        .transpose()?;
    property.location = gpu.physical_location(property.location)?;
    Ok((property, device))
}

unsafe extern "C" fn physical_create(
    allocation: *mut driver::CUmemGenericAllocationHandle,
    bytes: driver::size_t,
    property: *const driver::CUmemAllocationProp,
    flags: c_ulonglong,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid property or null.
        let (property, device) = unsafe { physical_property(gpu, property) }?;
        let device = device.map_or_else(|| gpu.current_device(), Ok)?;
        gpu.charge(device, bytes)?;
        // SAFETY: `allocation` is the caller's output slot, and `property` is a local copy.
        let created = check(unsafe {
            (gpu.driver.physical_create)(allocation, bytes, &raw const property, flags)
        });
        if let Err(status) = created {
            gpu.refund(device, bytes);
            return Err(status);
        }

        // SAFETY: the driver wrote the handle.
        let physical = unsafe { allocation.read() };
        gpu.state().physical.insert(physical, (device, bytes));
        Ok(())
    })
}

unsafe extern "C" fn physical_release(
    allocation: driver::CUmemGenericAllocationHandle,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the driver validates the handle.
        check(unsafe { (gpu.driver.physical_release)(allocation) })?;
        gpu.forget_physical(allocation);
        Ok(())
    })
}

unsafe extern "C" fn granularity(
    granularity: *mut driver::size_t,
    property: *const driver::CUmemAllocationProp,
    option: driver::CUmemAllocationGranularity_flags,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid property or null.
        let (property, _) = unsafe { physical_property(gpu, property) }?;
        // SAFETY: `granularity` is the caller's output slot, and `property` is a local copy.
        check(unsafe { (gpu.driver.granularity)(granularity, &raw const property, option) })
    })
}

/// Reads `count` access descriptors and maps them to the real device.
///
/// # Safety
///
/// `descriptors` must point to `count` descriptors, or be null when `count` is zero.
pub(crate) unsafe fn physical_access(
    gpu: &Gpu,
    descriptors: *const driver::CUmemAccessDesc,
    count: driver::size_t,
) -> Result<Vec<driver::CUmemAccessDesc>, driver::CUresult> {
    let count = usize::try_from(count).map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if count == 0 {
        return Ok(Vec::new());
    }

    if descriptors.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    // SAFETY: the caller passes `count` descriptors.
    gpu.physical_access(unsafe { slice::from_raw_parts(descriptors, count) })
}

unsafe extern "C" fn set_access(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
    descriptors: *const driver::CUmemAccessDesc,
    count: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes `count` descriptors.
        let merged = unsafe { physical_access(gpu, descriptors, count) }?;
        // SAFETY: `merged` holds the descriptors passed with their count.
        check(unsafe {
            (gpu.driver.set_access)(
                address,
                bytes,
                merged.as_ptr(),
                merged.len() as driver::size_t,
            )
        })
    })
}

/// Reads a location and maps it to the real device.
///
/// # Safety
///
/// `location` must be null or point to a valid location.
unsafe fn physical_location(
    gpu: &Gpu,
    location: *const driver::CUmemLocation,
) -> Result<driver::CUmemLocation, driver::CUresult> {
    // SAFETY: the caller guarantees a valid location or null.
    let location = unsafe { location.as_ref() }
        .copied()
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    gpu.physical_location(location)
}

unsafe extern "C" fn get_access(
    flags: *mut c_ulonglong,
    location: *const driver::CUmemLocation,
    address: driver::CUdeviceptr,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid location or null.
        let location = unsafe { physical_location(gpu, location) }?;
        // SAFETY: `flags` is the caller's output slot, and `location` is a local copy.
        check(unsafe { (gpu.driver.get_access)(flags, &raw const location, address) })
    })
}

pub(crate) unsafe extern "C" fn pool_create(
    pool: *mut driver::CUmemoryPool,
    properties: *const driver::CUmemPoolProps,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes valid properties or null.
        let mut properties = unsafe { properties.as_ref() }
            .copied()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        properties.location = gpu.physical_location(properties.location)?;
        // SAFETY: `pool` is the caller's output slot, and `properties` is a local copy.
        check(unsafe { (gpu.driver.pool_create)(pool, &raw const properties) })
    })
}

pub(crate) unsafe extern "C" fn pool_set_access(
    pool: driver::CUmemoryPool,
    descriptors: *const driver::CUmemAccessDesc,
    count: driver::size_t,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes `count` descriptors.
        let merged = unsafe { physical_access(gpu, descriptors, count) }?;
        // SAFETY: `merged` holds the descriptors passed with their count.
        check(unsafe {
            (gpu.driver.pool_set_access)(pool, merged.as_ptr(), merged.len() as driver::size_t)
        })
    })
}

pub(crate) unsafe extern "C" fn pool_get_access(
    flags: *mut driver::CUmemAccess_flags,
    pool: driver::CUmemoryPool,
    location: *mut driver::CUmemLocation,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid location or null.
        let mut location = unsafe { physical_location(gpu, location) }?;
        // SAFETY: `flags` is the caller's output slot, and `location` is a local copy.
        check(unsafe { (gpu.driver.pool_get_access)(flags, pool, &raw mut location) })
    })
}

unsafe extern "C" fn default_pool(
    pool: *mut driver::CUmemoryPool,
    location: *mut driver::CUmemLocation,
    kind: driver::CUmemAllocationType,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid location or null.
        let mut location = unsafe { physical_location(gpu, location) }?;
        // SAFETY: `pool` is the caller's output slot, and `location` is a local copy.
        check(unsafe { (gpu.driver.default_pool)(pool, &raw mut location, kind) })
    })
}

unsafe extern "C" fn get_pool(
    pool: *mut driver::CUmemoryPool,
    location: *mut driver::CUmemLocation,
    kind: driver::CUmemAllocationType,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid location or null.
        let mut location = unsafe { physical_location(gpu, location) }?;
        // SAFETY: `pool` is the caller's output slot, and `location` is a local copy.
        check(unsafe { (gpu.driver.get_pool)(pool, &raw mut location, kind) })
    })
}

unsafe extern "C" fn set_pool(
    location: *mut driver::CUmemLocation,
    kind: driver::CUmemAllocationType,
    pool: driver::CUmemoryPool,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes a valid location or null.
        let mut location = unsafe { physical_location(gpu, location) }?;
        // SAFETY: `location` is a local copy; the driver validates the pool.
        check(unsafe { (gpu.driver.set_pool)(&raw mut location, kind, pool) })
    })
}

unsafe extern "C" fn advise(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
    advice: driver::CUmem_advise,
    location: driver::CUmemLocation,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let location = gpu.physical_location(location)?;
        // SAFETY: the driver validates the range.
        check(unsafe { (gpu.driver.advise)(address, bytes, advice, location) })
    })
}

unsafe extern "C" fn prefetch(
    address: driver::CUdeviceptr,
    bytes: driver::size_t,
    location: driver::CUmemLocation,
    flags: c_uint,
    stream: driver::CUstream,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        let location = gpu.physical_location(location)?;
        // SAFETY: the driver validates the range and stream.
        check(unsafe { (gpu.driver.prefetch)(address, bytes, location, flags, stream) })
    })
}

/// Replaces a device ordinal or context the real driver reported for `address` with the virtual device's.
///
/// # Safety
///
/// `data` must hold the attribute's value, as the real driver wrote it.
unsafe fn virtualize_attribute(
    gpu: &Gpu,
    attribute: driver::CUpointer_attribute,
    data: *mut c_void,
    address: driver::CUdeviceptr,
) -> Status {
    match attribute {
        driver::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL => {
            let device = ordinal(gpu.reported_device(address)?)?;
            // SAFETY: the caller guarantees `data` holds the ordinal.
            unsafe { data.cast::<c_int>().write(device) };
        }
        driver::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT => {
            let context = gpu.devices[gpu.reported_device(address)?].context;
            // SAFETY: the caller guarantees `data` holds the context.
            unsafe { data.cast::<driver::CUcontext>().write(handle(context)) };
        }
        _ => {}
    }
    Ok(())
}

unsafe extern "C" fn pointer_attribute(
    data: *mut c_void,
    attribute: driver::CUpointer_attribute,
    address: driver::CUdeviceptr,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: `data` is the caller's output slot for the attribute.
        check(unsafe { (gpu.driver.pointer_attribute)(data, attribute, address) })?;
        // SAFETY: the real driver wrote the attribute's value to `data`.
        unsafe { virtualize_attribute(gpu, attribute, data, address) }
    })
}

unsafe extern "C" fn pointer_attributes(
    count: c_uint,
    attributes: *mut driver::CUpointer_attribute,
    data: *mut *mut c_void,
    address: driver::CUdeviceptr,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller passes `count` attributes and output slots.
        check(unsafe { (gpu.driver.pointer_attributes)(count, attributes, data, address) })?;
        for position in 0..count as usize {
            // SAFETY: the caller passes `count` attributes and output slots, which the real driver filled.
            unsafe {
                virtualize_attribute(
                    gpu,
                    attributes.add(position).read(),
                    data.add(position).read(),
                    address,
                )?;
            }
        }
        Ok(())
    })
}

unsafe extern "C" fn kernel_attribute(
    value: *mut c_int,
    attribute: driver::CUfunction_attribute,
    kernel: driver::CUkernel,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: `value` is the caller's output slot; the device is the real one.
        check(unsafe { (gpu.driver.kernel_attribute)(value, attribute, kernel, gpu.physical) })
    })
}

unsafe extern "C" fn kernel_set_attribute(
    attribute: driver::CUfunction_attribute,
    value: c_int,
    kernel: driver::CUkernel,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: the driver validates the kernel; the device is the real one.
        check(unsafe { (gpu.driver.kernel_set_attribute)(attribute, value, kernel, gpu.physical) })
    })
}

unsafe extern "C" fn kernel_set_cache_config(
    kernel: driver::CUkernel,
    config: driver::CUfunc_cache,
    device: driver::CUdevice,
) -> driver::CUresult {
    status(|| {
        let (gpu, _) = device_index(device)?;
        // SAFETY: the driver validates the kernel; the device is the real one.
        check(unsafe { (gpu.driver.kernel_set_cache_config)(kernel, config, gpu.physical) })
    })
}

/// Returns the virtualized function behind an entry point the real driver handed out, or the real one.
///
/// Entry points are looked up by base name and CUDA version, so the real address decides which versioned symbol was meant.
pub(crate) fn entry_point(symbol: &CStr, real_function: *mut c_void) -> *mut c_void {
    let base = symbol.to_string_lossy();
    for suffix in ["", "_v2", "_v3", "_v4", "_v5"] {
        let Ok(name) = CString::new(format!("{base}{suffix}")) else {
            continue;
        };
        let Some(function) = virtualized(&name) else {
            continue;
        };
        // SAFETY: only the symbol's address is compared.
        let address = unsafe { real::DRIVER.symbol::<*const ()>(&name) };
        if address.is_some_and(|address| address.cast_mut().cast() == real_function) {
            return function.cast_mut().cast();
        }
    }
    real_function
}

unsafe extern "C" fn proc_address(
    symbol: *const c_char,
    function: *mut *mut c_void,
    version: c_int,
    flags: driver::cuuint64_t,
    result: *mut driver::CUdriverProcAddressQueryResult,
) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        // SAFETY: the caller's arguments go to the real driver unchanged.
        check(unsafe { (gpu.driver.proc_address)(symbol, function, version, flags, result) })?;
        if symbol.is_null() || function.is_null() {
            return Ok(());
        }

        // SAFETY: the real driver accepted `symbol` as a nul-terminated name and wrote `function`.
        unsafe { function.write(entry_point(CStr::from_ptr(symbol), function.read())) };
        Ok(())
    })
}
