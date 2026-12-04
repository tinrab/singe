use std::{
    collections::BTreeSet,
    ffi::{c_int, c_void},
    ptr, slice,
};

use singe_cuda_sys::{driver, runtime};

use crate::{
    driver_api,
    machine::{Machine, index, machine, size, store},
    runtime_api::{self, status},
};

pub(crate) struct Pool {
    device: usize,
    release_threshold: u64,
    follow_event_dependencies: c_int,
    allow_opportunistic: c_int,
    allow_internal_dependencies: c_int,
    used: u64,
    used_high: u64,
    accessors: BTreeSet<usize>,
}

impl Pool {
    fn new(device: usize) -> Self {
        Self {
            device,
            release_threshold: 0,
            follow_event_dependencies: 1,
            allow_opportunistic: 1,
            allow_internal_dependencies: 1,
            used: 0,
            used_high: 0,
            accessors: BTreeSet::new(),
        }
    }

    fn reuse(&mut self, attribute: runtime::cudaMemPoolAttr) -> Option<&mut c_int> {
        match attribute {
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES => {
                Some(&mut self.follow_event_dependencies)
            }
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC => {
                Some(&mut self.allow_opportunistic)
            }
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES => {
                Some(&mut self.allow_internal_dependencies)
            }
            _ => None,
        }
    }
}

impl Machine {
    pub(crate) fn current_pool(&self, device: usize) -> Result<usize, driver::CUresult> {
        self.device(device)?;
        let mut state = self.state();
        if let Some(&pool) = state.current_pools.get(&device) {
            return Ok(pool);
        }

        let pool = state.handle();
        state.pools.insert(pool, Pool::new(device));
        state.default_pools.insert(device, pool);
        state.current_pools.insert(device, pool);
        drop(state);
        Ok(pool)
    }

    fn default_pool(&self, device: usize) -> Result<usize, driver::CUresult> {
        if let Some(&pool) = self.state().default_pools.get(&device) {
            return Ok(pool);
        }

        self.current_pool(device)?;
        Ok(self.state().default_pools[&device])
    }

    pub(crate) fn allocate_from_pool(
        &self,
        pool: usize,
        bytes: u64,
    ) -> Result<u64, driver::CUresult> {
        let device = self
            .state()
            .pools
            .get(&pool)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .device;
        let address = self.allocate(device, bytes)?;
        let mut state = self.state();
        if let Some(pooled) = state.pools.get_mut(&pool) {
            pooled.used += bytes;
            pooled.used_high = pooled.used_high.max(pooled.used);
        }

        state.pooled.insert(address, (pool, bytes));
        drop(state);
        Ok(address)
    }

    pub(crate) fn return_to_pool(&self, address: u64) {
        let mut state = self.state();
        if let Some((pool, bytes)) = state.pooled.remove(&address)
            && let Some(pool) = state.pools.get_mut(&pool)
        {
            pool.used -= bytes;
        }
    }
}

fn with_pool<T>(
    pool: runtime::cudaMemPool_t,
    body: impl FnOnce(&mut Pool) -> Result<T, driver::CUresult>,
) -> Result<T, driver::CUresult> {
    let machine = machine()?;
    let mut state = machine.state();
    body(
        state
            .pools
            .get_mut(&pool.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?,
    )
}

fn pool_device(pool: runtime::cudaMemPool_t) -> Result<usize, driver::CUresult> {
    with_pool(pool, |pool| Ok(pool.device))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceGetDefaultMemPool")
)]
pub(crate) unsafe extern "C" fn default_pool(
    pool: *mut runtime::cudaMemPool_t,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let handle = machine()?.default_pool(index(device)?)?;
        // SAFETY: `pool` is the caller's output slot.
        unsafe { store(pool, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceGetMemPool"))]
pub(crate) unsafe extern "C" fn current_pool(
    pool: *mut runtime::cudaMemPool_t,
    device: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let handle = machine()?.current_pool(index(device)?)?;
        // SAFETY: `pool` is the caller's output slot.
        unsafe { store(pool, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceSetMemPool"))]
pub(crate) unsafe extern "C" fn set_current_pool(
    device: c_int,
    pool: runtime::cudaMemPool_t,
) -> runtime::cudaError_t {
    status(|| {
        let device = index(device)?;
        if pool_device(pool)? != device {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_DEVICE);
        }

        let machine = machine()?;
        machine.default_pool(device)?;
        machine.state().current_pools.insert(device, pool.addr());
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolCreate"))]
pub(crate) unsafe extern "C" fn create(
    pool: *mut runtime::cudaMemPool_t,
    properties: *const runtime::cudaMemPoolProps,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes valid pool properties.
        let properties =
            unsafe { properties.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if properties.allocType != driver::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let device = driver_api::location_device(properties.location)?;
        let machine = machine()?;
        machine.device(device)?;
        let handle = {
            let mut state = machine.state();
            let handle = state.handle();
            state.pools.insert(handle, Pool::new(device));
            handle
        };
        // SAFETY: `pool` is the caller's output slot.
        unsafe { store(pool, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolDestroy"))]
pub(crate) unsafe extern "C" fn destroy(pool: runtime::cudaMemPool_t) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let mut state = machine.state();
        if state
            .default_pools
            .values()
            .any(|&default| default == pool.addr())
        {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        state
            .pools
            .remove(&pool.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // A device whose current pool this was goes back to its default pool, as in CUDA.
        let defaults = state.default_pools.clone();
        for (device, current) in &mut state.current_pools {
            if *current == pool.addr() {
                *current = defaults[device];
            }
        }

        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolSetAttribute"))]
pub(crate) unsafe extern "C" fn set_attribute(
    pool: runtime::cudaMemPool_t,
    attribute: runtime::cudaMemPoolAttr,
    value: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        if value.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        with_pool(pool, |pool| {
            if let Some(reuse) = pool.reuse(attribute) {
                // SAFETY: reuse attributes take an `int`.
                *reuse = unsafe { value.cast::<c_int>().read() };
                return Ok(());
            }

            match attribute {
                runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD => {
                    // SAFETY: the release threshold is a `cuuint64_t`.
                    pool.release_threshold = unsafe { value.cast::<u64>().read() };
                }
                // Only zero resets a high-water mark; the emulator reserves exactly what is used.
                runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH
                | runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_USED_MEM_HIGH => {
                    // SAFETY: high-water marks are `cuuint64_t`.
                    if unsafe { value.cast::<u64>().read() } != 0 {
                        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
                    }

                    pool.used_high = pool.used;
                }
                _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
            }
            Ok(())
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolGetAttribute"))]
pub(crate) unsafe extern "C" fn get_attribute(
    pool: runtime::cudaMemPool_t,
    attribute: runtime::cudaMemPoolAttr,
    value: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        if let Some(flag) = with_pool(pool, |pool| Ok(pool.reuse(attribute).copied()))? {
            // SAFETY: reuse attributes take an `int` slot.
            return unsafe { store(value.cast::<c_int>(), flag) };
        }

        let bytes = with_pool(pool, |pool| match attribute {
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD => {
                Ok(pool.release_threshold)
            }
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT
            | runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT => Ok(pool.used),
            runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH
            | runtime::cudaMemPoolAttr::CU_MEMPOOL_ATTR_USED_MEM_HIGH => Ok(pool.used_high),
            _ => Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
        })?;
        // SAFETY: byte counts take a `cuuint64_t` slot.
        unsafe { store(value.cast::<u64>(), bytes) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolSetAccess"))]
pub(crate) unsafe extern "C" fn set_access(
    pool: runtime::cudaMemPool_t,
    descriptors: *const runtime::cudaMemAccessDesc,
    count: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let owner = pool_device(pool)?;
        let descriptors = if count == 0 {
            &[][..]
        } else if descriptors.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        } else {
            // SAFETY: the caller passes `count` descriptors.
            unsafe { slice::from_raw_parts(descriptors, size(count)?) }
        };
        for descriptor in descriptors {
            let accessor = driver_api::location_device(descriptor.location)?;
            let is_granted =
                descriptor.flags != driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE;
            if accessor == owner {
                if !is_granted {
                    return Err(driver::CUresult::CUDA_ERROR_INVALID_DEVICE);
                }

                continue;
            }

            // The emulator checks access by owning device, so a grant reaches the owner's other memory too, and a revoked grant keeps peer access on.
            if is_granted && !machine()?.state().peers.contains(&(accessor, owner)) {
                driver_api::peer_access(accessor, owner, true)?;
            }

            with_pool(pool, |pool| {
                if is_granted {
                    pool.accessors.insert(accessor);
                } else {
                    pool.accessors.remove(&accessor);
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolGetAccess"))]
pub(crate) unsafe extern "C" fn get_access(
    flags: *mut runtime::cudaMemAccessFlags,
    pool: runtime::cudaMemPool_t,
    location: *mut runtime::cudaMemLocation,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes a valid location.
        let location =
            unsafe { location.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let accessor = driver_api::location_device(*location)?;
        let is_granted = with_pool(pool, |pool| {
            Ok(accessor == pool.device || pool.accessors.contains(&accessor))
        })?;
        let granted = if is_granted {
            driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        } else {
            driver::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE
        };
        // SAFETY: `flags` is the caller's output slot.
        unsafe { store(flags, granted) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMemPoolTrimTo"))]
pub(crate) unsafe extern "C" fn trim(
    pool: runtime::cudaMemPool_t,
    _keep: driver::size_t,
) -> runtime::cudaError_t {
    // The emulator frees pool memory when it is freed, so a pool holds nothing to trim.
    status(|| pool_device(pool).map(|_| ()))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaMallocFromPoolAsync"))]
pub(crate) unsafe extern "C" fn allocate_async(
    address: *mut *mut c_void,
    bytes: driver::size_t,
    pool: runtime::cudaMemPool_t,
    stream: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let allocated = match machine.capture_allocation(stream, pool_device(pool)?, bytes)? {
            Some(captured) => captured,
            None => machine.allocate_from_pool(pool.addr(), bytes)?,
        };
        runtime_api::store_device_pointer(address, allocated)
    })
}
