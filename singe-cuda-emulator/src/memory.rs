use std::{ffi::c_uint, ptr, slice, task::Poll};

use singe_cuda_sys::driver;

use crate::machine::{Machine, Status, size, submit_status};

/// Where the bytes of a copy live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Host,
    Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostKind {
    Pinned,
    Managed,
}

impl Machine {
    /// Allocates `bytes` of zeroed memory on `device` and returns its address, or zero for an empty allocation.
    pub(crate) fn allocate(&self, device: usize, bytes: u64) -> Result<u64, driver::CUresult> {
        if bytes == 0 {
            return Ok(0);
        }

        let len = size(bytes)?;
        let address = self
            .host(move |memory| memory.allocate(device, len, 256))
            .map_err(|_| driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        self.state().allocations.insert(address, (device, bytes));
        Ok(address)
    }

    /// Frees an allocation once the commands of its device that may still use it finish.
    pub(crate) fn free(&self, address: u64) -> Status {
        if address == 0 {
            return Ok(());
        }

        if self.is_graph_memory(address) {
            return self.free_graph_memory(address);
        }

        if self.state().host_kind(address) == Some(HostKind::Managed) {
            return self.free_host(address, HostKind::Managed);
        }

        let (device, _) = self
            .state()
            .allocations
            .get(&address)
            .copied()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        self.synchronize_device(device)?;
        self.host(move |memory| memory.free(address))?;
        self.state().allocations.remove(&address);
        self.return_to_pool(address);
        Ok(())
    }

    pub(crate) fn allocate_host(
        &self,
        bytes: u64,
        kind: HostKind,
    ) -> Result<u64, driver::CUresult> {
        if bytes == 0 {
            return Ok(0);
        }

        let len = size(bytes)?;
        let address = self
            .host(move |memory| memory.allocate_host(len))
            .map_err(|_| driver::CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
        self.state().host.insert(address, (bytes, kind));
        Ok(address)
    }

    pub(crate) fn allocate_managed(
        &self,
        bytes: u64,
        flags: c_uint,
    ) -> Result<u64, driver::CUresult> {
        let flags = driver::CUmemAttach_flags(flags);
        if bytes == 0
            || (flags != driver::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL
                && flags != driver::CUmemAttach_flags::CU_MEM_ATTACH_HOST)
        {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        self.allocate_host(bytes, HostKind::Managed)
    }

    pub(crate) fn free_host(&self, address: u64, kind: HostKind) -> Status {
        if address == 0 {
            return Ok(());
        }

        if self.state().host_kind(address) != Some(kind) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // Every device reaches host memory, so any of them may still use it.
        for device in 0..self.devices.len() {
            self.synchronize_device(device)?;
        }

        self.host(move |memory| memory.free_host(address))?;
        self.state().host.remove(&address);
        Ok(())
    }

    pub(crate) fn require_managed(&self, address: u64, bytes: u64) -> Status {
        let allocation = self.state().host_allocation(address);
        match allocation {
            Some((start, len, HostKind::Managed)) if address + bytes <= start + len => Ok(()),
            _ => Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
        }
    }

    pub(crate) fn host_device_pointer(
        &self,
        address: u64,
        flags: c_uint,
    ) -> Result<u64, driver::CUresult> {
        if flags != 0 || self.state().host_allocation(address).is_none() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        Ok(address)
    }

    /// Returns which side of a unified-address copy `address` is on.
    pub(crate) fn side(&self, address: u64) -> Side {
        if self.state().is_device_address(address) {
            Side::Device
        } else {
            Side::Host
        }
    }

    /// Copies `count` bytes in `stream`'s order; host memory is read when the copy is submitted and written when it runs.
    ///
    /// # Safety
    ///
    /// A host `source` must be valid for reads of `count` bytes whenever the copy is submitted, now or by a graph launch, and a host `destination` for writes of `count` bytes until each copy completes.
    pub(crate) unsafe fn copy(
        &self,
        destination: (u64, Side),
        source: (u64, Side),
        count: u64,
        stream: driver::CUstream,
        device: usize,
    ) -> Status {
        if count == 0 {
            return Ok(());
        }

        let len = size(count)?;
        let (to, from) = (destination.0, source.0);
        let sides = (destination.1, source.1);
        self.enqueue(stream, device, move |stream| {
            let submission = match sides {
                (Side::Host, Side::Host) => stream.host_task(move |_| {
                    // SAFETY: the caller guarantees both host ranges are valid for `count` bytes until the copy completes.
                    unsafe { ptr::copy(from as *const u8, to as *mut u8, len) };
                    Poll::Ready(Ok(()))
                }),
                (Side::Device, Side::Host) => {
                    // SAFETY: the caller guarantees the host source is valid for reads of `count` bytes when the copy is submitted.
                    let bytes = unsafe { slice::from_raw_parts(from as *const u8, len) }.to_vec();
                    stream.host_task(move |memory| Poll::Ready(memory.write(to, &bytes)))
                }
                (Side::Host, Side::Device) => stream.host_task(move |memory| {
                    let bytes = memory.read(from, len)?;
                    // SAFETY: the caller guarantees the host destination stays valid for writes of `count` bytes until the copy completes.
                    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, len) };
                    Poll::Ready(Ok(()))
                }),
                (Side::Device, Side::Device) => {
                    stream.host_task(move |memory| Poll::Ready(memory.copy(from, to, len)))
                }
            };
            drop(submission.map_err(|error| submit_status(&error))?);
            Ok(())
        })
    }

    /// Sets `count` bytes at `address` to `value` in `stream`'s order.
    pub(crate) fn fill(
        &self,
        address: u64,
        value: u8,
        count: u64,
        stream: driver::CUstream,
        device: usize,
    ) -> Status {
        self.fill_pattern(address, &[value], count, stream, device)
    }

    pub(crate) fn fill_pattern(
        &self,
        address: u64,
        pattern: &[u8],
        count: u64,
        stream: driver::CUstream,
        device: usize,
    ) -> Status {
        if count == 0 {
            return Ok(());
        }

        let len = size(count)?;
        let pattern = pattern.to_vec();
        self.enqueue(stream, device, move |stream| {
            let bytes = pattern.repeat(len);
            drop(
                stream
                    .host_task(move |memory| Poll::Ready(memory.write(address, &bytes)))
                    .map_err(|error| submit_status(&error))?,
            );
            Ok(())
        })
    }
}
