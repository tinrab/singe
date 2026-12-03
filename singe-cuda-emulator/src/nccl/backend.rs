use std::sync::Arc;

use singe_cuda_sys::runtime;
use singe_nccl_sys as sys;
use singe_ptx::emulator::Topology;

use crate::{
    gpu, machine,
    nccl::{
        Outcome,
        collective::{Clique, Part},
        gin::{Layout, Placement},
    },
};

/// A multicast object: its handle and the address it is mapped at.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Multicast {
    pub(crate) handle: u64,
    pub(crate) base: u64,
}

/// A host put: `bytes` from `source` into rank `peer`'s part of window `sequence` of clique `clique`, at `offset`.
pub(crate) struct Put {
    pub(crate) source: u64,
    pub(crate) clique: usize,
    pub(crate) sequence: u64,
    pub(crate) peer: usize,
    pub(crate) offset: u64,
    pub(crate) bytes: usize,
}

/// A host signal, by receiver, sender, signal index, and context.
pub(crate) type SignalKey = (usize, usize, i32, i32);

/// What the NCCL front end needs from the machine that runs it.
pub(crate) trait Backend: Sync {
    /// Returns the device current on this thread as the runtime sees it, making device 0 current if none is.
    fn current_device(&self) -> Result<usize, sys::ncclResult_t>;

    fn device_count(&self) -> usize;

    fn topology(&self) -> Topology;

    fn has_multicast(&self) -> bool;

    /// Returns a new handle value for a communicator, distinct from every other handle the backend gave out.
    fn handle(&self) -> usize;

    /// Returns the first failure on `device`, which `ncclCommGetAsyncError` and `ncclGetLastError` report.
    fn failure(&self, device: usize) -> Option<String>;

    /// Returns the first failure on any device.
    fn last_failure(&self) -> Option<String>;

    /// Issues the parts one rank runs on one stream, which finish together.
    fn issue(&self, stream: runtime::cudaStream_t, device: usize, parts: Vec<Part>) -> Outcome;

    /// Waits for every stream of `device`.
    fn synchronize(&self, device: usize) -> Outcome;

    /// Queues an optional put, then a signal, on `stream`.
    fn put_signal(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        put: Option<Put>,
        signal: SignalKey,
    ) -> Outcome;

    /// Queues a wait on `stream` until each signal has arrived as often as its count asks, then takes the counts.
    fn wait_signals(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        waits: Vec<(SignalKey, u64)>,
    ) -> Outcome;

    /// Allocates `bytes` of device memory on `device`.
    fn allocate(&self, device: usize, bytes: u64) -> Result<u64, sys::ncclResult_t>;

    fn free(&self, address: u64) -> Outcome;

    /// Copies `bytes` from the host to `address` and waits for the copy.
    fn write(&self, device: usize, address: u64, bytes: Vec<u8>) -> Outcome;

    /// Returns the granularity of physical memory and reserved ranges.
    fn granularity(&self) -> u64;

    /// Creates `size` bytes of physical memory on `device`, a multiple of the granularity.
    fn allocate_physical(&self, device: usize, size: u64) -> Result<u64, sys::ncclResult_t>;

    fn release_physical(&self, physical: u64) -> Outcome;

    /// Reserves `size` bytes of address space aligned to `alignment`, with no memory mapped in it.
    fn reserve(&self, size: u64, alignment: u64) -> Result<u64, sys::ncclResult_t>;

    fn free_reservation(&self, address: u64, size: u64) -> Outcome;

    /// Maps the first `size` bytes of `physical` at `address`, readable and writable from each of `devices`.
    fn map(&self, address: u64, size: u64, physical: u64, devices: &[usize]) -> Outcome;

    fn unmap(&self, address: u64, size: u64) -> Outcome;

    /// Creates and maps a multicast object over `devices`, or returns `None` when the machine has no multicast.
    fn multicast(
        &self,
        devices: &[usize],
        bytes: u64,
    ) -> Result<Option<Multicast>, sys::ncclResult_t>;

    /// Binds `size` bytes of `device`'s physical memory `physical`, from `physical_offset`, into `multicast` at `offset`.
    fn bind_multicast(
        &self,
        multicast: Multicast,
        offset: u64,
        device: usize,
        physical: u64,
        physical_offset: u64,
        size: u64,
    ) -> Outcome;

    fn unbind_multicast(&self, multicast: Multicast, offset: u64, device: usize) -> Outcome;

    /// Places a rank's GIN state on `device` and proxies its queues until [`Backend::uninstall_gin`].
    fn install_gin(
        &self,
        layout: &Layout,
        device: usize,
        clique: usize,
        rank: usize,
        owner: u64,
    ) -> Result<Placement, sys::ncclResult_t>;

    /// Stops proxying the GIN state of the device communicator `owner` and frees it.
    fn uninstall_gin(&self, owner: u64) -> Outcome;
}

/// Returns the installed backend: the PTX emulator or the virtual GPUs.
pub(crate) fn backend() -> Result<&'static dyn Backend, sys::ncclResult_t> {
    if let Some(machine) = machine::installed() {
        return Ok(machine);
    }

    let gpu = gpu::installed().ok_or(sys::ncclResult_t::ncclSystemError)?;
    Ok(gpu)
}
