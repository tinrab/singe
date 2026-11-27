use std::{
    ptr,
    sync::{
        Mutex, OnceLock,
        atomic::{self, Ordering},
    },
    thread,
    time::Duration,
};

use singe_cuda_sys::driver::{CUresult, CUstream, CUstream_flags};
use singe_nccl_sys::ncclResult_t;
use singe_ptx::emulator::ExecutionError;

use crate::{
    gpu::{Gpu, check, handle, installed},
    machine::Status,
    nccl::{
        Outcome,
        collective::lock,
        cuda,
        gin::{self, Layout, Placement, ProxyMemory},
        invalid,
    },
};

/// Bytes of the proxy's staging buffer, enough for an inline put or a signal word in device memory.
const STAGING_BYTES: usize = 64;

/// How long the proxy sleeps after a pass that found no descriptor.
const IDLE_INTERVAL: Duration = Duration::from_micros(50);

/// A device communicator's GIN state, in mapped pinned host memory that kernels and the proxy share.
struct Block {
    host: usize,
    device: u64,
    bytes: u64,
}

/// The stream the proxy copies on, and its staging buffer of mapped pinned host memory.
#[derive(Clone, Copy)]
struct Channel {
    stream: usize,
    host: usize,
    device: u64,
}

/// The GPU backend's GIN proxy: the blocks it serves and the thread that serves them.
#[derive(Default)]
pub(crate) struct Proxy {
    blocks: Mutex<Vec<Block>>,
    channel: OnceLock<Result<Channel, CUresult>>,
}

impl Gpu {
    /// Creates the proxy's stream and staging buffer on device 0 and starts the proxy thread, once.
    ///
    /// Both are made at the first device communicator with GIN, before any kernel waits on a signal, since allocating pinned memory may wait for the real GPU to go idle.
    fn start_proxy(&self) -> Status {
        self.gin
            .channel
            .get_or_init(|| {
                let device = &self.devices[0];
                let channel = self.with_context(device.context, || {
                    let mut stream: CUstream = ptr::null_mut();
                    // SAFETY: `stream` is a local output slot; the green context is device 0's own.
                    check(unsafe {
                        (self.driver.green_stream_create)(
                            &raw mut stream,
                            handle(device.green),
                            CUstream_flags::CU_STREAM_NON_BLOCKING.0,
                            0,
                        )
                    })?;
                    let (host, address) = self.allocate_mapped(STAGING_BYTES)?;
                    Ok(Channel {
                        stream: stream.addr(),
                        host,
                        device: address,
                    })
                })?;
                let context = device.context;
                thread::Builder::new()
                    .name("singe-nccl-gin-proxy".into())
                    .spawn(move || serve(channel, context))
                    .map_err(|_| CUresult::CUDA_ERROR_OPERATING_SYSTEM)?;
                Ok(channel)
            })
            .as_ref()
            .map(|_| ())
            .map_err(|status| *status)
    }

    /// Places a rank's GIN state in mapped pinned host memory, where the proxy thread reads its queues as kernels write them.
    pub(crate) fn place_gin(
        &self,
        layout: &Layout,
        device: usize,
        clique: usize,
        rank: usize,
        owner: u64,
    ) -> Result<Placement, ncclResult_t> {
        self.start_proxy().map_err(cuda)?;
        let bytes = usize::try_from(layout.bytes()).map_err(invalid)?;
        let context = self.device(device).map_err(cuda)?.context;
        let (host, address) = self
            .with_context(context, || self.allocate_mapped(bytes))
            .map_err(cuda)?;
        let placement = gin::install(layout, address, clique, rank, owner, |block| {
            // SAFETY: the allocation holds `bytes` bytes, as many as the block, and no kernel reads it before this returns.
            unsafe {
                ptr::copy_nonoverlapping(
                    block.as_ptr(),
                    ptr::with_exposed_provenance_mut::<u8>(host),
                    block.len(),
                );
            }
            Ok(())
        })
        .inspect_err(|_| {
            // SAFETY: the memory was allocated above, and nothing else holds it.
            unsafe { (self.driver.host_free)(handle(host)) };
        })?;
        lock(&self.gin.blocks).push(Block {
            host,
            device: address,
            bytes: layout.bytes(),
        });
        Ok(placement)
    }

    /// Stops proxying the GIN state of the device communicator `owner` and frees it.
    pub(crate) fn remove_gin(&self, owner: u64) -> Outcome {
        let Some(address) = gin::uninstall(owner) else {
            return Ok(());
        };
        let mut blocks = lock(&self.gin.blocks);
        let Some(position) = blocks.iter().position(|block| block.device == address) else {
            return Ok(());
        };
        let block = blocks.swap_remove(position);
        drop(blocks);
        // SAFETY: the proxy no longer serves the block, and the device communicator's kernels have finished with it.
        check(unsafe { (self.driver.host_free)(handle(block.host)) }).map_err(cuda)
    }
}

/// Runs the proxy thread: performs every descriptor the kernels post, until one fails.
fn serve(channel: Channel, context: usize) {
    let Some(gpu) = installed() else {
        return;
    };
    // SAFETY: the context is device 0's, which the providers created.
    if check(unsafe { (gpu.driver.context_set_current)(handle(context)) }).is_err() {
        return;
    }

    let mut memory = Memory { gpu, channel };
    loop {
        match gin::poll(&mut memory) {
            Ok(true) => {}
            Ok(false) => thread::sleep(IDLE_INTERVAL),
            Err(error) => {
                for device in 0..gpu.devices.len() {
                    gpu.fail(device, format!("the gin proxy stopped: {error}"));
                }
                return;
            }
        }
    }
}

/// The memory the proxy works in: GIN blocks directly, and device memory through copies on its stream.
struct Memory {
    gpu: &'static Gpu,
    channel: Channel,
}

impl Memory {
    /// Returns the host address of `len` bytes at `address`, when they sit in a GIN block.
    fn host(&self, address: u64, len: usize) -> Option<usize> {
        lock(&self.gpu.gin.blocks)
            .iter()
            .find(|block| {
                address >= block.device
                    && (address - block.device)
                        .checked_add(len as u64)
                        .is_some_and(|end| end <= block.bytes)
            })
            .map(|block| block.host + (address - block.device) as usize)
    }
}

/// Returns an error if `len` bytes of device memory do not fit in the proxy's staging buffer.
fn check_staging(len: usize) -> Result<(), ExecutionError> {
    if len > STAGING_BYTES {
        return Err(ExecutionError::Invalid(format!(
            "the gin proxy stages at most {STAGING_BYTES} bytes of device memory, not {len}"
        )));
    }
    Ok(())
}

/// Reads `len` bytes at `host`, in words where the address and length allow, since kernels write the memory concurrently.
///
/// # Safety
///
/// `host` must be the exposed address of `len` bytes in a live allocation.
unsafe fn read_volatile(host: usize, len: usize) -> Vec<u8> {
    if host.is_multiple_of(8) && len.is_multiple_of(8) {
        let words = ptr::with_exposed_provenance::<u64>(host);
        return (0..len / 8)
            .flat_map(|index| {
                // SAFETY: the caller guarantees `len` live bytes at `host`, which is aligned for a `u64`.
                unsafe { words.add(index).read_volatile() }.to_le_bytes()
            })
            .collect();
    }

    let bytes = ptr::with_exposed_provenance::<u8>(host);
    (0..len)
        .map(|index| {
            // SAFETY: the caller guarantees `len` live bytes at `host`.
            unsafe { bytes.add(index).read_volatile() }
        })
        .collect()
}

/// Writes `bytes` at `host` with volatile byte stores, followed by a fence.
///
/// # Safety
///
/// `host` must be the exposed address of `bytes.len()` bytes in a live allocation.
unsafe fn write_volatile(host: usize, bytes: &[u8]) {
    let destination = ptr::with_exposed_provenance_mut::<u8>(host);
    for (index, byte) in bytes.iter().enumerate() {
        // SAFETY: the caller guarantees `bytes.len()` live bytes at `host`.
        unsafe { destination.add(index).write_volatile(*byte) };
    }

    atomic::fence(Ordering::SeqCst);
}

fn failed(call: &'static str) -> impl FnOnce(CUresult) -> ExecutionError {
    move |status| {
        ExecutionError::Invalid(format!("`{call}` failed with {status:?} in the gin proxy"))
    }
}

impl ProxyMemory for Memory {
    fn read(&mut self, address: u64, len: usize) -> Result<Vec<u8>, ExecutionError> {
        if let Some(host) = self.host(address, len) {
            // SAFETY: `host` lies in a GIN block that holds the whole range.
            return Ok(unsafe { read_volatile(host, len) });
        }

        check_staging(len)?;
        self.copy(address, self.channel.device, len)?;
        // SAFETY: the staging buffer holds `STAGING_BYTES` bytes, at least `len`, and stays allocated.
        Ok(unsafe { read_volatile(self.channel.host, len) })
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        if let Some(host) = self.host(address, bytes.len()) {
            // SAFETY: `host` lies in a GIN block that holds the whole range.
            unsafe { write_volatile(host, bytes) };
            return Ok(());
        }

        check_staging(bytes.len())?;
        // SAFETY: the staging buffer holds `STAGING_BYTES` bytes, at least `bytes.len()`, and stays allocated.
        unsafe { write_volatile(self.channel.host, bytes) };
        self.copy(self.channel.device, address, bytes.len())
    }

    /// Copies on the proxy's stream and waits for the copy, so a signal written after it is seen after the data.
    fn copy(&mut self, source: u64, destination: u64, len: usize) -> Result<(), ExecutionError> {
        let stream = handle(self.channel.stream);
        // SAFETY: the proxy resolved both ranges in registered windows or its staging buffer, and waits for the copy below.
        check(unsafe { (self.gpu.driver.copy_async)(destination, source, len as u64, stream) })
            .map_err(failed("cuMemcpyAsync"))?;
        // SAFETY: the stream is the proxy's own.
        check(unsafe { (self.gpu.driver.stream_synchronize)(stream) })
            .map_err(failed("cuStreamSynchronize"))
    }
}
