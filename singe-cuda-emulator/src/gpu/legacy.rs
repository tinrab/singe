use std::{
    collections::HashMap,
    ffi::{CStr, c_int, c_uchar, c_uint, c_ushort, c_void},
    ptr,
};

use singe_cuda_sys::{driver, runtime};

use crate::{
    InstallError,
    gpu::{
        Gpu, check, gpu, handle,
        real::{DRIVER, RUNTIME},
    },
    machine::{Status, provide_symbols, status, store},
};

pub(crate) fn driver(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cuStreamCreate => stream_create,
        cuStreamCreateWithPriority => stream_create_with_priority,
        cuStreamDestroy_v2 => stream_destroy,
        cuMemcpy => copy,
        cuMemcpyAsync => copy_async,
        cuMemcpyHtoD_v2 => copy_to_device,
        cuMemcpyDtoH_v2 => copy_to_host,
        cuMemcpyDtoD_v2 => copy_on_device,
        cuMemcpyHtoDAsync_v2 => copy_to_device_async,
        cuMemcpyDtoHAsync_v2 => copy_to_host_async,
        cuMemcpyDtoDAsync_v2 => copy_on_device_async,
        cuMemcpy3DAsync_v2 => copy_3d_async,
        cuMemsetD8_v2 => set_8,
        cuMemsetD16_v2 => set_16,
        cuMemsetD32_v2 => set_32,
        cuMemsetD8Async => set_8_async,
        cuMemsetD16Async => set_16_async,
        cuMemsetD32Async => set_32_async,
        cuLaunchKernel => launch,
        cuLaunchKernelEx => launch_ex,
        cuLaunchHostFunc => launch_host,
        cuEventRecord => event_record,
        cuEventRecordWithFlags => event_record_with_flags,
        cuStreamWaitEvent => stream_wait_event,
        cuStreamSynchronize => stream_synchronize,
        cuGraphLaunch => graph_launch,
    )
}

pub(crate) fn runtime(name: &CStr) -> Option<*const ()> {
    provide_symbols!(
        name,
        cudaStreamCreate => runtime_stream_create,
        cudaStreamCreateWithFlags => runtime_stream_create_with_flags,
        cudaStreamCreateWithPriority => runtime_stream_create_with_priority,
        cudaStreamDestroy => runtime_stream_destroy,
        cudaMemcpy => runtime_memcpy,
        cudaMemcpyAsync => runtime_memcpy_async,
        cudaMemcpy2D => runtime_memcpy_2d,
        cudaMemcpy2DAsync => runtime_memcpy_2d_async,
        cudaMemset => runtime_memset,
        cudaMemsetAsync => runtime_memset_async,
        cudaLaunchKernel => runtime_launch,
        cudaLaunchKernelExC => runtime_launch_ex,
        cudaLaunchHostFunc => runtime_launch_host,
        cudaEventRecord => runtime_event_record,
        cudaEventRecordWithFlags => runtime_event_record_with_flags,
        cudaStreamWaitEvent => runtime_stream_wait_event,
        cudaStreamSynchronize => runtime_stream_synchronize,
        cudaGraphLaunch => runtime_graph_launch,
    )
}

/// A stream created without `CU_STREAM_NON_BLOCKING`, which work on its context's legacy default stream waits for and blocks.
struct Blocking {
    context: usize,
    event: usize,
}

/// The blocking streams of every context and an event for each context's legacy default stream.
#[derive(Default)]
pub(crate) struct Streams {
    /// Blocking streams, by handle.
    blocking: HashMap<usize, Blocking>,
    /// The event each context's legacy default stream records, by context.
    legacy: HashMap<usize, usize>,
}

/// Returns whether `stream` names the current context's legacy default stream: the NULL stream or `CU_STREAM_LEGACY`.
fn is_legacy(stream: driver::CUstream) -> bool {
    stream.addr() <= 1
}

impl Gpu {
    /// Records a stream the program created, so legacy default stream work orders with it if it blocks.
    fn add_stream(&self, stream: driver::CUstream, flags: c_uint) -> Status {
        if flags & driver::CUstream_flags::CU_STREAM_NON_BLOCKING.0 != 0 {
            return Ok(());
        }

        let mut context = ptr::null_mut();
        let mut event: driver::CUevent = ptr::null_mut();
        // SAFETY: both calls write local output slots; the stream was just created.
        unsafe {
            check((self.driver.stream_context)(stream, &raw mut context))?;
            check((self.driver.event_create)(
                &raw mut event,
                driver::CUevent_flags::CU_EVENT_DISABLE_TIMING.0,
            ))?;
        }

        self.state().streams.blocking.insert(
            stream.addr(),
            Blocking {
                context: context.addr(),
                event: event.addr(),
            },
        );
        Ok(())
    }

    fn remove_stream(&self, stream: driver::CUstream) {
        let removed = self.state().streams.blocking.remove(&stream.addr());
        if let Some(blocking) = removed {
            // SAFETY: the event was created for the stream, and nothing records it after the stream is gone.
            unsafe { (self.driver.event_destroy)(handle(blocking.event)) };
        }
    }

    /// Runs `call`, which queues work on `stream`, in the order a real context's legacy default stream keeps.
    ///
    /// A green context's default stream does not synchronize with its blocking streams, so for work on the legacy default stream the providers order it themselves: the work waits for what each blocking stream of the context has queued, and each blocking stream's later work waits for it.
    pub(crate) fn ordered<T>(
        &self,
        stream: driver::CUstream,
        call: impl FnOnce() -> Result<T, driver::CUresult>,
    ) -> Result<T, driver::CUresult> {
        if !is_legacy(stream) {
            return call();
        }

        let context = self.current_context()?;
        let mut state = self.state();
        let blocking: Vec<(usize, usize)> = state
            .streams
            .blocking
            .iter()
            .filter(|(_, blocking)| blocking.context == context)
            .map(|(stream, blocking)| (*stream, blocking.event))
            .collect();
        if blocking.is_empty() {
            drop(state);
            return call();
        }

        let legacy = if let Some(event) = state.streams.legacy.get(&context) {
            *event
        } else {
            let mut event: driver::CUevent = ptr::null_mut();
            // SAFETY: `event` is a local output slot, created in the current context.
            check(unsafe {
                (self.driver.event_create)(
                    &raw mut event,
                    driver::CUevent_flags::CU_EVENT_DISABLE_TIMING.0,
                )
            })?;
            state.streams.legacy.insert(context, event.addr());
            event.addr()
        };
        drop(state);

        for (other, event) in &blocking {
            // SAFETY: the event and stream belong to the current context, and the wait reads the record made just before.
            unsafe {
                check((self.driver.event_record)(handle(*event), handle(*other)))?;
                check((self.driver.stream_wait_event)(stream, handle(*event), 0))?;
            }
        }

        let result = call()?;
        // SAFETY: the event belongs to the current context, and each wait reads the record made just before.
        unsafe {
            check((self.driver.event_record)(handle(legacy), stream))?;
            for (other, _) in &blocking {
                check((self.driver.stream_wait_event)(
                    handle(*other),
                    handle(legacy),
                    0,
                ))?;
            }
        }
        Ok(result)
    }

    /// Runs a real driver call that queues work on `stream`, in legacy default stream order.
    fn driver_ordered(
        &self,
        stream: driver::CUstream,
        call: impl FnOnce() -> driver::CUresult,
    ) -> Status {
        self.ordered(stream, || check(call()))
    }

    /// Runs a real runtime call that queues work on `stream`, in legacy default stream order.
    fn runtime_ordered(
        &self,
        stream: driver::CUstream,
        call: impl FnOnce() -> driver::CUresult,
    ) -> Status {
        self.ordered(stream, || self.runtime_call(call))
    }
}

/// Declares the real functions that take a stream, each looked up once at install.
macro_rules! ordered_functions {
    ($table:ident from $library:path { $($field:ident = $symbol:ident: fn($($argument:ty),* $(,)?) -> $result:ty;)* }) => {
        pub(crate) struct $table {
            $(pub(crate) $field: unsafe extern "C" fn($($argument),*) -> $result,)*
        }

        impl $table {
            pub(crate) fn load() -> Result<Self, InstallError> {
                Ok(Self {
                    $($field: {
                        type Function = unsafe extern "C" fn($($argument),*) -> $result;
                        // SAFETY: `Function` is the signature the bindings declare for the symbol.
                        unsafe { $library.symbol::<Function>(singe_loader::symbol_name!($symbol)) }
                            .ok_or(InstallError::Missing(stringify!($symbol)))?
                    },)*
                })
            }
        }
    };
}

ordered_functions!(DriverStreams from DRIVER {
    stream_create = cuStreamCreate: fn(*mut driver::CUstream, c_uint) -> driver::CUresult;
    stream_create_with_priority = cuStreamCreateWithPriority: fn(*mut driver::CUstream, c_uint, c_int) -> driver::CUresult;
    stream_destroy = cuStreamDestroy_v2: fn(driver::CUstream) -> driver::CUresult;
    copy = cuMemcpy: fn(driver::CUdeviceptr, driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    copy_async = cuMemcpyAsync: fn(driver::CUdeviceptr, driver::CUdeviceptr, driver::size_t, driver::CUstream) -> driver::CUresult;
    copy_to_device = cuMemcpyHtoD_v2: fn(driver::CUdeviceptr, *const c_void, driver::size_t) -> driver::CUresult;
    copy_to_host = cuMemcpyDtoH_v2: fn(*mut c_void, driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    copy_on_device = cuMemcpyDtoD_v2: fn(driver::CUdeviceptr, driver::CUdeviceptr, driver::size_t) -> driver::CUresult;
    copy_to_device_async = cuMemcpyHtoDAsync_v2: fn(driver::CUdeviceptr, *const c_void, driver::size_t, driver::CUstream) -> driver::CUresult;
    copy_to_host_async = cuMemcpyDtoHAsync_v2: fn(*mut c_void, driver::CUdeviceptr, driver::size_t, driver::CUstream) -> driver::CUresult;
    copy_on_device_async = cuMemcpyDtoDAsync_v2: fn(driver::CUdeviceptr, driver::CUdeviceptr, driver::size_t, driver::CUstream) -> driver::CUresult;
    copy_3d_async = cuMemcpy3DAsync_v2: fn(*const driver::CUDA_MEMCPY3D, driver::CUstream) -> driver::CUresult;
    set_8 = cuMemsetD8_v2: fn(driver::CUdeviceptr, c_uchar, driver::size_t) -> driver::CUresult;
    set_16 = cuMemsetD16_v2: fn(driver::CUdeviceptr, c_ushort, driver::size_t) -> driver::CUresult;
    set_32 = cuMemsetD32_v2: fn(driver::CUdeviceptr, c_uint, driver::size_t) -> driver::CUresult;
    set_8_async = cuMemsetD8Async: fn(driver::CUdeviceptr, c_uchar, driver::size_t, driver::CUstream) -> driver::CUresult;
    set_16_async = cuMemsetD16Async: fn(driver::CUdeviceptr, c_ushort, driver::size_t, driver::CUstream) -> driver::CUresult;
    set_32_async = cuMemsetD32Async: fn(driver::CUdeviceptr, c_uint, driver::size_t, driver::CUstream) -> driver::CUresult;
    launch = cuLaunchKernel: fn(driver::CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, driver::CUstream, *mut *mut c_void, *mut *mut c_void) -> driver::CUresult;
    launch_ex = cuLaunchKernelEx: fn(*const driver::CUlaunchConfig, driver::CUfunction, *mut *mut c_void, *mut *mut c_void) -> driver::CUresult;
    launch_host = cuLaunchHostFunc: fn(driver::CUstream, driver::CUhostFn, *mut c_void) -> driver::CUresult;
    event_record = cuEventRecord: fn(driver::CUevent, driver::CUstream) -> driver::CUresult;
    event_record_with_flags = cuEventRecordWithFlags: fn(driver::CUevent, driver::CUstream, c_uint) -> driver::CUresult;
    stream_wait_event = cuStreamWaitEvent: fn(driver::CUstream, driver::CUevent, c_uint) -> driver::CUresult;
    stream_synchronize = cuStreamSynchronize: fn(driver::CUstream) -> driver::CUresult;
    graph_launch = cuGraphLaunch: fn(driver::CUgraphExec, driver::CUstream) -> driver::CUresult;
});

ordered_functions!(RuntimeStreams from RUNTIME {
    stream_create = cudaStreamCreate: fn(*mut driver::CUstream) -> runtime::cudaError_t;
    stream_create_with_flags = cudaStreamCreateWithFlags: fn(*mut driver::CUstream, c_uint) -> runtime::cudaError_t;
    stream_create_with_priority = cudaStreamCreateWithPriority: fn(*mut driver::CUstream, c_uint, c_int) -> runtime::cudaError_t;
    stream_destroy = cudaStreamDestroy: fn(driver::CUstream) -> runtime::cudaError_t;
    memcpy = cudaMemcpy: fn(*mut c_void, *const c_void, driver::size_t, runtime::cudaMemcpyKind) -> runtime::cudaError_t;
    memcpy_async = cudaMemcpyAsync: fn(*mut c_void, *const c_void, driver::size_t, runtime::cudaMemcpyKind, driver::CUstream) -> runtime::cudaError_t;
    memcpy_2d = cudaMemcpy2D: fn(*mut c_void, driver::size_t, *const c_void, driver::size_t, driver::size_t, driver::size_t, runtime::cudaMemcpyKind) -> runtime::cudaError_t;
    memcpy_2d_async = cudaMemcpy2DAsync: fn(*mut c_void, driver::size_t, *const c_void, driver::size_t, driver::size_t, driver::size_t, runtime::cudaMemcpyKind, driver::CUstream) -> runtime::cudaError_t;
    memset = cudaMemset: fn(*mut c_void, c_int, driver::size_t) -> runtime::cudaError_t;
    memset_async = cudaMemsetAsync: fn(*mut c_void, c_int, driver::size_t, driver::CUstream) -> runtime::cudaError_t;
    launch = cudaLaunchKernel: fn(*const c_void, runtime::dim3, runtime::dim3, *mut *mut c_void, driver::size_t, driver::CUstream) -> runtime::cudaError_t;
    launch_ex = cudaLaunchKernelExC: fn(*const runtime::cudaLaunchConfig_t, *const c_void, *mut *mut c_void) -> runtime::cudaError_t;
    launch_host = cudaLaunchHostFunc: fn(driver::CUstream, driver::CUhostFn, *mut c_void) -> runtime::cudaError_t;
    event_record = cudaEventRecord: fn(driver::CUevent, driver::CUstream) -> runtime::cudaError_t;
    event_record_with_flags = cudaEventRecordWithFlags: fn(driver::CUevent, driver::CUstream, c_uint) -> runtime::cudaError_t;
    stream_wait_event = cudaStreamWaitEvent: fn(driver::CUstream, driver::CUevent, c_uint) -> runtime::cudaError_t;
    stream_synchronize = cudaStreamSynchronize: fn(driver::CUstream) -> runtime::cudaError_t;
    graph_launch = cudaGraphLaunch: fn(driver::CUgraphExec, driver::CUstream) -> runtime::cudaError_t;
});

/// Defines providers that run a real function in legacy default stream order for the stream `$stream` names.
macro_rules! ordered_providers {
    ($table:ident, $order:ident, { $($wrapper:ident = $field:ident($($argument:ident: $type:ty),* $(,)?), stream = $stream:expr;)* }) => {
        $(
            unsafe extern "C" fn $wrapper($($argument: $type),*) -> driver::CUresult {
                status(|| {
                    let gpu = gpu()?;
                    let stream: driver::CUstream = $stream;
                    // SAFETY: the caller's arguments go to the real function unchanged.
                    gpu.$order(stream, || unsafe { (gpu.$table.$field)($($argument),*) })
                })
            }
        )*
    };
}

/// Returns the stream a driver launch configuration names, or the NULL stream for a null configuration, which the real function rejects.
///
/// # Safety
///
/// `config` must be null or point to a valid configuration.
unsafe fn launch_stream(config: *const driver::CUlaunchConfig) -> driver::CUstream {
    // SAFETY: the caller guarantees a valid configuration or null.
    unsafe { config.as_ref() }.map_or(ptr::null_mut(), |config| config.hStream)
}

/// Returns the stream a runtime launch configuration names, or the NULL stream for a null configuration, which the real function rejects.
///
/// # Safety
///
/// `config` must be null or point to a valid configuration.
unsafe fn runtime_launch_stream(config: *const runtime::cudaLaunchConfig_t) -> driver::CUstream {
    // SAFETY: the caller guarantees a valid configuration or null.
    unsafe { config.as_ref() }.map_or(ptr::null_mut(), |config| config.stream)
}

ordered_providers!(driver_streams, driver_ordered, {
    copy = copy(destination: driver::CUdeviceptr, source: driver::CUdeviceptr, bytes: driver::size_t), stream = ptr::null_mut();
    copy_async = copy_async(destination: driver::CUdeviceptr, source: driver::CUdeviceptr, bytes: driver::size_t, stream: driver::CUstream), stream = stream;
    copy_to_device = copy_to_device(destination: driver::CUdeviceptr, source: *const c_void, bytes: driver::size_t), stream = ptr::null_mut();
    copy_to_host = copy_to_host(destination: *mut c_void, source: driver::CUdeviceptr, bytes: driver::size_t), stream = ptr::null_mut();
    copy_on_device = copy_on_device(destination: driver::CUdeviceptr, source: driver::CUdeviceptr, bytes: driver::size_t), stream = ptr::null_mut();
    copy_to_device_async = copy_to_device_async(destination: driver::CUdeviceptr, source: *const c_void, bytes: driver::size_t, stream: driver::CUstream), stream = stream;
    copy_to_host_async = copy_to_host_async(destination: *mut c_void, source: driver::CUdeviceptr, bytes: driver::size_t, stream: driver::CUstream), stream = stream;
    copy_on_device_async = copy_on_device_async(destination: driver::CUdeviceptr, source: driver::CUdeviceptr, bytes: driver::size_t, stream: driver::CUstream), stream = stream;
    copy_3d_async = copy_3d_async(copy: *const driver::CUDA_MEMCPY3D, stream: driver::CUstream), stream = stream;
    set_8 = set_8(destination: driver::CUdeviceptr, value: c_uchar, count: driver::size_t), stream = ptr::null_mut();
    set_16 = set_16(destination: driver::CUdeviceptr, value: c_ushort, count: driver::size_t), stream = ptr::null_mut();
    set_32 = set_32(destination: driver::CUdeviceptr, value: c_uint, count: driver::size_t), stream = ptr::null_mut();
    set_8_async = set_8_async(destination: driver::CUdeviceptr, value: c_uchar, count: driver::size_t, stream: driver::CUstream), stream = stream;
    set_16_async = set_16_async(destination: driver::CUdeviceptr, value: c_ushort, count: driver::size_t, stream: driver::CUstream), stream = stream;
    set_32_async = set_32_async(destination: driver::CUdeviceptr, value: c_uint, count: driver::size_t, stream: driver::CUstream), stream = stream;
    launch = launch(
        function: driver::CUfunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared: c_uint,
        stream: driver::CUstream,
        parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ), stream = stream;
    // SAFETY: the caller passes a valid configuration or null.
    launch_ex = launch_ex(config: *const driver::CUlaunchConfig, function: driver::CUfunction, parameters: *mut *mut c_void, extra: *mut *mut c_void), stream = unsafe { launch_stream(config) };
    launch_host = launch_host(stream: driver::CUstream, function: driver::CUhostFn, data: *mut c_void), stream = stream;
    event_record = event_record(event: driver::CUevent, stream: driver::CUstream), stream = stream;
    event_record_with_flags = event_record_with_flags(event: driver::CUevent, stream: driver::CUstream, flags: c_uint), stream = stream;
    stream_wait_event = stream_wait_event(stream: driver::CUstream, event: driver::CUevent, flags: c_uint), stream = stream;
    stream_synchronize = stream_synchronize(stream: driver::CUstream), stream = stream;
    graph_launch = graph_launch(graph: driver::CUgraphExec, stream: driver::CUstream), stream = stream;
});

ordered_providers!(runtime_streams, runtime_ordered, {
    runtime_memcpy = memcpy(destination: *mut c_void, source: *const c_void, bytes: driver::size_t, kind: runtime::cudaMemcpyKind), stream = ptr::null_mut();
    runtime_memcpy_async = memcpy_async(destination: *mut c_void, source: *const c_void, bytes: driver::size_t, kind: runtime::cudaMemcpyKind, stream: driver::CUstream), stream = stream;
    runtime_memcpy_2d = memcpy_2d(destination: *mut c_void, destination_pitch: driver::size_t, source: *const c_void, source_pitch: driver::size_t, width: driver::size_t, height: driver::size_t, kind: runtime::cudaMemcpyKind), stream = ptr::null_mut();
    runtime_memcpy_2d_async = memcpy_2d_async(destination: *mut c_void, destination_pitch: driver::size_t, source: *const c_void, source_pitch: driver::size_t, width: driver::size_t, height: driver::size_t, kind: runtime::cudaMemcpyKind, stream: driver::CUstream), stream = stream;
    runtime_memset = memset(destination: *mut c_void, value: c_int, bytes: driver::size_t), stream = ptr::null_mut();
    runtime_memset_async = memset_async(destination: *mut c_void, value: c_int, bytes: driver::size_t, stream: driver::CUstream), stream = stream;
    runtime_launch = launch(function: *const c_void, grid: runtime::dim3, block: runtime::dim3, arguments: *mut *mut c_void, shared: driver::size_t, stream: driver::CUstream), stream = stream;
    // SAFETY: the caller passes a valid configuration or null.
    runtime_launch_ex = launch_ex(config: *const runtime::cudaLaunchConfig_t, function: *const c_void, arguments: *mut *mut c_void), stream = unsafe { runtime_launch_stream(config) };
    runtime_launch_host = launch_host(stream: driver::CUstream, function: driver::CUhostFn, data: *mut c_void), stream = stream;
    runtime_event_record = event_record(event: driver::CUevent, stream: driver::CUstream), stream = stream;
    runtime_event_record_with_flags = event_record_with_flags(event: driver::CUevent, stream: driver::CUstream, flags: c_uint), stream = stream;
    runtime_stream_wait_event = stream_wait_event(stream: driver::CUstream, event: driver::CUevent, flags: c_uint), stream = stream;
    runtime_stream_synchronize = stream_synchronize(stream: driver::CUstream), stream = stream;
    runtime_graph_launch = graph_launch(graph: driver::CUgraphExec, stream: driver::CUstream), stream = stream;
});

/// Creates a stream with the real function `create`, records it if it blocks, and writes it to `stream`.
fn create_stream(
    stream: *mut driver::CUstream,
    flags: c_uint,
    create: impl FnOnce(*mut driver::CUstream) -> driver::CUresult,
) -> Status {
    let gpu = gpu()?;
    let mut created: driver::CUstream = ptr::null_mut();
    check(create(&raw mut created))?;
    // Puts device 0's context back if the real runtime made the real primary context current.
    gpu.current_context()?;
    gpu.add_stream(created, flags)?;
    // SAFETY: `stream` is the caller's output slot.
    unsafe { store(stream, created) }
}

unsafe extern "C" fn stream_create(
    stream: *mut driver::CUstream,
    flags: c_uint,
) -> driver::CUresult {
    status(|| {
        let real = gpu()?.driver_streams.stream_create;
        // SAFETY: the real function writes the local slot `create_stream` passes.
        create_stream(stream, flags, |slot| unsafe { real(slot, flags) })
    })
}

unsafe extern "C" fn stream_create_with_priority(
    stream: *mut driver::CUstream,
    flags: c_uint,
    priority: c_int,
) -> driver::CUresult {
    status(|| {
        let real = gpu()?.driver_streams.stream_create_with_priority;
        // SAFETY: the real function writes the local slot `create_stream` passes.
        create_stream(stream, flags, |slot| unsafe { real(slot, flags, priority) })
    })
}

unsafe extern "C" fn stream_destroy(stream: driver::CUstream) -> driver::CUresult {
    status(|| {
        let gpu = gpu()?;
        gpu.remove_stream(stream);
        // SAFETY: the real driver validates the stream.
        check(unsafe { (gpu.driver_streams.stream_destroy)(stream) })
    })
}

unsafe extern "C" fn runtime_stream_create(stream: *mut driver::CUstream) -> runtime::cudaError_t {
    status(|| {
        let real = gpu()?.runtime_streams.stream_create;
        // SAFETY: the real function writes the local slot `create_stream` passes.
        create_stream(stream, 0, |slot| unsafe { real(slot) })
    })
}

unsafe extern "C" fn runtime_stream_create_with_flags(
    stream: *mut driver::CUstream,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        let real = gpu()?.runtime_streams.stream_create_with_flags;
        // SAFETY: the real function writes the local slot `create_stream` passes.
        create_stream(stream, flags, |slot| unsafe { real(slot, flags) })
    })
}

unsafe extern "C" fn runtime_stream_create_with_priority(
    stream: *mut driver::CUstream,
    flags: c_uint,
    priority: c_int,
) -> runtime::cudaError_t {
    status(|| {
        let real = gpu()?.runtime_streams.stream_create_with_priority;
        // SAFETY: the real function writes the local slot `create_stream` passes.
        create_stream(stream, flags, |slot| unsafe { real(slot, flags, priority) })
    })
}

unsafe extern "C" fn runtime_stream_destroy(stream: driver::CUstream) -> runtime::cudaError_t {
    status(|| {
        let gpu = gpu()?;
        gpu.remove_stream(stream);
        // SAFETY: the real runtime validates the stream.
        gpu.runtime_call(|| unsafe { (gpu.runtime_streams.stream_destroy)(stream) })
    })
}
