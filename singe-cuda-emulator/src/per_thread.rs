use std::{
    ffi::{c_int, c_uint, c_ulonglong, c_void},
    ptr,
};

use singe_cuda_sys::{
    driver::{CUresult, CUstreamCaptureStatus, size_t},
    runtime::{
        cudaError_t, cudaEvent_t, cudaExtent, cudaGraph_t, cudaGraphExec_t, cudaHostFn_t,
        cudaKernel_t, cudaLaunchAttributeID, cudaLaunchAttributeValue, cudaLaunchConfig_t,
        cudaMemcpy3DParms, cudaMemcpy3DPeerParms, cudaMemcpyKind, cudaPitchedPtr, cudaStream_t,
        cudaStreamCaptureMode, dim3,
    },
};

use crate::{
    graph,
    machine::per_thread,
    pitched, registration,
    runtime::{self, status},
};

macro_rules! per_thread_stream {
    (@argument stream $value:ident) => {
        per_thread($value)
    };
    (@argument $other:ident $value:ident) => {
        $value
    };
    ($($wrapper:ident = $name:literal => $module:ident::$base:ident($($argument:ident: $ty:ty),* $(,)?);)*) => {$(
        #[unsafe(export_name = $name)]
        unsafe extern "C" fn $wrapper($($argument: $ty),*) -> cudaError_t {
            // SAFETY: the caller passes what the function without the suffix takes.
            unsafe { $module::$base($(per_thread_stream!(@argument $argument $argument)),*) }
        }
    )*};
}

per_thread_stream! {
    event_record = "cudaEventRecord_ptsz" => runtime::event_record(event: cudaEvent_t, stream: cudaStream_t);
    event_record_with_flags = "cudaEventRecordWithFlags_ptsz" => runtime::event_record_with_flags(
        event: cudaEvent_t,
        stream: cudaStream_t,
        flags: c_uint,
    );
    free_async = "cudaFreeAsync_ptsz" => runtime::free_async(address: *mut c_void, stream: cudaStream_t);
    launch_host_function = "cudaLaunchHostFunc_ptsz" => runtime::launch_host_function(
        stream: cudaStream_t,
        function: cudaHostFn_t,
        data: *mut c_void,
    );
    malloc_async = "cudaMallocAsync_ptsz" => runtime::malloc_async(
        address: *mut *mut c_void,
        bytes: size_t,
        stream: cudaStream_t,
    );
    memcpy_async = "cudaMemcpyAsync_ptsz" => runtime::memcpy_async(
        destination: *mut c_void,
        source: *const c_void,
        count: size_t,
        kind: cudaMemcpyKind,
        stream: cudaStream_t,
    );
    memset_async = "cudaMemsetAsync_ptsz" => runtime::memset_async(
        address: *mut c_void,
        value: c_int,
        count: size_t,
        stream: cudaStream_t,
    );
    stream_is_capturing = "cudaStreamIsCapturing_ptsz" => runtime::stream_is_capturing(
        stream: cudaStream_t,
        capture: *mut CUstreamCaptureStatus,
    );
    stream_query = "cudaStreamQuery_ptsz" => runtime::stream_query(stream: cudaStream_t);
    stream_synchronize = "cudaStreamSynchronize_ptsz" => runtime::stream_synchronize(stream: cudaStream_t);
    stream_wait_event = "cudaStreamWaitEvent_ptsz" => runtime::stream_wait_event(
        stream: cudaStream_t,
        event: cudaEvent_t,
        flags: c_uint,
    );
    stream_get_flags = "cudaStreamGetFlags_ptsz" => runtime::stream_get_flags(stream: cudaStream_t, flags: *mut c_uint);
    stream_get_priority = "cudaStreamGetPriority_ptsz" => runtime::stream_get_priority(
        stream: cudaStream_t,
        priority: *mut c_int,
    );
    stream_get_device = "cudaStreamGetDevice_ptsz" => runtime::stream_get_device(stream: cudaStream_t, device: *mut c_int);
    stream_get_id = "cudaStreamGetId_ptsz" => runtime::stream_get_id(stream: cudaStream_t, id: *mut c_ulonglong);
    stream_set_attribute = "cudaStreamSetAttribute_ptsz" => runtime::stream_set_attribute(
        stream: cudaStream_t,
        attribute: cudaLaunchAttributeID,
        value: *const cudaLaunchAttributeValue,
    );
    stream_get_attribute = "cudaStreamGetAttribute_ptsz" => runtime::stream_get_attribute(
        stream: cudaStream_t,
        attribute: cudaLaunchAttributeID,
        value: *mut cudaLaunchAttributeValue,
    );
    begin_capture = "cudaStreamBeginCapture_ptsz" => graph::begin_capture(stream: cudaStream_t, mode: cudaStreamCaptureMode);
    end_capture = "cudaStreamEndCapture_ptsz" => graph::end_capture(stream: cudaStream_t, graph: *mut cudaGraph_t);
    graph_launch = "cudaGraphLaunch_ptsz" => graph::graph_launch(executable: cudaGraphExec_t, stream: cudaStream_t);
    graph_upload = "cudaGraphUpload_ptsz" => graph::graph_upload(executable: cudaGraphExec_t, stream: cudaStream_t);
    memcpy_2d_async = "cudaMemcpy2DAsync_ptsz" => pitched::memcpy_2d_async(
        destination: *mut c_void,
        destination_pitch: size_t,
        source: *const c_void,
        source_pitch: size_t,
        width: size_t,
        height: size_t,
        kind: cudaMemcpyKind,
        stream: cudaStream_t,
    );
    memcpy_3d_async = "cudaMemcpy3DAsync_ptsz" => pitched::memcpy_3d_async(
        parameters: *const cudaMemcpy3DParms,
        stream: cudaStream_t,
    );
    memcpy_3d_peer_async = "cudaMemcpy3DPeerAsync_ptsz" => pitched::memcpy_3d_peer_async(
        parameters: *const cudaMemcpy3DPeerParms,
        stream: cudaStream_t,
    );
    memset_2d_async = "cudaMemset2DAsync_ptsz" => pitched::memset_2d_async(
        address: *mut c_void,
        pitch: size_t,
        value: c_int,
        width: size_t,
        height: size_t,
        stream: cudaStream_t,
    );
    memset_3d_async = "cudaMemset3DAsync_ptsz" => pitched::memset_3d_async(
        pointer: cudaPitchedPtr,
        value: c_int,
        extent: cudaExtent,
        stream: cudaStream_t,
    );
    launch_kernel = "cudaLaunchKernel_ptsz" => registration::launch_kernel(
        host_function: *const c_void,
        grid: dim3,
        block: dim3,
        arguments: *mut *mut c_void,
        shared_bytes: size_t,
        stream: cudaStream_t,
    );
    launch_kernel_handle = "__cudaLaunchKernel_ptsz" => registration::launch_kernel_handle(
        handle: cudaKernel_t,
        grid: dim3,
        block: dim3,
        arguments: *mut *mut c_void,
        shared_bytes: size_t,
        stream: cudaStream_t,
    );
    launch_cooperative_kernel = "cudaLaunchCooperativeKernel_ptsz" => registration::launch_cooperative_kernel(
        host_function: *const c_void,
        grid: dim3,
        block: dim3,
        arguments: *mut *mut c_void,
        shared_bytes: size_t,
        stream: cudaStream_t,
    );
    memcpy_to_symbol_async = "cudaMemcpyToSymbolAsync_ptsz" => registration::memcpy_to_symbol_async(
        host_variable: *const c_void,
        source: *const c_void,
        count: size_t,
        offset: size_t,
        kind: cudaMemcpyKind,
        stream: cudaStream_t,
    );
    memcpy_from_symbol_async = "cudaMemcpyFromSymbolAsync_ptsz" => registration::memcpy_from_symbol_async(
        destination: *mut c_void,
        host_variable: *const c_void,
        count: size_t,
        offset: size_t,
        kind: cudaMemcpyKind,
        stream: cudaStream_t,
    );
}

#[unsafe(export_name = "cudaLaunchKernelExC_ptsz")]
unsafe extern "C" fn launch_kernel_ex(
    config: *const cudaLaunchConfig_t,
    host_function: *const c_void,
    arguments: *mut *mut c_void,
) -> cudaError_t {
    // SAFETY: the caller passes null or a valid launch configuration.
    let Some(config) = (unsafe { config.as_ref() }) else {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    };
    let config = cudaLaunchConfig_t {
        stream: per_thread(config.stream),
        ..*config
    };
    // SAFETY: the caller passes one argument pointer per kernel parameter.
    unsafe { registration::launch_kernel_ex(&raw const config, host_function, arguments) }
}

fn per_thread_default() -> cudaStream_t {
    per_thread(ptr::null_mut())
}

#[unsafe(export_name = "cudaMemcpy_ptds")]
unsafe extern "C" fn memcpy(
    destination: *mut c_void,
    source: *const c_void,
    count: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes ranges valid for `count` bytes.
    status(|| unsafe {
        runtime::copy_and_wait(destination, source, count, kind, per_thread_default())
    })
}

#[unsafe(export_name = "cudaMemset_ptds")]
unsafe extern "C" fn memset(address: *mut c_void, value: c_int, count: size_t) -> cudaError_t {
    status(|| runtime::fill(address, value, count, per_thread_default()))
}

#[unsafe(export_name = "cudaMemcpyToSymbol_ptds")]
unsafe extern "C" fn memcpy_to_symbol(
    host_variable: *const c_void,
    source: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes a source valid for `count` bytes.
    status(|| unsafe {
        registration::copy_to_symbol_and_wait(
            host_variable,
            source,
            count,
            offset,
            kind,
            per_thread_default(),
        )
    })
}

#[unsafe(export_name = "cudaMemcpyFromSymbol_ptds")]
unsafe extern "C" fn memcpy_from_symbol(
    destination: *mut c_void,
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes a destination valid for `count` bytes.
    status(|| unsafe {
        registration::copy_from_symbol_and_wait(
            destination,
            host_variable,
            count,
            offset,
            kind,
            per_thread_default(),
        )
    })
}

#[unsafe(export_name = "cudaMemcpy2D_ptds")]
unsafe extern "C" fn memcpy_2d(
    destination: *mut c_void,
    destination_pitch: size_t,
    source: *const c_void,
    source_pitch: size_t,
    width: size_t,
    height: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes rows valid for `width` bytes.
    status(|| unsafe {
        pitched::copy_2d_and_wait(
            destination,
            destination_pitch,
            source,
            source_pitch,
            width,
            height,
            kind,
            per_thread_default(),
        )
    })
}

#[unsafe(export_name = "cudaMemcpy3D_ptds")]
unsafe extern "C" fn memcpy_3d(parameters: *const cudaMemcpy3DParms) -> cudaError_t {
    // SAFETY: the caller passes valid parameters.
    status(|| unsafe { pitched::copy_3d_and_wait(parameters, per_thread_default()) })
}

#[unsafe(export_name = "cudaMemcpy3DPeer_ptds")]
unsafe extern "C" fn memcpy_3d_peer(parameters: *const cudaMemcpy3DPeerParms) -> cudaError_t {
    // SAFETY: the caller passes valid parameters.
    status(|| unsafe { pitched::copy_3d_peer_and_wait(parameters, per_thread_default()) })
}

#[unsafe(export_name = "cudaMemset2D_ptds")]
unsafe extern "C" fn memset_2d(
    address: *mut c_void,
    pitch: size_t,
    value: c_int,
    width: size_t,
    height: size_t,
) -> cudaError_t {
    status(|| pitched::fill_2d(address, pitch, value, width, height, per_thread_default()))
}

#[unsafe(export_name = "cudaMemset3D_ptds")]
unsafe extern "C" fn memset_3d(
    pointer: cudaPitchedPtr,
    value: c_int,
    extent: cudaExtent,
) -> cudaError_t {
    status(|| pitched::fill_3d(&pointer, value, &extent, per_thread_default()))
}
