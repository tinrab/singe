use std::{ffi::c_ulonglong, ptr, sync::Arc};

use singe_cuda_sys::{driver, runtime};

use crate::{
    machine::{Node, is_default_stream, machine, store},
    runtime_api::status,
};

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamBeginCapture"))]
pub(crate) unsafe extern "C" fn begin_capture(
    handle: runtime::cudaStream_t,
    _mode: runtime::cudaStreamCaptureMode,
) -> runtime::cudaError_t {
    status(|| {
        if is_default_stream(handle) {
            return Err(driver::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
        }

        let machine = machine()?;
        let id = machine
            .named_stream(handle, machine.runtime_device()?)?
            .id();
        let mut state = machine.state();
        if state.captures.contains_key(&id) {
            return Err(driver::CUresult::CUDA_ERROR_ILLEGAL_STATE);
        }

        state.captures.insert(id, Vec::new());
        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaStreamEndCapture"))]
pub(crate) unsafe extern "C" fn end_capture(
    handle: runtime::cudaStream_t,
    graph: *mut runtime::cudaGraph_t,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let id = machine
            .named_stream(handle, machine.runtime_device()?)?
            .id();
        let key = {
            let mut state = machine.state();
            let nodes = state
                .captures
                .remove(&id)
                .ok_or(driver::CUresult::CUDA_ERROR_ILLEGAL_STATE)?;
            let key = state.handle();
            state.graphs.insert(key, nodes.into());
            key
        };
        // SAFETY: `graph` is the caller's output slot.
        unsafe { store(graph, ptr::without_provenance_mut(key)) }
    })
}

fn instantiate(
    executable: *mut runtime::cudaGraphExec_t,
    graph: runtime::cudaGraph_t,
) -> Result<(), driver::CUresult> {
    let machine = machine()?;
    let key = {
        let mut state = machine.state();
        let nodes = state
            .graphs
            .get(&graph.addr())
            .cloned()
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let key = state.handle();
        state.executables.insert(key, nodes);
        key
    };
    // SAFETY: `executable` is the caller's output slot.
    unsafe { store(executable, ptr::without_provenance_mut(key)) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphInstantiate"))]
pub(crate) unsafe extern "C" fn graph_instantiate(
    executable: *mut runtime::cudaGraphExec_t,
    graph: runtime::cudaGraph_t,
    _flags: c_ulonglong,
) -> runtime::cudaError_t {
    status(|| instantiate(executable, graph))
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaGraphInstantiateWithFlags")
)]
pub(crate) unsafe extern "C" fn graph_instantiate_with_flags(
    executable: *mut runtime::cudaGraphExec_t,
    graph: runtime::cudaGraph_t,
    _flags: c_ulonglong,
) -> runtime::cudaError_t {
    status(|| instantiate(executable, graph))
}

fn nodes(executable: runtime::cudaGraphExec_t) -> Result<Arc<[Node]>, driver::CUresult> {
    machine()?
        .state()
        .executables
        .get(&executable.addr())
        .cloned()
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphLaunch"))]
pub(crate) unsafe extern "C" fn graph_launch(
    executable: runtime::cudaGraphExec_t,
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let nodes = nodes(executable)?;
        let machine = machine()?;
        machine.enqueue(handle, machine.runtime_device()?, move |stream| {
            nodes.iter().try_for_each(|node| node(stream))
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphUpload"))]
pub(crate) unsafe extern "C" fn graph_upload(
    executable: runtime::cudaGraphExec_t,
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        nodes(executable)?;
        let machine = machine()?;
        machine
            .named_stream(handle, machine.runtime_device()?)
            .map(|_| ())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphExecDestroy"))]
pub(crate) unsafe extern "C" fn graph_executable_destroy(
    executable: runtime::cudaGraphExec_t,
) -> runtime::cudaError_t {
    status(|| {
        machine()?
            .state()
            .executables
            .remove(&executable.addr())
            .map(|_| ())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphDestroy"))]
pub(crate) unsafe extern "C" fn graph_destroy(graph: runtime::cudaGraph_t) -> runtime::cudaError_t {
    status(|| {
        machine()?
            .state()
            .graphs
            .remove(&graph.addr())
            .map(|_| ())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)
    })
}
