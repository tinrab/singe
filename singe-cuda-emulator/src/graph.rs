use std::{
    ffi::{c_int, c_uint, c_ulonglong, c_void},
    ptr, slice,
    sync::Arc,
};

use singe_cuda_sys::{driver, runtime};

#[cfg(feature = "c-library")]
use crate::registration;
use crate::{
    driver_api,
    machine::{Machine, Node, State, Status, index, is_default_stream, machine, size, store},
    pitched,
    runtime_api::{self, status},
};

pub(crate) struct Captured {
    pub(crate) work: Node,
    pub(crate) allocation: Option<u64>,
}

#[derive(Default)]
pub(crate) struct Graph {
    nodes: Vec<GraphNode>,
}

struct GraphNode {
    handle: usize,
    work: Vec<Node>,
    dependencies: Vec<usize>,
    allocation: Option<u64>,
}

impl Graph {
    fn contains(&self, node: usize) -> bool {
        self.nodes.iter().any(|existing| existing.handle == node)
    }

    fn add(&mut self, node: GraphNode) -> Status {
        if !node
            .dependencies
            .iter()
            .all(|&dependency| self.contains(dependency))
        {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        self.nodes.push(node);
        Ok(())
    }

    fn node_mut(&mut self, node: usize) -> Option<&mut GraphNode> {
        self.nodes
            .iter_mut()
            .find(|existing| existing.handle == node)
    }

    fn allocations(&self) -> Vec<u64> {
        self.nodes
            .iter()
            .filter_map(|node| node.allocation)
            .collect()
    }

    fn executable(&self) -> Result<Executable, driver::CUresult> {
        // Nodes run one after another on the launch stream, each after the nodes it depends on and otherwise in the order they were added.
        let mut is_placed = vec![false; self.nodes.len()];
        let mut nodes = Vec::new();
        for _ in 0..self.nodes.len() {
            let next = (0..self.nodes.len())
                .find(|&index| {
                    !is_placed[index]
                        && self.nodes[index].dependencies.iter().all(|&dependency| {
                            self.nodes
                                .iter()
                                .zip(&is_placed)
                                .any(|(other, &placed)| other.handle == dependency && placed)
                        })
                })
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
            is_placed[next] = true;
            let node = &self.nodes[next];
            nodes.extend(node.work.iter().map(|work| (node.handle, Arc::clone(work))));
        }
        Ok(Executable {
            nodes: nodes.into(),
            allocations: self.allocations(),
        })
    }
}

pub(crate) struct Executable {
    nodes: Arc<[(usize, Node)]>,
    allocations: Vec<u64>,
}

pub(crate) struct GraphMemory {
    device: usize,
    bytes: u64,
    owners: usize,
    is_live: bool,
}

impl State {
    fn graph_memory_use(&self, device: usize) -> (u64, u64) {
        self.graph_memory
            .values()
            .filter(|memory| memory.device == device)
            .fold((0, 0), |(used, reserved), memory| {
                let live = if memory.is_live { memory.bytes } else { 0 };
                (used + live, reserved + memory.bytes)
            })
    }

    fn note_graph_memory(&mut self, device: usize) {
        let (used, reserved) = self.graph_memory_use(device);
        let (used_high, reserved_high) = self.graph_memory_high.entry(device).or_default();
        *used_high = (*used_high).max(used);
        *reserved_high = (*reserved_high).max(reserved);
    }

    fn set_graph_memory_live(&mut self, address: u64, is_live: bool) -> Status {
        let memory = self
            .graph_memory
            .get_mut(&address)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        memory.is_live = is_live;
        let device = memory.device;
        self.note_graph_memory(device);
        Ok(())
    }

    fn share_graph_memory(&mut self, allocations: &[u64]) {
        for address in allocations {
            if let Some(memory) = self.graph_memory.get_mut(address) {
                memory.owners += 1;
            }
        }
    }

    fn release_graph_memory(&mut self, allocations: &[u64]) -> Vec<u64> {
        let mut released = Vec::new();
        for &address in allocations {
            if let Some(memory) = self.graph_memory.get_mut(&address) {
                memory.owners -= 1;
                if memory.owners == 0 {
                    self.graph_memory.remove(&address);
                    released.push(address);
                }
            }
        }
        released
    }

    fn begin_capture(&mut self, stream: u64) -> Status {
        if self.capture_streams.contains_key(&stream) {
            return Err(driver::CUresult::CUDA_ERROR_ILLEGAL_STATE);
        }

        self.captures.insert(stream, Vec::new());
        self.capture_streams.insert(stream, stream);
        Ok(())
    }

    pub(crate) fn capture(&mut self, origin: u64, captured: Captured) {
        if let Some(work) = self.captures.get_mut(&origin) {
            work.push(captured);
        }
    }

    pub(crate) fn join_capture(&mut self, stream: u64, origin: u64) {
        self.capture_streams.insert(stream, origin);
    }

    fn end_capture(&mut self, origin: u64) -> Vec<Captured> {
        self.capture_streams.retain(|_, joined| *joined != origin);
        self.captured_events.retain(|_, joined| *joined != origin);
        self.captures.remove(&origin).unwrap_or_default()
    }

    pub(crate) fn forget_graph_memory(&mut self, device: usize) {
        self.graph_memory
            .retain(|_, memory| memory.device != device);
        self.graph_memory_high.remove(&device);
    }

    pub(crate) fn leave_capture(&mut self, stream: u64) -> Vec<u64> {
        if self.capture_streams.get(&stream) != Some(&stream) {
            self.capture_streams.remove(&stream);
            return Vec::new();
        }

        let allocations: Vec<u64> = self
            .end_capture(stream)
            .into_iter()
            .filter_map(|captured| captured.allocation)
            .collect();
        self.release_graph_memory(&allocations)
    }
}

impl Machine {
    pub(crate) fn reserve_graph_memory(
        &self,
        device: usize,
        bytes: u64,
    ) -> Result<u64, driver::CUresult> {
        if bytes == 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // The address stays reserved while a graph or an executable holds the allocation; the memory counts as used from the allocation's execution to its free.
        let address = self.allocate(device, bytes)?;
        let mut state = self.state();
        state.graph_memory.insert(
            address,
            GraphMemory {
                device,
                bytes,
                owners: 1,
                is_live: false,
            },
        );
        state.note_graph_memory(device);
        drop(state);
        Ok(address)
    }

    pub(crate) fn is_graph_memory(&self, address: u64) -> bool {
        self.state().graph_memory.contains_key(&address)
    }

    pub(crate) fn free_graph_memory(&self, address: u64) -> Status {
        let device = self
            .state()
            .graph_memory
            .get(&address)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .device;
        self.synchronize_device(device)?;
        self.state().set_graph_memory_live(address, false)
    }

    pub(crate) fn free_released(&self, released: Vec<u64>) -> Status {
        released
            .into_iter()
            .try_for_each(|address| self.free(address))
    }

    pub(crate) fn capture_allocation(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        bytes: u64,
    ) -> Result<Option<u64>, driver::CUresult> {
        let Some(origin) = self.capture_origin(stream, device)? else {
            return Ok(None);
        };

        let address = self.reserve_graph_memory(device, bytes)?;
        self.state().capture(
            origin,
            Captured {
                work: mark_graph_memory(address, true),
                allocation: Some(address),
            },
        );
        Ok(Some(address))
    }

    pub(crate) fn capture_free(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        address: u64,
    ) -> Status {
        if !self.is_graph_memory(address) {
            return Err(driver::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
        }

        self.enqueue(stream, device, move |_| {
            machine()?.state().set_graph_memory_live(address, false)
        })?;
        Ok(())
    }
}

fn mark_graph_memory(address: u64, is_live: bool) -> Node {
    Arc::new(move |_| machine()?.state().set_graph_memory_live(address, is_live))
}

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
        machine.state().begin_capture(id)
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
            if state.capture_streams.get(&id) != Some(&id) {
                return Err(driver::CUresult::CUDA_ERROR_ILLEGAL_STATE);
            }

            let captured = state.end_capture(id);
            // Captured work was submitted in an order that keeps the dependencies of every stream that joined the capture, so each node depends on the one before it.
            let mut chain = Graph::default();
            let mut previous = None;
            for captured in captured {
                let node = state.handle();
                chain.add(GraphNode {
                    handle: node,
                    work: vec![captured.work],
                    dependencies: previous.into_iter().collect(),
                    allocation: captured.allocation,
                })?;
                previous = Some(node);
            }

            let key = state.handle();
            state.graphs.insert(key, chain);
            key
        };
        // SAFETY: `graph` is the caller's output slot.
        unsafe { store(graph, ptr::without_provenance_mut(key)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphCreate"))]
pub(crate) unsafe extern "C" fn graph_create(
    graph: *mut runtime::cudaGraph_t,
    flags: c_uint,
) -> runtime::cudaError_t {
    status(|| {
        if flags != 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let machine = machine()?;
        let key = {
            let mut state = machine.state();
            let key = state.handle();
            state.graphs.insert(key, Graph::default());
            key
        };
        // SAFETY: `graph` is the caller's output slot.
        unsafe { store(graph, ptr::without_provenance_mut(key)) }
    })
}

fn record_work(
    body: impl FnOnce(runtime::cudaStream_t) -> runtime::cudaError_t,
) -> Result<Vec<Node>, driver::CUresult> {
    // A node's work is what its stream call would enqueue, captured on a stream of its own.
    let machine = machine()?;
    let mut handle = ptr::null_mut();
    runtime_api::create_stream(&raw mut handle, 0)?;
    let id = machine
        .named_stream(handle, machine.runtime_device()?)?
        .id();
    machine.state().begin_capture(id)?;
    let recorded = body(handle);
    let captured = {
        let mut state = machine.state();
        state.streams.remove(&handle.addr());
        state.end_capture(id)
    };
    if recorded != driver::CUresult::CUDA_SUCCESS {
        return Err(recorded);
    }

    Ok(captured.into_iter().map(|captured| captured.work).collect())
}

fn handles(
    nodes: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
) -> Result<Vec<usize>, driver::CUresult> {
    if count == 0 {
        return Ok(Vec::new());
    }

    if nodes.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    // SAFETY: the caller passes `count` nodes.
    let nodes = unsafe { slice::from_raw_parts(nodes, size(count)?) };
    Ok(nodes.iter().map(|node| node.addr()).collect())
}

fn add_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    work: Vec<Node>,
    allocation: Option<u64>,
) -> Status {
    if node.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
    }

    let dependencies = handles(dependencies, count)?;
    let machine = machine()?;
    let handle = {
        let mut state = machine.state();
        let handle = state.handle();
        state
            .graphs
            .get_mut(&graph.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .add(GraphNode {
                handle,
                work,
                dependencies,
                allocation,
            })?;
        handle
    };
    // SAFETY: `node` is the caller's output slot.
    unsafe { store(node, ptr::without_provenance_mut(handle)) }
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphAddEmptyNode"))]
pub(crate) unsafe extern "C" fn add_empty_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
) -> runtime::cudaError_t {
    status(|| add_node(node, graph, dependencies, count, Vec::new(), None))
}

#[cfg(feature = "c-library")]
fn record_kernel(
    parameters: *const runtime::cudaKernelNodeParams,
) -> Result<Vec<Node>, driver::CUresult> {
    // SAFETY: the caller passes valid kernel node parameters.
    let parameters =
        unsafe { parameters.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if !parameters.extra.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }

    record_work(|stream| {
        // SAFETY: the caller passes one argument pointer per kernel parameter, and the launch copies the arguments.
        unsafe {
            registration::launch_kernel(
                parameters.func,
                parameters.gridDim,
                parameters.blockDim,
                parameters.kernelParams,
                driver::size_t::from(parameters.sharedMemBytes),
                stream,
            )
        }
    })
}

#[cfg(feature = "c-library")]
#[unsafe(export_name = "cudaGraphAddKernelNode")]
pub(crate) unsafe extern "C" fn add_kernel_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *const runtime::cudaKernelNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        let work = record_kernel(parameters)?;
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg(feature = "c-library")]
#[unsafe(export_name = "cudaGraphKernelNodeSetParams")]
pub(crate) unsafe extern "C" fn kernel_node_set_parameters(
    node: runtime::cudaGraphNode_t,
    parameters: *const runtime::cudaKernelNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        let work = record_kernel(parameters)?;
        let machine = machine()?;
        let mut state = machine.state();
        state
            .graphs
            .values_mut()
            .find_map(|graph| graph.node_mut(node.addr()))
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .work = work;
        drop(state);
        Ok(())
    })
}

#[cfg(feature = "c-library")]
#[unsafe(export_name = "cudaGraphExecKernelNodeSetParams")]
pub(crate) unsafe extern "C" fn graph_executable_kernel_node_set_parameters(
    executable: runtime::cudaGraphExec_t,
    node: runtime::cudaGraphNode_t,
    parameters: *const runtime::cudaKernelNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        let work = record_kernel(parameters)?;
        let machine = machine()?;
        let mut state = machine.state();
        let executable = state
            .executables
            .get_mut(&executable.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let nodes = &executable.nodes;
        let start = nodes
            .iter()
            .position(|(handle, _)| *handle == node.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let end = start
            + nodes[start..]
                .iter()
                .take_while(|(handle, _)| *handle == node.addr())
                .count();
        let mut updated = nodes[..start].to_vec();
        updated.extend(work.into_iter().map(|work| (node.addr(), work)));
        updated.extend_from_slice(&nodes[end..]);
        executable.nodes = updated.into();
        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphAddMemcpyNode"))]
pub(crate) unsafe extern "C" fn add_memcpy_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *const runtime::cudaMemcpy3DParms,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes valid copy parameters, whose host ranges stay valid while the graph may run.
        let work = record_work(|stream| unsafe { pitched::memcpy_3d_async(parameters, stream) })?;
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaGraphAddMemcpyNode1D")
)]
pub(crate) unsafe extern "C" fn add_memcpy_node_1d(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    destination: *mut c_void,
    source: *const c_void,
    bytes: driver::size_t,
    kind: runtime::cudaMemcpyKind,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes ranges of `bytes` bytes that stay valid while the graph may run.
        let work = record_work(|stream| unsafe {
            runtime_api::memcpy_async(destination, source, bytes, kind, stream)
        })?;
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphAddMemsetNode"))]
pub(crate) unsafe extern "C" fn add_memset_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *const runtime::cudaMemsetParams,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes valid memset parameters.
        let parameters =
            unsafe { parameters.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let element = size(u64::from(parameters.elementSize))?;
        if !matches!(element, 1 | 2 | 4)
            || (parameters.height > 1
                && parameters.width * u64::from(parameters.elementSize) > parameters.pitch)
        {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let pattern = &parameters.value.to_le_bytes()[..element];
        let work = record_work(|stream| {
            status(|| {
                let machine = machine()?;
                let device = machine.runtime_device()?;
                (0..parameters.height).try_for_each(|row| {
                    machine.fill_pattern(
                        parameters.dst + row * parameters.pitch,
                        pattern,
                        parameters.width,
                        stream,
                        device,
                    )
                })
            })
        })?;
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphAddHostNode"))]
pub(crate) unsafe extern "C" fn add_host_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *const runtime::cudaHostNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes valid host node parameters.
        let parameters =
            unsafe { parameters.as_ref() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: the caller's function may run with its data whenever the graph runs.
        let work = record_work(|stream| unsafe {
            runtime_api::launch_host_function(stream, parameters.fn_, parameters.userData)
        })?;
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaGraphAddMemAllocNode")
)]
pub(crate) unsafe extern "C" fn add_memory_allocation_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    parameters: *mut runtime::cudaMemAllocNodeParams,
) -> runtime::cudaError_t {
    status(|| {
        // SAFETY: the caller passes valid allocation parameters and reads the address back from them.
        let parameters =
            unsafe { parameters.as_mut() }.ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if parameters.poolProps.allocType
            != driver::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED
        {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let device = driver_api::location_device(parameters.poolProps.location)?;
        let machine = machine()?;
        let address = machine.reserve_graph_memory(device, parameters.bytesize)?;
        let added = add_node(
            node,
            graph,
            dependencies,
            count,
            vec![mark_graph_memory(address, true)],
            Some(address),
        );
        if added.is_err() {
            let released = machine.state().release_graph_memory(&[address]);
            machine.free_released(released)?;
            return added;
        }

        parameters.dptr = address;
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphAddMemFreeNode"))]
pub(crate) unsafe extern "C" fn add_memory_free_node(
    node: *mut runtime::cudaGraphNode_t,
    graph: runtime::cudaGraph_t,
    dependencies: *const runtime::cudaGraphNode_t,
    count: driver::size_t,
    address: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        let address = address.addr() as u64;
        if !machine()?.is_graph_memory(address) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let work = vec![mark_graph_memory(address, false)];
        add_node(node, graph, dependencies, count, work, None)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaGraphAddDependencies")
)]
pub(crate) unsafe extern "C" fn add_dependencies(
    graph: runtime::cudaGraph_t,
    from: *const runtime::cudaGraphNode_t,
    to: *const runtime::cudaGraphNode_t,
    _edges: *const runtime::cudaGraphEdgeData,
    count: driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let (from, to) = (handles(from, count)?, handles(to, count)?);
        let machine = machine()?;
        let mut state = machine.state();
        let graph = state
            .graphs
            .get_mut(&graph.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if !from.iter().chain(&to).all(|&node| graph.contains(node)) {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        for (&from, &to) in from.iter().zip(&to) {
            graph
                .node_mut(to)
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
                .dependencies
                .push(from);
        }

        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphGetNodes"))]
pub(crate) unsafe extern "C" fn get_nodes(
    graph: runtime::cudaGraph_t,
    nodes: *mut runtime::cudaGraphNode_t,
    count: *mut driver::size_t,
) -> runtime::cudaError_t {
    status(|| {
        let handles: Vec<usize> = machine()?
            .state()
            .graphs
            .get(&graph.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .nodes
            .iter()
            .map(|node| node.handle)
            .collect();
        if count.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        if nodes.is_null() {
            // SAFETY: `count` is the caller's output slot.
            return unsafe { store(count, handles.len() as driver::size_t) };
        }

        // SAFETY: `count` holds the capacity of `nodes`.
        let capacity = size(unsafe { count.read() })?;
        // SAFETY: the caller passes `capacity` writable slots in `nodes`.
        let slots = unsafe { slice::from_raw_parts_mut(nodes, capacity) };
        for (index, slot) in slots.iter_mut().enumerate() {
            *slot = handles
                .get(index)
                .map_or_else(ptr::null_mut, |&handle| ptr::without_provenance_mut(handle));
        }
        // SAFETY: `count` is the caller's output slot.
        unsafe { store(count, capacity.min(handles.len()) as driver::size_t) }
    })
}

fn instantiate(
    executable: *mut runtime::cudaGraphExec_t,
    graph: runtime::cudaGraph_t,
) -> Result<(), driver::CUresult> {
    let machine = machine()?;
    let key = {
        let mut state = machine.state();
        let instantiated = state
            .graphs
            .get(&graph.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .executable()?;
        state.share_graph_memory(&instantiated.allocations);
        let key = state.handle();
        state.executables.insert(key, instantiated);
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

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphExecUpdate"))]
pub(crate) unsafe extern "C" fn graph_executable_update(
    executable: runtime::cudaGraphExec_t,
    graph: runtime::cudaGraph_t,
    result: *mut runtime::cudaGraphExecUpdateResultInfo,
) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let mut state = machine.state();
        let updated = state
            .graphs
            .get(&graph.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?
            .executable()?;
        let current = state
            .executables
            .get_mut(&executable.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // An executable keeps no node types or edges, so the same amount of work in dependency order, with the same allocations, stands for the same topology.
        let is_same = updated.nodes.len() == current.nodes.len()
            && updated.allocations == current.allocations;
        if is_same {
            current.nodes = updated.nodes;
        }

        drop(state);
        if !result.is_null() {
            let outcome = if is_same {
                runtime::cudaGraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS
            } else {
                runtime::cudaGraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED
            };
            let info = runtime::cudaGraphExecUpdateResultInfo {
                result: outcome,
                errorNode: ptr::null_mut(),
                errorFromNode: ptr::null_mut(),
            };
            // SAFETY: `result` is the caller's output slot.
            unsafe { store(result, info) }?;
        }

        if !is_same {
            return Err(driver::CUresult::CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE);
        }

        Ok(())
    })
}

fn executable_nodes(
    executable: runtime::cudaGraphExec_t,
) -> Result<Arc<[(usize, Node)]>, driver::CUresult> {
    machine()?
        .state()
        .executables
        .get(&executable.addr())
        .map(|executable| Arc::clone(&executable.nodes))
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphLaunch"))]
pub(crate) unsafe extern "C" fn graph_launch(
    executable: runtime::cudaGraphExec_t,
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        let nodes = executable_nodes(executable)?;
        let machine = machine()?;
        machine.enqueue(handle, machine.runtime_device()?, move |stream| {
            nodes.iter().try_for_each(|(_, node)| node(stream))
        })
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphUpload"))]
pub(crate) unsafe extern "C" fn graph_upload(
    executable: runtime::cudaGraphExec_t,
    handle: runtime::cudaStream_t,
) -> runtime::cudaError_t {
    status(|| {
        executable_nodes(executable)?;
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
        let machine = machine()?;
        let released = {
            let mut state = machine.state();
            let executable = state
                .executables
                .remove(&executable.addr())
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
            state.release_graph_memory(&executable.allocations)
        };
        machine.free_released(released)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaGraphDestroy"))]
pub(crate) unsafe extern "C" fn graph_destroy(graph: runtime::cudaGraph_t) -> runtime::cudaError_t {
    status(|| {
        let machine = machine()?;
        let released = {
            let mut state = machine.state();
            let graph = state
                .graphs
                .remove(&graph.addr())
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
            state.release_graph_memory(&graph.allocations())
        };
        machine.free_released(released)
    })
}

fn graph_memory_device(device: c_int) -> Result<usize, driver::CUresult> {
    let device = index(device)?;
    machine()?.device(device)?;
    Ok(device)
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceGetGraphMemAttribute")
)]
pub(crate) unsafe extern "C" fn get_graph_memory_attribute(
    device: c_int,
    attribute: runtime::cudaGraphMemAttributeType,
    value: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        let device = graph_memory_device(device)?;
        let machine = machine()?;
        let state = machine.state();
        let (used, reserved) = state.graph_memory_use(device);
        let (used_high, reserved_high) = state
            .graph_memory_high
            .get(&device)
            .copied()
            .unwrap_or_default();
        drop(state);
        let bytes = match attribute {
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT => used,
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH => used_high,
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT => reserved,
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH => {
                reserved_high
            }
            _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        // SAFETY: graph memory attributes take a `cuuint64_t` slot.
        unsafe { store(value.cast::<u64>(), bytes) }
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "cudaDeviceSetGraphMemAttribute")
)]
pub(crate) unsafe extern "C" fn set_graph_memory_attribute(
    device: c_int,
    attribute: runtime::cudaGraphMemAttributeType,
    value: *mut c_void,
) -> runtime::cudaError_t {
    status(|| {
        let device = graph_memory_device(device)?;
        if value.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        // Only zero, which resets a high-water mark to the current amount, can be set.
        // SAFETY: graph memory attributes take a `cuuint64_t`.
        if unsafe { value.cast::<u64>().read() } != 0 {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let machine = machine()?;
        let mut state = machine.state();
        let (used, reserved) = state.graph_memory_use(device);
        let (used_high, reserved_high) = state.graph_memory_high.entry(device).or_default();
        match attribute {
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH => {
                *used_high = used;
            }
            runtime::cudaGraphMemAttributeType::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH => {
                *reserved_high = reserved;
            }
            _ => return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE),
        }

        drop(state);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cudaDeviceGraphMemTrim"))]
pub(crate) unsafe extern "C" fn trim_graph_memory(device: c_int) -> runtime::cudaError_t {
    // Graph memory stays reserved while a graph holds its allocation, and the emulator caches nothing else.
    status(|| graph_memory_device(device).map(|_| ()))
}
