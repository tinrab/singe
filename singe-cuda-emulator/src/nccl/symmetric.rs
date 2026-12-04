use std::{
    collections::{BTreeMap, HashMap, btree_map::Entry},
    ffi::{c_int, c_void},
    mem::offset_of,
    ptr,
    sync::Arc,
};

use singe_cuda_sys::driver;
use singe_nccl_sys as sys;

use crate::{
    machine::store,
    nccl::{
        Caller, Outcome,
        backend::{Backend, Multicast, backend},
        caller, clique_key,
        collective::Clique,
        gin::{self, Layout, Placement},
        invalid, lock, outcome, with_communicator, with_nccl,
    },
};

/// The distance between LSA ranks' slots in a window's flat range, which NCCL's device code counts in units of 4 GiB.
const STRIDE: u64 = 1 << 32;

/// The size of each node's multicast object; window `n` takes the slot of `STRIDE` bytes at `n * STRIDE`.
const MULTICAST_BYTES: u64 = 1 << 44;

/// Bytes per resource-buffer handle unit in NCCL's device code.
const RESOURCE_UNIT: u64 = 128;

/// Memory from `ncclMemAlloc`: physical memory mapped at the address it is keyed by.
struct Allocation {
    device: usize,
    physical: u64,
    size: u64,
    windows: usize,
}

/// A registered window on one rank.
struct Window {
    device: usize,
    buffer: u64,
    clique: Arc<Clique>,
    sequence: u64,
    node: usize,
    base: u64,
    slot: u64,
    /// Bytes of the whole allocation mapped at `slot`, of which the window is `size` bytes.
    mapped_bytes: u64,
    size: u64,
    lsa_rank: usize,
    lsa_size: usize,
    world_rank: usize,
    multicast: Option<Multicast>,
    allocation: u64,
}

struct Space {
    base: u64,
    size: u64,
    users: usize,
}

/// The flat ranges and multicast objects of a clique's windows.
#[derive(Default)]
pub(crate) struct Spaces {
    windows: HashMap<(u64, usize), Space>,
    /// Each node's multicast object, or `None` on a machine without multicast.
    multicasts: HashMap<usize, Option<Multicast>>,
}

/// Symmetric memory, windows, and device communicators across every communicator.
#[derive(Default)]
pub(crate) struct Symmetric {
    allocations: BTreeMap<u64, Allocation>,
    windows: HashMap<u64, Window>,
    /// The memory behind each device communicator's resource window, by window.
    resources: HashMap<u64, u64>,
}

/// The ranks of a communicator that share a node with one rank.
struct Team {
    node: usize,
    devices: Vec<usize>,
    lsa_rank: usize,
}

fn lsa_team(
    backend: &dyn Backend,
    clique: &Clique,
    rank: usize,
) -> Result<Team, sys::ncclResult_t> {
    let devices = clique.devices()?;
    let topology = backend.topology();
    let node = topology.node_of(devices[rank]);
    let members: Vec<usize> = (0..devices.len())
        .filter(|other| topology.node_of(devices[*other]) == node)
        .collect();
    let lsa_rank = members
        .iter()
        .position(|member| *member == rank)
        .ok_or(sys::ncclResult_t::ncclInternalError)?;
    Ok(Team {
        node,
        devices: members.iter().map(|member| devices[*member]).collect(),
        lsa_rank,
    })
}

fn reciprocal(value: usize) -> u32 {
    let value = u32::try_from(value).unwrap_or(u32::MAX).max(1);
    (u32::MAX / value).wrapping_add(u32::from(value.is_power_of_two()))
}

fn allocate(device: usize, bytes: u64) -> Result<u64, sys::ncclResult_t> {
    let backend = backend()?;
    let granularity = backend.granularity();
    let size = bytes.max(1).div_ceil(granularity) * granularity;
    let topology = backend.topology();
    let peers: Vec<usize> = (0..backend.device_count())
        .filter(|other| *other == device || topology.are_peers(device, *other))
        .collect();
    let physical = backend.allocate_physical(device, size)?;
    let address = backend.reserve(size, granularity)?;
    backend.map(address, size, physical, &peers)?;
    with_nccl(|nccl| {
        nccl.symmetric.allocations.insert(
            address,
            Allocation {
                device,
                physical,
                size,
                windows: 0,
            },
        );
        Ok(())
    })?;
    Ok(address)
}

fn free(address: u64) -> Outcome {
    let backend = backend()?;
    let allocation = with_nccl(|nccl| {
        let Entry::Occupied(entry) = nccl.symmetric.allocations.entry(address) else {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        };
        if entry.get().windows > 0 {
            return Err(sys::ncclResult_t::ncclInvalidUsage);
        }
        Ok(entry.remove())
    })?;
    backend.synchronize(allocation.device)?;
    backend.unmap(address, allocation.size)?;
    backend.free_reservation(address, allocation.size)?;
    backend.release_physical(allocation.physical)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclMemAlloc"))]
pub(crate) unsafe extern "C" fn memory_allocate(
    pointer: *mut *mut c_void,
    bytes: driver::size_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let device = backend()?.current_device()?;
        let address = allocate(device, bytes)?;
        let address = usize::try_from(address).map_err(invalid)?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, ptr::without_provenance_mut(address)) }.map_err(invalid)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclMemFree"))]
pub(crate) unsafe extern "C" fn memory_free(pointer: *mut c_void) -> sys::ncclResult_t {
    outcome(|| free(pointer.addr() as u64))
}

/// Returns the multicast object of `team`'s node, creating it on first use, or `None` on a machine without multicast.
fn node_multicast(
    backend: &dyn Backend,
    spaces: &mut Spaces,
    team: &Team,
) -> Result<Option<Multicast>, sys::ncclResult_t> {
    if let Some(multicast) = spaces.multicasts.get(&team.node) {
        return Ok(*multicast);
    }

    let multicast = backend.multicast(&team.devices, MULTICAST_BYTES)?;
    spaces.multicasts.insert(team.node, multicast);
    Ok(multicast)
}

/// Returns the flat range of window `sequence` on `team`'s node and the node's multicast object, creating either on first use.
fn space(
    backend: &dyn Backend,
    clique: &Clique,
    sequence: u64,
    team: &Team,
) -> Result<(u64, Option<Multicast>), sys::ncclResult_t> {
    let mut spaces = lock(&clique.spaces);
    let multicast = node_multicast(backend, &mut spaces, team)?;
    if let Some(space) = spaces.windows.get_mut(&(sequence, team.node)) {
        space.users += 1;
        return Ok((space.base, multicast));
    }

    let size = team.devices.len() as u64 * STRIDE;
    let base = backend.reserve(size, STRIDE)?;
    spaces.windows.insert(
        (sequence, team.node),
        Space {
            base,
            size,
            users: 1,
        },
    );
    drop(spaces);
    Ok((base, multicast))
}

/// Registers `size` bytes at `buffer`, which must lie in memory from `ncclMemAlloc`, and returns the window.
///
/// Each rank maps its whole allocation into its slot of a flat range shared by its node's ranks, and binds the window into the node's multicast object; no rank waits for the others to register.
/// The flat base points at the window's offset in slot 0, so peers' windows line up when every rank registers at the same offset in its allocation.
fn register(
    comm: sys::ncclComm_t,
    buffer: u64,
    size: u64,
    flags: c_int,
) -> Result<u64, sys::ncclResult_t> {
    let backend = backend()?;
    if size == 0 {
        return Err(sys::ncclResult_t::ncclInvalidArgument);
    }

    let mut held = Held::default();
    register_held(backend, comm, buffer, size, flags, &mut held).inspect_err(|_| {
        // The registration's own error is the one to report; undoing what it held is best effort.
        release(backend, held).ok();
    })
}

fn register_held(
    backend: &dyn Backend,
    comm: sys::ncclComm_t,
    buffer: u64,
    size: u64,
    flags: c_int,
    held: &mut Held,
) -> Result<u64, sys::ncclResult_t> {
    let (clique, rank, device, sequence) = with_communicator(comm, |communicator| {
        communicator.windows += 1;
        Ok((
            Arc::clone(&communicator.clique),
            communicator.rank,
            communicator.device,
            communicator.windows,
        ))
    })?;
    if (sequence + 1) * STRIDE > MULTICAST_BYTES {
        return Err(sys::ncclResult_t::ncclSystemError);
    }

    let (allocation, physical, mapped_bytes, offset) = with_nccl(|nccl| {
        let (&start, allocation) = nccl
            .symmetric
            .allocations
            .range_mut(..=buffer)
            .next_back()
            .filter(|(start, allocation)| buffer + size <= **start + allocation.size)
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        if allocation.device != device || allocation.size > STRIDE {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        allocation.windows += 1;
        Ok((start, allocation.physical, allocation.size, buffer - start))
    })?;
    held.allocation = Some(allocation);

    let team = lsa_team(backend, &clique, rank)?;
    let (space_base, multicast) = space(backend, &clique, sequence, &team)?;
    held.space = Some((Arc::clone(&clique), sequence, team.node));
    let slot = space_base + team.lsa_rank as u64 * STRIDE;
    backend.map(slot, mapped_bytes, physical, &team.devices)?;
    held.mapping = Some((slot, mapped_bytes));
    let base = space_base + offset;
    let multicast_start = sequence * STRIDE;
    if let Some(multicast) = multicast {
        backend.bind_multicast(multicast, multicast_start, device, physical, offset, size)?;
        held.binding = Some((multicast, multicast_start, device));
    }

    let lsa_rank = c_int::try_from(team.lsa_rank).map_err(invalid)?;
    let world_rank = c_int::try_from(rank).map_err(invalid)?;
    let multicast_pages = if multicast.is_some() {
        u32::try_from(multicast_start / 4096).map_err(invalid)?
    } else {
        0
    };
    let mut bytes = vec![0; size_of::<sys::ncclWindow_vidmem>()];
    for (offset, value) in [
        (
            offset_of!(sys::ncclWindow_vidmem, lsaFlatBase),
            base.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, lsaRank),
            lsa_rank.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, worldRank),
            world_rank.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, stride4G),
            1u32.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, mcOffset4K),
            multicast_pages.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, winFlags),
            flags.to_le_bytes().as_slice(),
        ),
        (
            offset_of!(sys::ncclWindow_vidmem, ginWinsDefaultBackend),
            sequence.to_le_bytes().as_slice(),
        ),
    ] {
        gin::write_at(&mut bytes, offset, value);
    }

    let window = backend.allocate(device, bytes.len() as u64)?;
    held.window = Some(window);
    backend.write(device, window, bytes)?;

    gin::add_window(clique_key(&clique), sequence, rank, buffer, size);
    held.gin = Some((clique_key(&clique), sequence, rank));
    with_nccl(|nccl| {
        nccl.symmetric.windows.insert(
            window,
            Window {
                device,
                buffer,
                clique,
                sequence,
                node: team.node,
                base,
                slot,
                mapped_bytes,
                size,
                lsa_rank: team.lsa_rank,
                lsa_size: team.devices.len(),
                world_rank: rank,
                multicast,
                allocation,
            },
        );
        Ok(())
    })?;
    Ok(window)
}

#[derive(Default)]
struct Held {
    allocation: Option<u64>,
    space: Option<(Arc<Clique>, u64, usize)>,
    mapping: Option<(u64, u64)>,
    binding: Option<(Multicast, u64, usize)>,
    window: Option<u64>,
    gin: Option<(usize, u64, usize)>,
}

impl Held {
    fn of(window: u64, record: &Window) -> Self {
        Self {
            allocation: Some(record.allocation),
            space: Some((Arc::clone(&record.clique), record.sequence, record.node)),
            mapping: Some((record.slot, record.mapped_bytes)),
            binding: record
                .multicast
                .map(|multicast| (multicast, record.sequence * STRIDE, record.device)),
            window: Some(window),
            gin: Some((
                clique_key(&record.clique),
                record.sequence,
                record.world_rank,
            )),
        }
    }
}

fn release(backend: &dyn Backend, held: Held) -> Outcome {
    if let Some((clique, sequence, rank)) = held.gin {
        gin::remove_window(clique, sequence, rank);
    }

    if let Some(window) = held.window {
        backend.free(window)?;
    }

    if let Some((multicast, start, device)) = held.binding {
        backend.unbind_multicast(multicast, start, device)?;
    }

    if let Some((slot, bytes)) = held.mapping {
        backend.unmap(slot, bytes)?;
    }

    if let Some((clique, sequence, node)) = held.space {
        let mut spaces = lock(&clique.spaces);
        let key = (sequence, node);
        let unused = spaces.windows.get_mut(&key).is_some_and(|space| {
            space.users -= 1;
            space.users == 0
        });
        let space = unused.then(|| spaces.windows.remove(&key)).flatten();
        drop(spaces);
        if let Some(space) = space {
            backend.free_reservation(space.base, space.size)?;
        }
    }

    if let Some(allocation) = held.allocation {
        with_nccl(|nccl| {
            if let Some(allocation) = nccl.symmetric.allocations.get_mut(&allocation) {
                allocation.windows -= 1;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Runs `body` on the record of a registered window, or fails for an unknown window.
fn with_window<T>(
    window: sys::ncclWindow_t,
    body: impl FnOnce(&Window) -> Result<T, sys::ncclResult_t>,
) -> Result<T, sys::ncclResult_t> {
    with_nccl(|nccl| {
        let record = nccl
            .symmetric
            .windows
            .get(&(window.addr() as u64))
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        body(record)
    })
}

/// Returns a window's clique key, sequence number, and user buffer.
pub(crate) fn window_identity(
    window: sys::ncclWindow_t,
) -> Result<(usize, u64, u64), sys::ncclResult_t> {
    with_window(window, |record| {
        Ok((clique_key(&record.clique), record.sequence, record.buffer))
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclWinGetUserPtr"))]
pub(crate) unsafe extern "C" fn window_user_pointer(
    comm: sys::ncclComm_t,
    window: sys::ncclWindow_t,
    pointer: *mut *mut c_void,
) -> sys::ncclResult_t {
    outcome(|| {
        with_communicator(comm, |_| Ok(()))?;
        let (_, _, buffer) = window_identity(window)?;
        let buffer = usize::try_from(buffer).map_err(invalid)?;
        // SAFETY: `pointer` is the caller's output slot.
        unsafe { store(pointer, ptr::without_provenance_mut(buffer)) }.map_err(invalid)
    })
}

fn deregister(window: u64) -> Outcome {
    let backend = backend()?;
    let record = with_nccl(|nccl| {
        nccl.symmetric
            .windows
            .remove(&window)
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)
    })?;
    backend.synchronize(record.device)?;
    release(backend, Held::of(window, &record))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommWindowRegister"))]
pub(crate) unsafe extern "C" fn window_register(
    comm: sys::ncclComm_t,
    buffer: *mut c_void,
    size: driver::size_t,
    window: *mut sys::ncclWindow_t,
    flags: c_int,
) -> sys::ncclResult_t {
    outcome(|| {
        let handle = register(comm, buffer.addr() as u64, size, flags)?;
        let handle = usize::try_from(handle).map_err(invalid)?;
        // SAFETY: `window` is the caller's output slot.
        unsafe { store(window, ptr::without_provenance_mut(handle)) }.map_err(invalid)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclCommWindowDeregister")
)]
pub(crate) unsafe extern "C" fn window_deregister(
    comm: sys::ncclComm_t,
    window: sys::ncclWindow_t,
) -> sys::ncclResult_t {
    outcome(|| {
        with_communicator(comm, |_| Ok(()))?;
        deregister(window.addr() as u64)
    })
}

/// Returns the bytes of `barriers` LSA barriers on a team of `ranks`: two epochs and a multicast inbox per barrier, then an inbox per barrier and rank.
fn barrier_bytes(barriers: u64, ranks: u64) -> u64 {
    (3 + ranks) * barriers * 4
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclLsaBarrierCreateRequirement")
)]
pub(crate) unsafe extern "C" fn lsa_barrier_requirement(
    team: sys::ncclTeam_t,
    barriers: c_int,
    handle: *mut sys::ncclLsaBarrierHandle,
    requirement: *mut sys::ncclDevResourceRequirements_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let count = u64::try_from(barriers).map_err(invalid)?;
        let ranks = u64::try_from(team.nRanks).map_err(invalid)?;
        // SAFETY: the caller passes writable output structures.
        let (handle, requirement) = unsafe { (handle.as_mut(), requirement.as_mut()) };
        let (Some(handle), Some(requirement)) = (handle, requirement) else {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        };
        handle.nBarriers = barriers;
        *requirement = sys::ncclDevResourceRequirements_t {
            bufferSize: barrier_bytes(count, ranks),
            bufferAlign: RESOURCE_UNIT,
            outBufferHandle: &raw mut handle.bufHandle,
            ..sys::ncclDevResourceRequirements_t::default()
        };
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclLLA2ACalcSlots"))]
pub(crate) unsafe extern "C" fn all_to_all_slots(elements: c_int, element_bytes: c_int) -> c_int {
    // An element takes one 16-byte slot per 8 bytes, and a session strides those slots by the element count.
    let (Ok(elements), Ok(element_bytes)) = (u32::try_from(elements), u32::try_from(element_bytes))
    else {
        return -1;
    };
    elements
        .checked_mul(element_bytes.div_ceil(8))
        .and_then(|slots| c_int::try_from(slots).ok())
        .unwrap_or(-1)
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclLLA2ACreateRequirement")
)]
pub(crate) unsafe extern "C" fn all_to_all_requirement(
    blocks: c_int,
    slots: c_int,
    handle: *mut sys::ncclLLA2AHandle_t,
    requirement: *mut sys::ncclDevResourceRequirements_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let blocks = u64::try_from(blocks).map_err(invalid)?;
        let slots = u32::try_from(slots).map_err(invalid)?;
        // SAFETY: the caller passes writable output structures.
        let (handle, requirement) = unsafe { (handle.as_mut(), requirement.as_mut()) };
        let (Some(handle), Some(requirement)) = (handle, requirement) else {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        };
        handle.nSlots = slots;
        // Each block keeps its epoch in one 16-byte line, then two banks of slots that alternate between epochs.
        *requirement = sys::ncclDevResourceRequirements_t {
            bufferSize: blocks * (1 + 2 * u64::from(slots)) * 16,
            bufferAlign: RESOURCE_UNIT,
            outBufferHandle: &raw mut handle.bufHandle,
            ..sys::ncclDevResourceRequirements_t::default()
        };
        Ok(())
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclGinBarrierCreateRequirement")
)]
pub(crate) unsafe extern "C" fn gin_barrier_requirement(
    comm: sys::ncclComm_t,
    team: sys::ncclTeam_t,
    barriers: c_int,
    handle: *mut sys::ncclGinBarrierHandle,
    requirement: *mut sys::ncclDevResourceRequirements_t,
) -> sys::ncclResult_t {
    outcome(|| {
        with_communicator(comm, |_| Ok(()))?;
        let signals = barriers
            .checked_mul(team.nRanks)
            .filter(|signals| *signals >= 0)
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        // SAFETY: the caller passes writable output structures.
        let (handle, requirement) = unsafe { (handle.as_mut(), requirement.as_mut()) };
        let (Some(handle), Some(requirement)) = (handle, requirement) else {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        };
        *handle = sys::ncclGinBarrierHandle::default();
        *requirement = sys::ncclDevResourceRequirements_t {
            ginSignalCount: signals,
            outGinSignalStart: &raw mut handle.signal0,
            ..sys::ncclDevResourceRequirements_t::default()
        };
        Ok(())
    })
}

/// What a device communicator's requirements ask for on one rank.
struct Resources {
    bytes: u64,
    lsa_barriers: c_int,
    hybrid_lsa_barrier: sys::ncclLsaBarrierHandle,
    stride: usize,
    gin: Option<GinResources>,
}

/// The GIN state and barriers a device communicator's requirements ask for.
struct GinResources {
    layout: Layout,
    world_barrier: sys::ncclGinBarrierHandle,
    rail_barrier: sys::ncclGinBarrierHandle,
    hybrid_rail_barrier: sys::ncclGinBarrierHandle,
    hybrid_dense_barrier: sys::ncclGinBarrierHandle,
}

/// Hands out consecutive indices from a counter.
fn take(cursor: &mut u32, count: c_int) -> Result<u32, sys::ncclResult_t> {
    let start = *cursor;
    *cursor = cursor
        .checked_add(u32::try_from(count).map_err(invalid)?)
        .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
    Ok(start)
}

fn gin_barrier(
    signals: &mut u32,
    count: c_int,
    ranks: usize,
) -> Result<sys::ncclGinBarrierHandle, sys::ncclResult_t> {
    let signal_count = count
        .max(0)
        .checked_mul(c_int::try_from(ranks).map_err(invalid)?)
        .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
    Ok(sys::ncclGinBarrierHandle {
        signal0: take(signals, signal_count)?,
        ..sys::ncclGinBarrierHandle::default()
    })
}

/// Lays out the resource buffers, GIN signals, and GIN counters `requirements` asks for.
///
/// # Safety
///
/// The requirement lists must be valid linked lists whose output pointers are null or writable.
unsafe fn resources(
    requirements: &sys::ncclDevCommRequirements_t,
    ranks: usize,
    lsa_size: usize,
    multicast: Option<&sys::ncclMultimemHandle_t>,
) -> Result<Resources, sys::ncclResult_t> {
    let connection = requirements.ginConnectionType;
    let is_gin = connection != sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_NONE;
    let stride = match connection {
        sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_NONE
        | sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_FULL => 1,
        sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_RAIL => lsa_size,
        sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_CUSTOM_STRIDE => {
            usize::try_from(requirements.ginCustomStride).map_err(invalid)?
        }
        _ => return Err(sys::ncclResult_t::ncclInvalidArgument),
    };
    // Device barriers on the rail team expect every rail peer connected, so a stride must divide the LSA team.
    if stride == 0 || !lsa_size.is_multiple_of(stride) {
        return Err(sys::ncclResult_t::ncclInvalidArgument);
    }

    let is_proxy = requirements.ginType == sys::ncclGinType_t::NCCL_GIN_TYPE_NONE
        || requirements.ginType == sys::ncclGinType_t::NCCL_GIN_TYPE_PROXY;
    // The world team reaches ranks a strided connection leaves out.
    if (is_gin && !is_proxy)
        || (stride > 1 && requirements.worldGinBarrierCount > 0)
        || requirements.cftCaps != 0
    {
        return Err(sys::ncclResult_t::ncclInvalidUsage);
    }

    let mut signals = u32::try_from(requirements.ginSignalCount.max(0)).map_err(invalid)?;
    let mut counters = u32::try_from(requirements.ginCounterCount.max(0)).map_err(invalid)?;
    let barriers = requirements.lsaBarrierCount.max(0);
    let bytes = barrier_bytes(u64::try_from(barriers).map_err(invalid)?, lsa_size as u64);
    let mut cursor = bytes.div_ceil(RESOURCE_UNIT) * RESOURCE_UNIT;
    let hybrid = requirements.barrierCount.max(0);
    let hybrid_lsa_barrier = sys::ncclLsaBarrierHandle {
        bufHandle: u32::try_from(cursor / RESOURCE_UNIT).map_err(invalid)?,
        nBarriers: hybrid,
    };
    let hybrid_bytes = barrier_bytes(u64::try_from(hybrid).map_err(invalid)?, lsa_size as u64);
    cursor += hybrid_bytes.div_ceil(RESOURCE_UNIT) * RESOURCE_UNIT;
    // No field of `ncclDevComm` holds `lsaLLA2ABlockCount` resources, so no kernel can reach them; programs ask for theirs through `ncclLLA2ACreateRequirement`.

    let mut resource = requirements.resourceRequirementsList;
    // SAFETY: the caller guarantees a valid list.
    while let Some(request) = unsafe { resource.as_ref() } {
        if request.ginSignalCount > 0 || request.ginCounterCount > 0 {
            let signal_start = take(&mut signals, request.ginSignalCount.max(0))?;
            let counter_start = take(&mut counters, request.ginCounterCount.max(0))?;
            // SAFETY: the caller guarantees writable output pointers.
            unsafe {
                if !request.outGinSignalStart.is_null() {
                    request.outGinSignalStart.write(signal_start);
                }
                if !request.outGinCounterStart.is_null() {
                    request.outGinCounterStart.write(counter_start);
                }
            }
        }

        if request.bufferSize > 0 {
            let alignment = request.bufferAlign.max(RESOURCE_UNIT);
            cursor = cursor.div_ceil(alignment) * alignment;
            let handle = u32::try_from(cursor / RESOURCE_UNIT).map_err(invalid)?;
            if !request.outBufferHandle.is_null() {
                // SAFETY: the caller guarantees writable output pointers.
                unsafe { request.outBufferHandle.write(handle) };
            }

            cursor += request.bufferSize.div_ceil(RESOURCE_UNIT) * RESOURCE_UNIT;
        }

        resource = request.next;
    }

    let lsa_ranks = c_int::try_from(lsa_size).map_err(invalid)?;
    let mut team = requirements.teamRequirementsList;
    // SAFETY: the caller guarantees a valid list.
    while let Some(request) = unsafe { team.as_ref() } {
        let is_lsa = request.team.nRanks == lsa_ranks && request.team.stride == 1;
        if request.multimem {
            let Some(multicast) = multicast.filter(|_| is_lsa) else {
                return Err(sys::ncclResult_t::ncclInvalidUsage);
            };
            if !request.outMultimemHandle.is_null() {
                // SAFETY: the caller guarantees writable output pointers.
                unsafe { request.outMultimemHandle.write(*multicast) };
            }
        }

        team = request.next;
    }

    let rail_ranks = ranks / lsa_size.max(1);
    let world_barrier = gin_barrier(&mut signals, requirements.worldGinBarrierCount, ranks)?;
    let rail_barrier = gin_barrier(&mut signals, requirements.railGinBarrierCount, rail_ranks)?;
    let hybrid_rail_barrier = gin_barrier(&mut signals, hybrid, rail_ranks)?;
    let hybrid_dense_barrier = gin_barrier(&mut signals, hybrid, ranks / stride)?;
    if !is_gin && (signals > 0 || counters > 0) {
        return Err(sys::ncclResult_t::ncclInvalidUsage);
    }

    let gin = is_gin.then(|| GinResources {
        layout: Layout {
            contexts: usize::try_from(requirements.ginContextCount)
                .unwrap_or(0)
                .max(1),
            ranks: ranks / stride,
            stride,
            queue_size: gin::queue_size(requirements.ginQueueDepth),
            signals,
            counters,
        },
        world_barrier,
        rail_barrier,
        hybrid_rail_barrier,
        hybrid_dense_barrier,
    });
    Ok(Resources {
        bytes: cursor.max(RESOURCE_UNIT),
        lsa_barriers: barriers,
        hybrid_lsa_barrier,
        stride,
        gin,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclDevCommCreate"))]
pub(crate) unsafe extern "C" fn device_communicator_create(
    comm: sys::ncclComm_t,
    requirements: *const sys::ncclDevCommRequirements_t,
    device_communicator: *mut sys::ncclDevComm_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let backend = backend()?;
        // SAFETY: the caller passes valid requirements.
        let requirements =
            unsafe { requirements.as_ref() }.ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        if device_communicator.is_null() {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let Caller {
            clique,
            rank,
            device,
        } = caller(comm)?;
        let ranks = clique.size;
        let team = lsa_team(backend, &clique, rank)?;
        let lsa_size = team.devices.len();
        let multicast = node_multicast(backend, &mut lock(&clique.spaces), &team)?;
        let multimem = multicast
            .map(|multicast| {
                Ok(sys::ncclMultimemHandle {
                    mcBasePtr: ptr::without_provenance_mut(
                        usize::try_from(multicast.base).map_err(invalid)?,
                    ),
                })
            })
            .transpose()?;
        if requirements.lsaMultimem && multimem.is_none() {
            return Err(sys::ncclResult_t::ncclInvalidUsage);
        }

        // SAFETY: the caller passes valid requirement lists.
        let resources = unsafe { resources(requirements, ranks, lsa_size, multimem.as_ref()) }?;
        let len = usize::try_from(resources.bytes).map_err(invalid)?;
        let flags = c_int::try_from(sys::NCCL_WIN_COLL_SYMMETRIC).map_err(invalid)?;
        let memory = allocate(device, resources.bytes)?;
        let window = backend
            .write(device, memory, vec![0; len])
            .and_then(|()| register(comm, memory, resources.bytes, flags))
            .inspect_err(|_| {
                free(memory).ok();
            })?;
        with_nccl(|nccl| {
            nccl.symmetric.resources.insert(window, memory);
            Ok(())
        })?;
        let describe = || {
            let (base, sequence, multicast_pages) = with_nccl(|nccl| {
                let record = &nccl.symmetric.windows[&window];
                let multicast_pages = if record.multicast.is_some() {
                    u32::try_from(record.sequence * STRIDE / 4096).map_err(invalid)?
                } else {
                    0
                };
                Ok((record.base, record.sequence, multicast_pages))
            })?;

            let placement = match &resources.gin {
                Some(gin) => backend.install_gin(
                    &gin.layout,
                    device,
                    gin::Owner {
                        clique: clique_key(&clique),
                        rank,
                        window,
                        sequence,
                    },
                )?,
                None => Placement {
                    handle: 0,
                    shadows: 0,
                },
            };
            let gin = resources.gin.as_ref();
            let value = sys::ncclDevComm_t {
                magic: sys::NCCL_API_MAGIC,
                version: sys::NCCL_VERSION_CODE,
                rank: c_int::try_from(rank).map_err(invalid)?,
                nRanks: c_int::try_from(ranks).map_err(invalid)?,
                nRanks_rcp32: reciprocal(ranks),
                lsaRank: c_int::try_from(team.lsa_rank).map_err(invalid)?,
                lsaSize: c_int::try_from(lsa_size).map_err(invalid)?,
                lsaSize_rcp32: reciprocal(lsa_size),
                resourceWindow: ptr::without_provenance_mut(
                    usize::try_from(window).map_err(invalid)?,
                ),
                resourceWindow_inlined: sys::ncclResourceWindow_vidmem {
                    lsaFlatBase: ptr::without_provenance_mut(
                        usize::try_from(base).map_err(invalid)?,
                    ),
                    stride4G: 1,
                    mcOffset4K: multicast_pages,
                },
                lsaMultimem: multimem
                    .filter(|_| requirements.lsaMultimem)
                    .unwrap_or_default(),
                lsaBarrier: sys::ncclLsaBarrierHandle {
                    bufHandle: 0,
                    nBarriers: resources.lsa_barriers,
                },
                ginConnectionCount: u8::from(gin.is_some()),
                ginNetDeviceTypes: [
                    u8::try_from(sys::ncclNetDeviceType::NCCL_NET_DEVICE_GIN_PROXY.0)
                        .map_err(invalid)?,
                    0,
                    0,
                    0,
                ],
                ginHandles: [
                    ptr::without_provenance_mut(
                        usize::try_from(placement.handle).map_err(invalid)?,
                    ),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ],
                ginSignalCount: c_int::try_from(gin.map_or(0, |gin| gin.layout.signals))
                    .map_err(invalid)?,
                ginCounterCount: c_int::try_from(gin.map_or(0, |gin| gin.layout.counters))
                    .map_err(invalid)?,
                ginSignalShadows: ptr::without_provenance_mut(
                    usize::try_from(placement.shadows).map_err(invalid)?,
                ),
                ginContextCount: u32::try_from(gin.map_or(0, |gin| gin.layout.contexts))
                    .map_err(invalid)?,
                ginConnectionStride: c_int::try_from(resources.stride).map_err(invalid)?,
                ginContextStride: c_int::try_from(resources.stride).map_err(invalid)?,
                ginConnectionStride_rcp32: reciprocal(resources.stride),
                hybridLsaBarrier: resources.hybrid_lsa_barrier,
                hybridRailGinBarrier: gin.map_or_else(sys::ncclGinBarrierHandle::default, |gin| {
                    gin.hybrid_rail_barrier
                }),
                hybridDenseGinBarrier: gin.map_or_else(sys::ncclGinBarrierHandle::default, |gin| {
                    gin.hybrid_dense_barrier
                }),
                worldGinBarrier: gin
                    .map_or_else(sys::ncclGinBarrierHandle::default, |gin| gin.world_barrier),
                railGinBarrier: gin
                    .map_or_else(sys::ncclGinBarrierHandle::default, |gin| gin.rail_barrier),
                ..sys::ncclDevComm_t::default()
            };
            Ok(value)
        };
        // The device communicator's own error is the one to report; releasing what it holds is best effort.
        let value = describe().inspect_err(|_| {
            release_resources(backend, window).ok();
        })?;
        // SAFETY: `device_communicator` is the caller's output slot, checked above.
        unsafe { store(device_communicator, value) }.map_err(invalid)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclDevCommDestroy"))]
pub(crate) unsafe extern "C" fn device_communicator_destroy(
    comm: sys::ncclComm_t,
    device_communicator: *const sys::ncclDevComm_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let device = caller(comm)?.device;
        // SAFETY: the caller passes the device communicator `ncclDevCommCreate` filled.
        let value = unsafe { device_communicator.as_ref() }
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        let window = value.resourceWindow.addr() as u64;
        // Kernels still using the device communicator need the GIN proxy until they finish.
        let backend = backend()?;
        backend.synchronize(device)?;
        release_resources(backend, window)
    })
}

fn release_resources(backend: &dyn Backend, window: u64) -> Outcome {
    let memory = with_nccl(|nccl| {
        nccl.symmetric
            .resources
            .remove(&window)
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)
    })?;
    backend.uninstall_gin(window)?;
    deregister(window)?;
    free(memory)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommQueryProperties"))]
pub(crate) unsafe extern "C" fn query_properties(
    comm: sys::ncclComm_t,
    properties: *mut sys::ncclCommProperties_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let backend = backend()?;
        // SAFETY: the caller passes a writable properties structure.
        let properties =
            unsafe { properties.as_mut() }.ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        let Caller {
            clique,
            rank,
            device,
        } = caller(comm)?;
        let devices = clique.devices()?;
        let mut nodes: Vec<usize> = devices
            .iter()
            .map(|device| backend.topology().node_of(*device))
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        properties.rank = c_int::try_from(rank).map_err(invalid)?;
        properties.nRanks = c_int::try_from(clique.size).map_err(invalid)?;
        properties.cudaDev = c_int::try_from(device).map_err(invalid)?;
        properties.nvmlDev = properties.cudaDev;
        properties.deviceApiSupport = true;
        properties.multimemSupport = backend.has_multicast();
        properties.nLsaTeams = c_int::try_from(nodes.len()).map_err(invalid)?;
        properties.hostRmaSupport = true;
        properties.commHash = clique_key(&clique) as u64;
        properties.ginConnectionType = sys::ncclGinConnectionType_t::NCCL_GIN_CONNECTION_FULL;
        properties.ginSupport
            [usize::try_from(sys::ncclGinType_t::NCCL_GIN_TYPE_PROXY.0).map_err(invalid)?] = true;
        properties.ginMinStride = 1;
        properties.devCommRuntimeVersionSize = size_of::<sys::ncclDevComm_t>() as driver::size_t;
        properties.cftSupport = false;
        Ok(())
    })
}

struct Position {
    rank: c_int,
    ranks: c_int,
    lsa_rank: c_int,
    lsa_size: c_int,
}

/// Returns a communicator's rank and rank count, and its rank and size in its LSA team, or `None` for an unknown communicator.
fn position(comm: sys::ncclComm_t) -> Option<Position> {
    let backend = backend().ok()?;
    let Caller { clique, rank, .. } = caller(comm).ok()?;
    let team = lsa_team(backend, &clique, rank).ok()?;
    Some(Position {
        rank: c_int::try_from(rank).ok()?,
        ranks: c_int::try_from(clique.size).ok()?,
        lsa_rank: c_int::try_from(team.lsa_rank).ok()?,
        lsa_size: c_int::try_from(team.devices.len()).ok()?,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamWorld"))]
pub(crate) unsafe extern "C" fn team_world(comm: sys::ncclComm_t) -> sys::ncclTeam_t {
    position(comm).map_or_else(sys::ncclTeam_t::default, |position| sys::ncclTeam_t {
        nRanks: position.ranks,
        rank: position.rank,
        stride: 1,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamLsa"))]
pub(crate) unsafe extern "C" fn team_lsa(comm: sys::ncclComm_t) -> sys::ncclTeam_t {
    position(comm).map_or_else(sys::ncclTeam_t::default, |position| sys::ncclTeam_t {
        nRanks: position.lsa_size,
        rank: position.lsa_rank,
        stride: 1,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamRail"))]
pub(crate) unsafe extern "C" fn team_rail(comm: sys::ncclComm_t) -> sys::ncclTeam_t {
    position(comm).map_or_else(sys::ncclTeam_t::default, |position| sys::ncclTeam_t {
        nRanks: position.ranks / position.lsa_size,
        rank: position.rank / position.lsa_size,
        stride: position.lsa_size,
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamCft"))]
pub(crate) unsafe extern "C" fn team_cft(
    _comm: sys::ncclComm_t,
    _mode: sys::ncclCftTeamMode_t,
) -> sys::ncclTeam_t {
    // The emulator reports no CFT support in `ncclCommQueryProperties`, so every CFT team is empty and every CFT query fails.
    sys::ncclTeam_t::default()
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamCftMultimem"))]
pub(crate) unsafe extern "C" fn team_cft_multimem(_comm: sys::ncclComm_t) -> sys::ncclTeam_t {
    sys::ncclTeam_t::default()
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclCftBarrierCreateRequirement")
)]
pub(crate) unsafe extern "C" fn cft_barrier_requirement(
    _team: sys::ncclTeam_t,
    _barriers: c_int,
    _handle: *mut sys::ncclCftBarrierHandle_t,
    _requirement: *mut sys::ncclDevResourceRequirements_t,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidUsage
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclGetMultimemDeviceLeInfo")
)]
pub(crate) unsafe extern "C" fn multimem_endpoint(
    _window: sys::ncclWindow_t,
    _offset: driver::size_t,
    _endpoint: *mut sys::ncclCftLeId,
    _endpoint_offset: *mut driver::size_t,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidUsage
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclGetCftDeviceLeInfo"))]
pub(crate) unsafe extern "C" fn cft_endpoint(
    _window: sys::ncclWindow_t,
    _offset: driver::size_t,
    _peer: c_int,
    _team: sys::ncclTeam_t,
    _endpoint: *mut sys::ncclCftLeId,
    _endpoint_offset: *mut driver::size_t,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidUsage
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclGetPeerDeviceLeInfo"))]
pub(crate) unsafe extern "C" fn peer_endpoint(
    _window: sys::ncclWindow_t,
    _offset: driver::size_t,
    _peer: c_int,
    _endpoint: *mut sys::ncclCftLeId,
    _endpoint_offset: *mut driver::size_t,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidUsage
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamRankToWorld"))]
pub(crate) unsafe extern "C" fn team_rank_to_world(
    comm: sys::ncclComm_t,
    team: sys::ncclTeam_t,
    rank: c_int,
) -> c_int {
    position(comm).map_or(-1, |position| {
        position.rank + (rank - team.rank) * team.stride
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclTeamRankToLsa"))]
pub(crate) unsafe extern "C" fn team_rank_to_lsa(
    comm: sys::ncclComm_t,
    team: sys::ncclTeam_t,
    rank: c_int,
) -> c_int {
    position(comm).map_or(-1, |position| {
        position.lsa_rank + (rank - team.rank) * team.stride
    })
}

/// Writes the address `locate` computes from a window's record, or fails for an unknown window.
fn window_pointer(
    window: sys::ncclWindow_t,
    pointer: *mut *mut c_void,
    locate: impl FnOnce(&Window) -> Result<u64, sys::ncclResult_t>,
) -> Outcome {
    let address = with_window(window, locate)?;
    let address = usize::try_from(address).map_err(invalid)?;
    // SAFETY: `pointer` is the caller's output slot.
    unsafe { store(pointer, ptr::without_provenance_mut(address)) }.map_err(invalid)
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclGetLsaDevicePointer"))]
pub(crate) unsafe extern "C" fn lsa_pointer(
    window: sys::ncclWindow_t,
    offset: driver::size_t,
    lsa_rank: c_int,
    pointer: *mut *mut c_void,
) -> sys::ncclResult_t {
    outcome(|| {
        window_pointer(window, pointer, |record| {
            let lsa_rank = usize::try_from(lsa_rank).map_err(invalid)?;
            if lsa_rank >= record.lsa_size || offset >= record.size {
                return Err(sys::ncclResult_t::ncclInvalidArgument);
            }
            Ok(record.base + lsa_rank as u64 * STRIDE + offset)
        })
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclGetPeerDevicePointer")
)]
pub(crate) unsafe extern "C" fn peer_pointer(
    window: sys::ncclWindow_t,
    offset: driver::size_t,
    peer: c_int,
    pointer: *mut *mut c_void,
) -> sys::ncclResult_t {
    outcome(|| {
        window_pointer(window, pointer, |record| {
            let index = i64::try_from(record.lsa_rank).map_err(invalid)? + i64::from(peer)
                - i64::try_from(record.world_rank).map_err(invalid)?;
            Ok(match usize::try_from(index) {
                Ok(index) if index < record.lsa_size => {
                    record.base + index as u64 * STRIDE + offset
                }
                _ => 0,
            })
        })
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclGetLsaMultimemDevicePointer")
)]
pub(crate) unsafe extern "C" fn lsa_multimem_pointer(
    window: sys::ncclWindow_t,
    offset: driver::size_t,
    pointer: *mut *mut c_void,
) -> sys::ncclResult_t {
    outcome(|| {
        window_pointer(window, pointer, |record| {
            let multicast = record
                .multicast
                .ok_or(sys::ncclResult_t::ncclInvalidUsage)?;
            Ok(multicast.base + record.sequence * STRIDE + offset)
        })
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclGetMultimemDevicePointer")
)]
pub(crate) unsafe extern "C" fn multimem_pointer(
    window: sys::ncclWindow_t,
    offset: driver::size_t,
    multimem: sys::ncclMultimemHandle_t,
    pointer: *mut *mut c_void,
) -> sys::ncclResult_t {
    outcome(|| {
        window_pointer(window, pointer, |record| {
            Ok(multimem.mcBasePtr.addr() as u64 + record.sequence * STRIDE + offset)
        })
    })
}
