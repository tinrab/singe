use std::{ffi::c_int, ptr, slice, sync::Arc};

use singe_nccl_sys as sys;

use crate::{
    machine::store,
    nccl::{
        Caller, State, add_communicator, caller, collective::Clique, create, init, invalid,
        next_split, outcome, unique_id, with_communicator,
    },
};

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommShrink"))]
pub(crate) unsafe extern "C" fn shrink(
    comm: sys::ncclComm_t,
    excluded: *mut c_int,
    excluded_count: c_int,
    child: *mut sys::ncclComm_t,
    _config: *mut sys::ncclConfig_t,
    flags: c_int,
) -> sys::ncclResult_t {
    outcome(|| {
        if !matches!(
            u32::try_from(flags),
            Ok(sys::NCCL_SHRINK_DEFAULT | sys::NCCL_SHRINK_ABORT)
        ) {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let excluded_count = usize::try_from(excluded_count).map_err(invalid)?;
        let excluded: Vec<usize> = if excluded_count == 0 {
            Vec::new()
        } else if excluded.is_null() {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        } else {
            // SAFETY: the caller passes `excluded_count` ranks.
            unsafe { slice::from_raw_parts(excluded, excluded_count) }
                .iter()
                .map(|&rank| usize::try_from(rank).map_err(invalid))
                .collect::<Result<_, _>>()?
        };
        let (split, rank, device) = with_communicator(comm, |communicator| {
            let size = communicator.clique.size;
            let mut distinct = excluded.clone();
            distinct.sort_unstable();
            distinct.dedup();
            if distinct.len() != excluded.len()
                || excluded.iter().any(|&excluded| excluded >= size)
                || excluded.contains(&communicator.rank)
            {
                return Err(sys::ncclResult_t::ncclInvalidArgument);
            }

            let split = next_split(communicator, size - excluded.len());
            Ok((split, communicator.rank, communicator.device))
        })?;
        // Excluded ranks never call the shrink, so every remaining rank arrives for them with no color; one color and equal keys keep the remaining ranks in their parent order.
        split.arrive(rank, 0, 0, device, &excluded);
        let handle = add_communicator(Arc::new(Clique::new(1)), 0, device, Some((split, rank)))?;
        // SAFETY: `child` is the caller's output slot.
        unsafe { store(child, ptr::without_provenance_mut(handle)) }.map_err(invalid)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommGetUniqueId"))]
pub(crate) unsafe extern "C" fn grow_unique_id(
    comm: sys::ncclComm_t,
    id: *mut sys::ncclUniqueId,
) -> sys::ncclResult_t {
    outcome(|| {
        let Caller { clique, .. } = caller(comm)?;
        let unique = unique_id();
        clique.set_growth(unique);
        // SAFETY: `id` is the caller's output slot.
        unsafe { store(id, unique) }.map_err(invalid)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommGrow"))]
pub(crate) unsafe extern "C" fn grow(
    comm: sys::ncclComm_t,
    ranks: c_int,
    id: *const sys::ncclUniqueId,
    rank: c_int,
    child: *mut sys::ncclComm_t,
    _config: *mut sys::ncclConfig_t,
) -> sys::ncclResult_t {
    outcome(|| {
        // SAFETY: the caller passes null or the identifier the coordinator made.
        let id = unsafe { id.as_ref() }.copied();
        if comm.is_null() {
            let id = id.ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
            return init(child, ranks, id, rank);
        }

        let Caller {
            clique,
            rank: parent_rank,
            device,
        } = caller(comm)?;
        let ranks = usize::try_from(ranks).map_err(invalid)?;
        if rank != -1 || ranks <= clique.size {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let id = match id {
            Some(id) => id,
            None => clique.growth()?,
        };
        create(child, ranks, id, parent_rank, device)
    })
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclCommInitRankScalable")
)]
pub(crate) unsafe extern "C" fn init_rank_scalable(
    comm: *mut sys::ncclComm_t,
    ranks: c_int,
    rank: c_int,
    id_count: c_int,
    ids: *mut sys::ncclUniqueId,
    _config: *mut sys::ncclConfig_t,
) -> sys::ncclResult_t {
    outcome(|| {
        if id_count < 1 {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        // Every rank passes the same identifiers, so the first one names the clique.
        // SAFETY: the caller passes `id_count` identifiers.
        let id = unsafe { ids.as_ref() }.ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        init(comm, ranks, *id, rank)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommSuspend"))]
pub(crate) unsafe extern "C" fn suspend(comm: sys::ncclComm_t, flags: c_int) -> sys::ncclResult_t {
    outcome(|| {
        if u32::try_from(flags).map_err(invalid)? & !sys::NCCL_SUSPEND_MEM != 0 {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        transition(comm, State::Active, State::Suspended)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommResume"))]
pub(crate) unsafe extern "C" fn resume(comm: sys::ncclComm_t) -> sys::ncclResult_t {
    outcome(|| transition(comm, State::Suspended, State::Active))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommRevoke"))]
pub(crate) unsafe extern "C" fn revoke(comm: sys::ncclComm_t, flags: c_int) -> sys::ncclResult_t {
    outcome(|| {
        if u32::try_from(flags) != Ok(sys::NCCL_REVOKE_DEFAULT) {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        // Operations are issued to streams as they are called, so none is left in flight to revoke.
        with_communicator(comm, |communicator| {
            communicator.state = State::Revoked;
            Ok(())
        })
    })
}

fn transition(comm: sys::ncclComm_t, from: State, to: State) -> Result<(), sys::ncclResult_t> {
    with_communicator(comm, |communicator| {
        if communicator.state != from {
            return Err(sys::ncclResult_t::ncclInvalidUsage);
        }

        communicator.state = to;
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclCommMemStats"))]
pub(crate) unsafe extern "C" fn memory_statistics(
    comm: sys::ncclComm_t,
    statistic: sys::ncclCommMemStat_t,
    value: *mut u64,
) -> sys::ncclResult_t {
    outcome(|| {
        let state = with_communicator(comm, |communicator| Ok(communicator.state))?;
        // The emulator tracks no device memory as a communicator's own, so every size is zero.
        let statistic = match statistic {
            sys::ncclCommMemStat_t::ncclStatGpuMemSuspend
            | sys::ncclCommMemStat_t::ncclStatGpuMemPersist
            | sys::ncclCommMemStat_t::ncclStatGpuMemTotal => 0,
            sys::ncclCommMemStat_t::ncclStatGpuMemSuspended => u64::from(state == State::Suspended),
            _ => return Err(sys::ncclResult_t::ncclInvalidArgument),
        };
        // SAFETY: `value` is the caller's output slot.
        unsafe { store(value, statistic) }.map_err(invalid)
    })
}
