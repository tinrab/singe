use std::{
    ffi::{c_int, c_uint, c_void},
    slice,
};

use singe_cuda_sys::{driver, runtime};
use singe_nccl_sys as sys;

use crate::nccl::{
    Caller, active_caller,
    backend::{Put, backend},
    clique_key, invalid, outcome,
    reduce::DataType,
    symmetric,
};

/// Returns the calling rank and the peer it signals, after checking the peer, signal, and context.
fn sender(
    comm: sys::ncclComm_t,
    peer: c_int,
    signal: c_int,
    context: c_int,
) -> Result<(Caller, usize), sys::ncclResult_t> {
    let sender = active_caller(comm)?;
    let peer = usize::try_from(peer).map_err(invalid)?;
    if peer >= sender.clique.size || signal < 0 || context < 0 {
        return Err(sys::ncclResult_t::ncclInvalidArgument);
    }
    Ok((sender, peer))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclPutSignal"))]
pub(crate) unsafe extern "C" fn put_signal(
    source: *const c_void,
    count: driver::size_t,
    data_type: sys::ncclDataType_t,
    peer: c_int,
    window: sys::ncclWindow_t,
    offset: driver::size_t,
    signal: c_int,
    context: c_int,
    flags: c_uint,
    comm: sys::ncclComm_t,
    stream: runtime::cudaStream_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let (sender, peer) = sender(comm, peer, signal, context)?;
        let element_size = DataType::try_from(data_type)?.size();
        let bytes = usize::try_from(count)
            .map_err(invalid)?
            .checked_mul(element_size)
            .ok_or(sys::ncclResult_t::ncclInvalidArgument)?;
        let (key, sequence, _) = symmetric::window_identity(window)?;
        if flags != 0 || key != clique_key(&sender.clique) {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let Caller {
            clique,
            rank,
            device,
        } = sender;
        let put = Put {
            source: source.addr() as u64,
            clique: key,
            sequence,
            peer,
            offset,
            bytes,
        };
        backend()?.put_signal(
            stream,
            device,
            clique,
            Some(put),
            (peer, rank, signal, context),
        )
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclSignal"))]
pub(crate) unsafe extern "C" fn signal(
    peer: c_int,
    signal: c_int,
    context: c_int,
    flags: c_uint,
    comm: sys::ncclComm_t,
    stream: runtime::cudaStream_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let (sender, peer) = sender(comm, peer, signal, context)?;
        if flags != 0 {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let Caller {
            clique,
            rank,
            device,
        } = sender;
        backend()?.put_signal(stream, device, clique, None, (peer, rank, signal, context))
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclWaitSignal"))]
pub(crate) unsafe extern "C" fn wait_signal(
    count: c_int,
    descriptors: *mut sys::ncclWaitSignalDesc_t,
    comm: sys::ncclComm_t,
    stream: runtime::cudaStream_t,
) -> sys::ncclResult_t {
    outcome(|| {
        let count = usize::try_from(count).map_err(invalid)?;
        if count > 0 && descriptors.is_null() {
            return Err(sys::ncclResult_t::ncclInvalidArgument);
        }

        let descriptors = if count == 0 {
            Vec::new()
        } else {
            // SAFETY: the caller passes `count` descriptors.
            unsafe { slice::from_raw_parts(descriptors, count) }.to_vec()
        };
        let receiver = active_caller(comm)?;
        let mut waits = Vec::with_capacity(count);
        for descriptor in descriptors {
            let peer = usize::try_from(descriptor.peer).map_err(invalid)?;
            let expected = u64::try_from(descriptor.opCnt).map_err(invalid)?;
            if peer >= receiver.clique.size
                || expected == 0
                || descriptor.sigIdx < 0
                || descriptor.ctx < 0
            {
                return Err(sys::ncclResult_t::ncclInvalidArgument);
            }

            waits.push((
                (receiver.rank, peer, descriptor.sigIdx, descriptor.ctx),
                expected,
            ));
        }

        let Caller { clique, device, .. } = receiver;
        backend()?.wait_signals(stream, device, clique, waits)
    })
}
