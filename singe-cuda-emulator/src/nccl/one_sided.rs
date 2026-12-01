use std::{
    ffi::{c_int, c_uint, c_void},
    slice,
};

use singe_cuda_sys::{driver::size_t, runtime::cudaStream_t};
use singe_nccl_sys::{
    ncclComm_t, ncclDataType_t, ncclResult_t, ncclWaitSignalDesc_t, ncclWindow_t,
};

use crate::nccl::{
    Caller,
    backend::{Put, backend},
    caller, clique_key, invalid, outcome,
    reduce::DataType,
    symmetric,
};

/// Returns the calling rank and the peer it signals, after checking the peer, signal, and context.
fn sender(
    comm: ncclComm_t,
    peer: c_int,
    signal: c_int,
    context: c_int,
) -> Result<(Caller, usize), ncclResult_t> {
    let sender = caller(comm)?;
    let peer = usize::try_from(peer).map_err(invalid)?;
    if peer >= sender.clique.size || signal < 0 || context < 0 {
        return Err(ncclResult_t::ncclInvalidArgument);
    }
    Ok((sender, peer))
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclPutSignal"))]
pub(crate) unsafe extern "C" fn put_signal(
    source: *const c_void,
    count: size_t,
    data_type: ncclDataType_t,
    peer: c_int,
    window: ncclWindow_t,
    offset: size_t,
    signal: c_int,
    context: c_int,
    flags: c_uint,
    comm: ncclComm_t,
    stream: cudaStream_t,
) -> ncclResult_t {
    outcome(|| {
        let (sender, peer) = sender(comm, peer, signal, context)?;
        let element_size = DataType::try_from(data_type)?.size();
        let bytes = usize::try_from(count)
            .map_err(invalid)?
            .checked_mul(element_size)
            .ok_or(ncclResult_t::ncclInvalidArgument)?;
        let (key, sequence, _) = symmetric::window_identity(window)?;
        if flags != 0 || key != clique_key(&sender.clique) {
            return Err(ncclResult_t::ncclInvalidArgument);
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
    comm: ncclComm_t,
    stream: cudaStream_t,
) -> ncclResult_t {
    outcome(|| {
        let (sender, peer) = sender(comm, peer, signal, context)?;
        if flags != 0 {
            return Err(ncclResult_t::ncclInvalidArgument);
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
    descriptors: *mut ncclWaitSignalDesc_t,
    comm: ncclComm_t,
    stream: cudaStream_t,
) -> ncclResult_t {
    outcome(|| {
        let count = usize::try_from(count).map_err(invalid)?;
        if count > 0 && descriptors.is_null() {
            return Err(ncclResult_t::ncclInvalidArgument);
        }

        let descriptors = if count == 0 {
            Vec::new()
        } else {
            // SAFETY: the caller passes `count` descriptors.
            unsafe { slice::from_raw_parts(descriptors, count) }.to_vec()
        };
        let receiver = caller(comm)?;
        let mut waits = Vec::with_capacity(count);
        for descriptor in descriptors {
            let peer = usize::try_from(descriptor.peer).map_err(invalid)?;
            let expected = u64::try_from(descriptor.opCnt).map_err(invalid)?;
            if peer >= receiver.clique.size
                || expected == 0
                || descriptor.sigIdx < 0
                || descriptor.ctx < 0
            {
                return Err(ncclResult_t::ncclInvalidArgument);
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
