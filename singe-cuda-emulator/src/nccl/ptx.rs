use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    task::Poll,
    time::Instant,
};

use singe_cuda_sys::runtime;
use singe_nccl_sys as sys;
use singe_ptx::emulator::{Agent, ExecutionError, HostMemory, Topology};

use crate::{
    driver_api::GRANULARITY,
    last_fault,
    machine::{Machine, submit_status},
    nccl::{
        Outcome,
        backend::{Backend, Multicast, Put, SignalKey},
        collective::{
            Arrival, Clique, Key, Part, Plan, RENDEZVOUS_TIMEOUT, Slot, lock, missing_signals,
        },
        cuda,
        gin::{self, Layout, Placement},
        invalid,
        reduce::{self, Scalar},
    },
};

/// The agent that performs GIN descriptors on the emulator's worker, added with the first GIN state.
static GIN_AGENT: OnceLock<Agent> = OnceLock::new();

/// One rank's part of an operation on the PTX emulator, polled on its stream until every party has arrived and the operation ran.
struct Polled {
    part: Option<Part>,
    clique: Arc<Clique>,
    key: Key,
    slot: Arc<Mutex<Slot>>,
    is_done: bool,
}

impl Polled {
    fn new(part: Part) -> Self {
        Self {
            clique: Arc::clone(&part.clique),
            key: part.key,
            slot: Arc::clone(&part.slot),
            part: Some(part),
            is_done: false,
        }
    }

    /// Arrives if it has not, runs the operation once every party has, and returns whether it ran.
    fn poll(&mut self, memory: &mut HostMemory<'_>) -> Result<bool, ExecutionError> {
        if self.is_done {
            return Ok(true);
        }

        let mut slot = lock(&self.slot);
        if let Some(part) = self.part.take() {
            slot.arrivals[part.party] = Some(Arrival {
                contribution: part.contribution,
                ticket: None,
            });
            slot.since.get_or_insert_with(Instant::now);
        }

        if slot.outcome.is_none() && slot.is_complete() {
            let outcome = Plan::create(&slot.contributions()).and_then(|plan| run(memory, &plan));
            slot.outcome = Some(outcome);
            slot.is_settled = true;
        }

        let Some(outcome) = slot.outcome.clone() else {
            let faulted = slot.missing_ranks(self.key).find(|&rank| {
                self.clique
                    .device_of(rank)
                    .is_some_and(|device| memory.is_faulted(device))
            });
            let error = if let Some(rank) = faulted {
                ExecutionError::Invalid(format!(
                    "nccl operation {:?} cannot finish: the device of rank {rank} faulted before the rank called it",
                    self.key
                ))
            } else if slot
                .since
                .is_none_or(|since| since.elapsed() <= RENDEZVOUS_TIMEOUT)
            {
                return Ok(false);
            } else {
                let missing: Vec<usize> = slot.missing_ranks(self.key).collect();
                ExecutionError::Invalid(format!(
                    "nccl operation {:?} waited {} s for ranks {missing:?}, which never called it",
                    self.key,
                    RENDEZVOUS_TIMEOUT.as_secs()
                ))
            };
            // The parties that arrived leave with the error, and a rank arriving later starts a new slot.
            slot.outcome = Some(Err(error.clone()));
            slot.is_settled = true;
            drop(slot);
            self.is_done = true;
            self.clique.remove_slot(self.key);
            return Err(error);
        };
        self.is_done = true;
        slot.departed += 1;
        let is_last = slot.departed == slot.arrivals.len();
        drop(slot);
        if is_last {
            self.clique.remove_slot(self.key);
        }
        outcome.map(|()| true)
    }
}

/// Polls every part of a group on one stream; the group finishes when all of its parts have run.
fn poll_parts(
    parts: &mut [Polled],
    memory: &mut HostMemory<'_>,
) -> Poll<Result<(), ExecutionError>> {
    let mut finished = true;
    for part in parts {
        finished &= part.poll(memory)?;
    }
    if finished {
        Poll::Ready(Ok(()))
    } else {
        Poll::Pending
    }
}

/// Runs `plan`, reading every input before writing any output.
fn run(memory: &mut HostMemory<'_>, plan: &Plan) -> Result<(), ExecutionError> {
    let inputs = plan
        .inputs
        .iter()
        .map(|(address, len)| Ok(memory.read(*address, *len)?.to_vec()))
        .collect::<Result<Vec<_>, ExecutionError>>()?;
    for write in &plan.writes {
        let input = &inputs[write.input][write.offset..write.offset + write.bytes];
        memory.write(write.to, input)?;
    }

    let Some((reduction, scalars)) = &plan.reduction else {
        return Ok(());
    };
    let scalars = scalars
        .iter()
        .map(|scalar| match scalar {
            Scalar::Host(bytes) => Ok(bytes.clone()),
            Scalar::Device(address) => Ok(memory.read(*address, plan.data_type.size())?.to_vec()),
        })
        .collect::<Result<Vec<_>, ExecutionError>>()?;
    for fold in &plan.folds {
        let pairs: Vec<(&[u8], &[u8])> = inputs
            .iter()
            .zip(&scalars)
            .map(|(input, scalar)| {
                (
                    &input[fold.offset..fold.offset + fold.bytes],
                    scalar.as_slice(),
                )
            })
            .collect();
        let mut output = vec![0; fold.bytes];
        reduce::reduce(plan.data_type, reduction, &pairs, &mut output);
        memory.write(fold.to, &output)?;
    }
    Ok(())
}

impl Machine {
    /// Queues `task` on `stream` of `device`.
    fn submit(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        task: impl FnMut(&mut HostMemory<'_>) -> Poll<Result<(), ExecutionError>> + Send + 'static,
    ) -> Outcome {
        let stream = self.stream(stream, device).map_err(invalid)?;
        drop(stream.host_task(task).map_err(cuda)?);
        Ok(())
    }

    /// Runs `task` on the worker outside every stream and waits for its result.
    fn on_host<T: Send + 'static>(
        &self,
        task: impl FnOnce(&mut HostMemory<'_>) -> Result<T, ExecutionError> + Send + 'static,
    ) -> Result<T, sys::ncclResult_t> {
        self.host(task).map_err(cuda)
    }
}

impl Backend for Machine {
    fn current_device(&self) -> Result<usize, sys::ncclResult_t> {
        self.runtime_device().map_err(cuda)
    }

    fn device_count(&self) -> usize {
        self.devices.len()
    }

    fn topology(&self) -> Topology {
        self.options.topology
    }

    fn has_multicast(&self) -> bool {
        true
    }

    fn handle(&self) -> usize {
        self.state().handle()
    }

    fn failure(&self, device: usize) -> Option<String> {
        self.device(device)
            .ok()?
            .fault()
            .map(|fault| fault.to_string())
    }

    fn last_failure(&self) -> Option<String> {
        last_fault().map(|fault| fault.to_string())
    }

    fn issue(&self, stream: runtime::cudaStream_t, device: usize, parts: Vec<Part>) -> Outcome {
        if !self.is_capturing(stream, device).map_err(invalid)? {
            let mut parts: Vec<Polled> = parts.into_iter().map(Polled::new).collect();
            return self.submit(stream, device, move |memory| poll_parts(&mut parts, memory));
        }

        let parts: Vec<Part> = parts.into_iter().map(Part::capture).collect();
        let replays = AtomicU64::new(0);
        self.enqueue(stream, device, move |stream| {
            let replay = replays.fetch_add(1, Ordering::Relaxed) + 1;
            let mut polled: Vec<Polled> = parts
                .iter()
                .map(|part| Polled::new(part.replayed(replay)))
                .collect();
            let submission = stream.host_task(move |memory| poll_parts(&mut polled, memory));
            drop(submission.map_err(|error| submit_status(&error))?);
            Ok(())
        })
        .map_err(cuda)
    }

    fn synchronize(&self, device: usize) -> Outcome {
        self.synchronize_device(device).map_err(cuda)
    }

    fn put_signal(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        put: Option<Put>,
        signal: SignalKey,
    ) -> Outcome {
        self.submit(stream, device, move |memory| {
            if let Some(put) = &put {
                let destination =
                    gin::resolve(put.clique, put.sequence, put.peer, put.offset, put.bytes)?;
                memory.copy(put.source, destination, put.bytes)?;
            }

            *lock(&clique.signals).entry(signal).or_default() += 1;
            Poll::Ready(Ok(()))
        })
    }

    fn wait_signals(
        &self,
        stream: runtime::cudaStream_t,
        device: usize,
        clique: Arc<Clique>,
        waits: Vec<(SignalKey, u64)>,
    ) -> Outcome {
        let mut since: Option<Instant> = None;
        self.submit(stream, device, move |memory| {
            let mut signals = lock(&clique.signals);
            let arrived = |key: &SignalKey| signals.get(key).copied().unwrap_or(0);
            if waits
                .iter()
                .all(|(key, expected)| arrived(key) >= *expected)
            {
                for (key, expected) in &waits {
                    if let Some(received) = signals.get_mut(key) {
                        *received -= expected;
                    }
                }
                return Poll::Ready(Ok(()));
            }

            let rank = waits.first().map_or(0, |((to, ..), _)| *to);
            let faulted = waits
                .iter()
                .filter(|(key, expected)| arrived(key) < *expected)
                .map(|((_, from, _, _), _)| *from)
                .find(|&from| {
                    clique
                        .device_of(from)
                        .is_some_and(|device| memory.is_faulted(device))
                });
            if let Some(from) = faulted {
                return Poll::Ready(Err(ExecutionError::Invalid(format!(
                    "rank {rank} waits for signals from rank {from}, whose device faulted"
                ))));
            }

            if since.get_or_insert_with(Instant::now).elapsed() > RENDEZVOUS_TIMEOUT {
                return Poll::Ready(Err(ExecutionError::Invalid(missing_signals(
                    rank, &waits, arrived,
                ))));
            }
            Poll::Pending
        })
    }

    fn allocate(&self, device: usize, bytes: u64) -> Result<u64, sys::ncclResult_t> {
        Self::allocate(self, device, bytes).map_err(cuda)
    }

    fn free(&self, address: u64) -> Outcome {
        Self::free(self, address).map_err(cuda)
    }

    fn write(&self, _device: usize, address: u64, bytes: Vec<u8>) -> Outcome {
        self.on_host(move |memory| memory.write(address, &bytes))
    }

    fn granularity(&self) -> u64 {
        GRANULARITY
    }

    fn allocate_physical(&self, device: usize, size: u64) -> Result<u64, sys::ncclResult_t> {
        let len = usize::try_from(size).map_err(invalid)?;
        self.on_host(move |memory| memory.allocate_physical(device, len))
    }

    fn release_physical(&self, physical: u64) -> Outcome {
        self.on_host(move |memory| memory.free(physical))
    }

    fn reserve(&self, size: u64, alignment: u64) -> Result<u64, sys::ncclResult_t> {
        let address = self.on_host(move |memory| memory.reserve(size, alignment))?;
        self.state().reservations.insert(address, size);
        Ok(address)
    }

    fn free_reservation(&self, address: u64, _size: u64) -> Outcome {
        self.on_host(move |memory| memory.free_reservation(address))?;
        self.state().reservations.remove(&address);
        Ok(())
    }

    fn map(&self, address: u64, size: u64, physical: u64, devices: &[usize]) -> Outcome {
        let devices = devices.to_vec();
        self.on_host(move |memory| {
            memory.map(address, size, physical, 0)?;
            for device in devices {
                memory.set_access(address, size, device, true)?;
            }
            Ok(())
        })
    }

    fn unmap(&self, address: u64, size: u64) -> Outcome {
        self.on_host(move |memory| memory.unmap(address, size))
    }

    fn multicast(
        &self,
        devices: &[usize],
        bytes: u64,
    ) -> Result<Option<Multicast>, sys::ncclResult_t> {
        let devices = devices.to_vec();
        self.on_host(move |memory| {
            let handle = memory.create_multicast(&devices, bytes)?;
            let base = memory.map_multicast(handle)?;
            Ok(Some(Multicast { handle, base }))
        })
    }

    fn bind_multicast(
        &self,
        multicast: Multicast,
        offset: u64,
        device: usize,
        physical: u64,
        physical_offset: u64,
        size: u64,
    ) -> Outcome {
        self.on_host(move |memory| {
            memory.bind_multicast(
                multicast.handle,
                offset,
                device,
                physical,
                physical_offset,
                size,
            )
        })
    }

    fn unbind_multicast(&self, multicast: Multicast, offset: u64, device: usize) -> Outcome {
        self.on_host(move |memory| memory.unbind_multicast(multicast.handle, offset, device))
    }

    fn install_gin(
        &self,
        layout: &Layout,
        device: usize,
        clique: usize,
        rank: usize,
        owner: u64,
    ) -> Result<Placement, sys::ncclResult_t> {
        let base = Backend::allocate(self, device, layout.bytes())?;
        let placement = gin::install(layout, base, clique, rank, owner, |block| {
            Backend::write(self, device, base, block)
        })
        .inspect_err(|_| {
            Backend::free(self, base).ok();
        })?;
        GIN_AGENT.get_or_init(|| {
            self.emulator
                .add_agent(|memory| gin::poll(memory).map(|_| ()))
        });
        Ok(placement)
    }

    fn uninstall_gin(&self, owner: u64) -> Outcome {
        gin::uninstall(owner).map_or(Ok(()), |block| Backend::free(self, block))
    }
}
