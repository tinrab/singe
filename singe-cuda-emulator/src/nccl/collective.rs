use std::{
    collections::HashMap,
    ffi::c_int,
    slice,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use singe_nccl_sys as sys;
use singe_ptx::emulator::ExecutionError;

use crate::{
    gpu::collective::Ticket,
    nccl::{
        backend::SignalKey,
        reduce::{DataType, Reduction, Scalar},
        symmetric::Spaces,
    },
};

/// How long a rank waits at a rendezvous for the others before the operation fails.
///
/// The emulator cannot see whether the missing ranks will still arrive, so a wait this long stands for a deadlock or a rank that never calls.
pub(crate) const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(120);

/// What one rank asks a collective or transfer to do.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
    AllReduce(Reduction),
    Broadcast { root: usize },
    Reduce { reduction: Reduction, root: usize },
    AllGather,
    ReduceScatter(Reduction),
    AllToAll,
    Gather { root: usize },
    Scatter { root: usize },
    Send,
    Receive,
}

impl Kind {
    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::AllReduce(reduction), Self::AllReduce(other_reduction))
            | (Self::ReduceScatter(reduction), Self::ReduceScatter(other_reduction)) => {
                reduction.matches(other_reduction)
            }
            (
                Self::Reduce { reduction, root },
                Self::Reduce {
                    reduction: other_reduction,
                    root: other_root,
                },
            ) => reduction.matches(other_reduction) && root == other_root,
            _ => self == other,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::AllReduce(_) => "all-reduce",
            Self::Broadcast { .. } => "broadcast",
            Self::Reduce { .. } => "reduce",
            Self::AllGather => "all-gather",
            Self::ReduceScatter(_) => "reduce-scatter",
            Self::AllToAll => "all-to-all",
            Self::Gather { .. } => "gather",
            Self::Scatter { .. } => "scatter",
            Self::Send => "send",
            Self::Receive => "receive",
        }
    }

    fn reduction(&self) -> Option<&Reduction> {
        match self {
            Self::AllReduce(reduction)
            | Self::ReduceScatter(reduction)
            | Self::Reduce { reduction, .. } => Some(reduction),
            Self::Broadcast { .. }
            | Self::AllGather
            | Self::AllToAll
            | Self::Gather { .. }
            | Self::Scatter { .. }
            | Self::Send
            | Self::Receive => None,
        }
    }

    pub(crate) fn root(&self) -> Option<usize> {
        match self {
            Self::Broadcast { root }
            | Self::Reduce { root, .. }
            | Self::Gather { root }
            | Self::Scatter { root } => Some(*root),
            Self::AllReduce(_)
            | Self::AllGather
            | Self::ReduceScatter(_)
            | Self::AllToAll
            | Self::Send
            | Self::Receive => None,
        }
    }
}

/// One rank's part of an operation: what it asks for and its buffers.
#[derive(Debug, Clone)]
pub(crate) struct Contribution {
    pub(crate) kind: Kind,
    pub(crate) data_type: DataType,
    pub(crate) count: usize,
    pub(crate) send: u64,
    pub(crate) receive: u64,
}

/// Identifies an operation within a clique: the collective's sequence number, or a transfer's ranks and sequence number.
///
/// An operation captured into a graph keeps the key it was captured with, and each launch of the graph arrives at a new `replay` of it; an operation run directly has replay 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Collective {
        sequence: u64,
        replay: u64,
    },
    Transfer {
        from: usize,
        to: usize,
        sequence: u64,
        replay: u64,
    },
}

impl Key {
    pub(crate) const fn replayed(self, replay: u64) -> Self {
        match self {
            Self::Collective { sequence, .. } => Self::Collective { sequence, replay },
            Self::Transfer {
                from, to, sequence, ..
            } => Self::Transfer {
                from,
                to,
                sequence,
                replay,
            },
        }
    }

    /// Returns the rank of `party`: a collective's parties are its ranks, and a transfer's are its sender and receiver.
    pub(crate) fn rank(self, party: usize) -> usize {
        match self {
            Self::Collective { .. } => party,
            Self::Transfer { from, to, .. } => {
                if party == 0 {
                    from
                } else {
                    to
                }
            }
        }
    }
}

/// One party's arrival at an operation: what it asked for, and for the GPU backend, how to release its stream.
pub(crate) struct Arrival {
    pub(crate) contribution: Contribution,
    pub(crate) ticket: Option<Ticket>,
}

/// The arrivals at one operation, until every party has arrived and the operation ran.
#[derive(Default)]
pub(crate) struct Slot {
    pub(crate) arrivals: Vec<Option<Arrival>>,
    /// The operation's result, which every party of a PTX operation takes as it departs.
    pub(crate) outcome: Option<Result<(), ExecutionError>>,
    pub(crate) departed: usize,
    pub(crate) since: Option<Instant>,
    /// Whether the operation ran or was abandoned, so a late arrival cannot run it again.
    pub(crate) is_settled: bool,
}

impl Slot {
    pub(crate) fn missing_ranks(&self, key: Key) -> impl Iterator<Item = usize> {
        self.arrivals
            .iter()
            .enumerate()
            .filter(|(_, arrival)| arrival.is_none())
            .map(move |(party, _)| key.rank(party))
    }

    pub(crate) fn is_complete(&self) -> bool {
        self.arrivals.iter().all(Option::is_some)
    }

    pub(crate) fn contributions(&self) -> Vec<Contribution> {
        self.arrivals
            .iter()
            .flatten()
            .map(|arrival| arrival.contribution.clone())
            .collect()
    }
}

/// The ranks of communicators created from one unique identifier, and the operations they have in flight.
pub(crate) struct Clique {
    pub(crate) size: usize,
    slots: Mutex<HashMap<Key, Arc<Mutex<Slot>>>>,
    devices: Mutex<Vec<Option<usize>>>,
    known: Condvar,
    pub(crate) spaces: Mutex<Spaces>,
    /// Splits of this clique's communicators, by sequence number.
    pub(crate) splits: Mutex<HashMap<u64, Arc<Split>>>,
    /// Host signals that arrived and no wait has taken yet, by receiver, sender, signal, and context.
    pub(crate) signals: Mutex<HashMap<SignalKey, u64>>,
    growth: Mutex<Option<sys::ncclUniqueId>>,
    grown: Condvar,
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Clique {
    pub(crate) fn new(size: usize) -> Self {
        Self {
            size,
            slots: Mutex::new(HashMap::new()),
            devices: Mutex::new(vec![None; size]),
            known: Condvar::new(),
            spaces: Mutex::new(Spaces::default()),
            splits: Mutex::new(HashMap::new()),
            signals: Mutex::new(HashMap::new()),
            growth: Mutex::new(None),
            grown: Condvar::new(),
        }
    }

    pub(crate) fn set_device(&self, rank: usize, device: usize) {
        lock(&self.devices)[rank] = Some(device);
        self.known.notify_all();
    }

    /// Returns each rank's device, waiting for ranks that have not joined yet.
    pub(crate) fn devices(&self) -> Result<Vec<usize>, sys::ncclResult_t> {
        let devices = self
            .known
            .wait_timeout_while(lock(&self.devices), RENDEZVOUS_TIMEOUT, |devices| {
                devices.iter().any(Option::is_none)
            })
            .unwrap_or_else(PoisonError::into_inner)
            .0;
        devices
            .iter()
            .copied()
            .collect::<Option<Vec<usize>>>()
            .ok_or(sys::ncclResult_t::ncclInvalidUsage)
    }

    pub(crate) fn set_growth(&self, id: sys::ncclUniqueId) {
        *lock(&self.growth) = Some(id);
        self.grown.notify_all();
    }

    pub(crate) fn growth(&self) -> Result<sys::ncclUniqueId, sys::ncclResult_t> {
        // Ranks other than the coordinator grow without the identifier, so they wait for the coordinator to make it.
        self.grown
            .wait_timeout_while(lock(&self.growth), RENDEZVOUS_TIMEOUT, |growth| {
                growth.is_none()
            })
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .ok_or(sys::ncclResult_t::ncclInvalidUsage)
    }

    /// Returns `rank`'s device if the rank has joined.
    pub(crate) fn device_of(&self, rank: usize) -> Option<usize> {
        lock(&self.devices).get(rank).copied().flatten()
    }

    fn slot(&self, key: Key) -> Arc<Mutex<Slot>> {
        let parties = match key {
            Key::Collective { .. } => self.size,
            Key::Transfer { .. } => 2,
        };
        Arc::clone(lock(&self.slots).entry(key).or_insert_with(|| {
            Arc::new(Mutex::new(Slot {
                arrivals: (0..parties).map(|_| None).collect(),
                ..Slot::default()
            }))
        }))
    }

    /// Forgets the operation `key`, so a later operation with the same key starts a new slot.
    pub(crate) fn remove_slot(&self, key: Key) {
        lock(&self.slots).remove(&key);
    }
}

/// One rank's part of an operation, before it arrives.
pub(crate) struct Part {
    pub(crate) clique: Arc<Clique>,
    pub(crate) key: Key,
    pub(crate) slot: Arc<Mutex<Slot>>,
    pub(crate) party: usize,
    pub(crate) contribution: Contribution,
}

impl Part {
    pub(crate) fn new(
        clique: &Arc<Clique>,
        key: Key,
        party: usize,
        contribution: Contribution,
    ) -> Self {
        Self {
            slot: clique.slot(key),
            clique: Arc::clone(clique),
            key,
            party,
            contribution,
        }
    }

    pub(crate) fn replayed(&self, replay: u64) -> Self {
        Self::new(
            &self.clique,
            self.key.replayed(replay),
            self.party,
            self.contribution.clone(),
        )
    }

    pub(crate) fn capture(self) -> Self {
        // A capture never arrives at the slot its call opened.
        self.clique.remove_slot(self.key);
        self
    }
}

/// One output of an operation: `bytes` of staged input `input` from `offset`, written to `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Write {
    pub(crate) input: usize,
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
    pub(crate) to: u64,
}

/// One reduced output: `bytes` from `offset` of every staged input, folded in input order and written to `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fold {
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
    pub(crate) to: u64,
}

/// What an operation reads and writes once every party has arrived, in terms every backend can run.
///
/// A backend reads every input before it writes any output, so in-place buffers work.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plan {
    pub(crate) data_type: DataType,
    /// The address and length of each input, in rank order for a reduction.
    pub(crate) inputs: Vec<(u64, usize)>,
    pub(crate) writes: Vec<Write>,
    pub(crate) folds: Vec<Fold>,
    /// The reduction the folds apply, with each input's scalar for a scaled sum.
    pub(crate) reduction: Option<(Reduction, Vec<Scalar>)>,
}

impl Plan {
    /// Plans the operation the contributions ask for, or explains how the parties disagree.
    pub(crate) fn create(contributions: &[Contribution]) -> Result<Self, ExecutionError> {
        let first = &contributions[0];
        let mut plan = Self {
            data_type: first.data_type,
            inputs: Vec::new(),
            writes: Vec::new(),
            folds: Vec::new(),
            reduction: None,
        };
        if matches!(first.kind, Kind::Send | Kind::Receive) {
            let (send, receive) = (&contributions[0], &contributions[1]);
            if send.data_type != receive.data_type || send.count != receive.count {
                return Err(ExecutionError::Invalid(format!(
                    "nccl send of {} {:?} elements met a receive of {} {:?} elements",
                    send.count, send.data_type, receive.count, receive.data_type
                )));
            }

            let bytes = send.count * send.data_type.size();
            plan.inputs.push((send.send, bytes));
            plan.writes.push(Write {
                input: 0,
                offset: 0,
                bytes,
                to: receive.receive,
            });
            return Ok(plan);
        }

        for (rank, contribution) in contributions.iter().enumerate() {
            if !contribution.kind.matches(&first.kind)
                || contribution.data_type != first.data_type
                || contribution.count != first.count
            {
                return Err(ExecutionError::Invalid(format!(
                    "nccl ranks disagree on a collective: rank 0 called {} of {} {:?} elements, rank {rank} called {} of {} {:?} elements",
                    first.kind.name(),
                    first.count,
                    first.data_type,
                    contribution.kind.name(),
                    contribution.count,
                    contribution.data_type,
                )));
            }
        }

        let ranks = contributions.len();
        let chunk = first.count * first.data_type.size();
        if let Some(reduction) = first.kind.reduction() {
            let scalars = contributions
                .iter()
                .map(|contribution| match contribution.kind.reduction() {
                    Some(Reduction::ScaledSum(scalar)) => scalar.clone(),
                    _ => Scalar::Host(Vec::new()),
                })
                .collect();
            plan.reduction = Some((reduction.clone(), scalars));
        }

        let each = |plan: &mut Self, bytes: usize| {
            plan.inputs = contributions
                .iter()
                .map(|contribution| (contribution.send, bytes))
                .collect();
        };
        match &first.kind {
            Kind::AllReduce(_) => {
                each(&mut plan, chunk);
                plan.folds = contributions
                    .iter()
                    .map(|contribution| Fold {
                        offset: 0,
                        bytes: chunk,
                        to: contribution.receive,
                    })
                    .collect();
            }
            Kind::Reduce { root, .. } => {
                each(&mut plan, chunk);
                plan.folds.push(Fold {
                    offset: 0,
                    bytes: chunk,
                    to: contributions[*root].receive,
                });
            }
            Kind::ReduceScatter(_) => {
                each(&mut plan, chunk * ranks);
                plan.folds = contributions
                    .iter()
                    .enumerate()
                    .map(|(rank, contribution)| Fold {
                        offset: rank * chunk,
                        bytes: chunk,
                        to: contribution.receive,
                    })
                    .collect();
            }
            Kind::Broadcast { root } => {
                plan.inputs.push((contributions[*root].send, chunk));
                plan.writes = contributions
                    .iter()
                    .map(|contribution| Write {
                        input: 0,
                        offset: 0,
                        bytes: chunk,
                        to: contribution.receive,
                    })
                    .collect();
            }
            Kind::AllGather | Kind::Gather { .. } => {
                each(&mut plan, chunk);
                let targets = match &first.kind {
                    Kind::Gather { root } => slice::from_ref(&contributions[*root]),
                    _ => contributions,
                };
                for target in targets {
                    for rank in 0..ranks {
                        plan.writes.push(Write {
                            input: rank,
                            offset: 0,
                            bytes: chunk,
                            to: target.receive + (rank * chunk) as u64,
                        });
                    }
                }
            }
            Kind::Scatter { root } => {
                plan.inputs.push((contributions[*root].send, chunk * ranks));
                plan.writes = contributions
                    .iter()
                    .enumerate()
                    .map(|(rank, contribution)| Write {
                        input: 0,
                        offset: rank * chunk,
                        bytes: chunk,
                        to: contribution.receive,
                    })
                    .collect();
            }
            Kind::AllToAll => {
                each(&mut plan, chunk * ranks);
                for (to, contribution) in contributions.iter().enumerate() {
                    for from in 0..ranks {
                        plan.writes.push(Write {
                            input: from,
                            offset: to * chunk,
                            bytes: chunk,
                            to: contribution.receive + (from * chunk) as u64,
                        });
                    }
                }
            }
            Kind::Send | Kind::Receive => unreachable!("transfers return above"),
        }
        Ok(plan)
    }
}

/// A rank's clique and rank after a split, or `None` for a rank the split leaves out.
type Assignment = Option<(Arc<Clique>, usize)>;

#[derive(Default)]
struct SplitState {
    arrivals: Vec<Option<(c_int, c_int, usize)>>,
    results: Option<Vec<Assignment>>,
    takers: usize,
}

/// One `ncclCommSplit` across the ranks of a clique, resolved once every rank has called it.
pub(crate) struct Split {
    state: Mutex<SplitState>,
    complete: Condvar,
}

impl Split {
    pub(crate) fn new(ranks: usize) -> Self {
        Self {
            state: Mutex::new(SplitState {
                arrivals: vec![None; ranks],
                ..SplitState::default()
            }),
            complete: Condvar::new(),
        }
    }

    pub(crate) fn take(&self) -> usize {
        let mut state = lock(&self.state);
        state.takers += 1;
        state.takers
    }

    /// Records a rank's color, key, and device, and leaves the `excluded` ranks, which never call, without a color; a negative color leaves the rank out of every new communicator.
    pub(crate) fn arrive(
        &self,
        rank: usize,
        color: c_int,
        key: c_int,
        device: usize,
        excluded: &[usize],
    ) {
        let mut state = lock(&self.state);
        for &other in excluded {
            state.arrivals[other].get_or_insert((sys::NCCL_SPLIT_NOCOLOR, 0, 0));
        }

        state.arrivals[rank] = Some((color, key, device));
        let Some(arrivals) = state.arrivals.iter().copied().collect::<Option<Vec<_>>>() else {
            return;
        };
        state.results = Some(assign(&arrivals));
        drop(state);
        self.complete.notify_all();
    }

    /// Returns the clique and rank of `rank`'s new communicator, waiting for the other ranks to call the split.
    pub(crate) fn resolve(&self, rank: usize) -> Result<(Arc<Clique>, usize), sys::ncclResult_t> {
        let state = self
            .complete
            .wait_timeout_while(lock(&self.state), RENDEZVOUS_TIMEOUT, |state| {
                state.results.is_none()
            })
            .unwrap_or_else(PoisonError::into_inner)
            .0;
        state
            .results
            .as_ref()
            .and_then(|results| results[rank].clone())
            .ok_or(sys::ncclResult_t::ncclInvalidUsage)
    }
}

fn assign(arrivals: &[(c_int, c_int, usize)]) -> Vec<Assignment> {
    let mut assignments = vec![None; arrivals.len()];
    let mut colors: Vec<c_int> = arrivals
        .iter()
        .map(|(color, _, _)| *color)
        .filter(|color| *color >= 0)
        .collect();
    colors.sort_unstable();
    colors.dedup();
    for color in colors {
        let mut members: Vec<usize> = (0..arrivals.len())
            .filter(|rank| arrivals[*rank].0 == color)
            .collect();
        members.sort_by_key(|rank| (arrivals[*rank].1, *rank));
        let clique = Arc::new(Clique::new(members.len()));
        for (new_rank, parent_rank) in members.into_iter().enumerate() {
            clique.set_device(new_rank, arrivals[parent_rank].2);
            assignments[parent_rank] = Some((Arc::clone(&clique), new_rank));
        }
    }
    assignments
}

/// Describes the signals a rank still waits for after the rendezvous timeout.
pub(crate) fn missing_signals(
    rank: usize,
    waits: &[(SignalKey, u64)],
    arrived: impl Fn(&SignalKey) -> u64,
) -> String {
    let missing: Vec<String> = waits
        .iter()
        .map(|(key, expected)| {
            let (_, from, signal, context) = *key;
            format!(
                "{} of {expected} from rank {from} on signal {signal}, context {context}",
                arrived(key)
            )
        })
        .collect();
    format!(
        "rank {rank} waited {} s for signals and has {}",
        RENDEZVOUS_TIMEOUT.as_secs(),
        missing.join("; ")
    )
}
