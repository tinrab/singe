use std::{
    collections::{HashMap, VecDeque},
    sync::{Condvar, Mutex, MutexGuard},
};

use crate::{
    error::{DistributedError, Error, Result},
    tensor::Tensor,
    utility::Locked,
};

#[derive(Debug)]
pub(crate) struct HostGroup {
    count: usize,
    state: Mutex<HostState>,
    arrived: Condvar,
    pairs: Mutex<PairState>,
    paired: Condvar,
}

#[derive(Debug, Default)]
struct PairState {
    sent: HashMap<(usize, usize), VecDeque<Tensor>>,
    arrivals: HashMap<(usize, usize, Side), u64>,
    aborted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Side {
    Sender,
    Receiver,
}

#[derive(Debug)]
struct HostState {
    slots: Vec<Option<Tensor>>,
    waiting: usize,
    round: u64,
    aborted: bool,
}

impl HostGroup {
    pub(crate) fn new(count: usize) -> Self {
        Self {
            count,
            state: Mutex::new(HostState {
                slots: vec![None; count],
                waiting: 0,
                round: 0,
                aborted: false,
            }),
            arrived: Condvar::new(),
            pairs: Mutex::default(),
            paired: Condvar::new(),
        }
    }

    pub(crate) fn abort(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.aborted = true;
        }

        if let Ok(mut pairs) = self.pairs.lock() {
            pairs.aborted = true;
        }

        self.arrived.notify_all();
        self.paired.notify_all();
    }

    pub(crate) fn post(&self, from: usize, to: usize, tensor: Tensor) -> Result<()> {
        let mut pairs = self.pairs.locked("host rank pairs")?;
        if pairs.aborted {
            return Err(DistributedError::Failed.into());
        }

        pairs.sent.entry((from, to)).or_default().push_back(tensor);
        drop(pairs);
        self.paired.notify_all();
        Ok(())
    }

    pub(crate) fn take(&self, from: usize, to: usize) -> Result<Tensor> {
        let pairs = self.pairs.locked("host rank pairs")?;
        self.wait_pairs(pairs, |pairs| {
            pairs
                .sent
                .get_mut(&(from, to))
                .and_then(VecDeque::pop_front)
        })
    }

    pub(crate) fn meet_pair(&self, from: usize, to: usize, side: Side) -> Result<()> {
        let other = match side {
            Side::Sender => Side::Receiver,
            Side::Receiver => Side::Sender,
        };
        let mut pairs = self.pairs.locked("host rank pairs")?;
        let arrivals = pairs.arrivals.entry((from, to, side)).or_default();
        *arrivals += 1;
        let arrival = *arrivals;
        self.paired.notify_all();
        self.wait_pairs(pairs, |pairs| {
            pairs
                .arrivals
                .get(&(from, to, other))
                .is_some_and(|&arrivals| arrivals >= arrival)
                .then_some(())
        })
    }

    fn wait_pairs<T>(
        &self,
        mut pairs: MutexGuard<'_, PairState>,
        mut ready: impl FnMut(&mut PairState) -> Option<T>,
    ) -> Result<T> {
        loop {
            if pairs.aborted {
                return Err(DistributedError::Failed.into());
            }

            if let Some(value) = ready(&mut pairs) {
                return Ok(value);
            }

            pairs = self
                .paired
                .wait(pairs)
                .map_err(|_| Error::poisoned("host rank pairs"))?;
        }
    }

    pub(crate) fn meet(&self) -> Result<()> {
        drop(self.wait(self.state.locked("host rank group")?)?);
        Ok(())
    }

    pub(crate) fn exchange(&self, rank: usize, tensor: Tensor) -> Result<Vec<Tensor>> {
        let mut state = self.state.locked("host rank group")?;
        state.slots[rank] = Some(tensor);
        state = self.wait(state)?;
        let tensors = state
            .slots
            .iter()
            .map(|slot| slot.clone().ok_or_else(|| DistributedError::Stopped.into()))
            .collect::<Result<Vec<_>>>()?;
        // A rank refills its slot for the next exchange only once every rank has read this one.
        state = self.wait(state)?;
        state.slots[rank] = None;
        drop(state);
        Ok(tensors)
    }

    pub(crate) fn all_reduce(&self, rank: usize, tensor: &Tensor) -> Result<Tensor> {
        let tensors = self.exchange(rank, tensor.contiguous()?)?;
        // Every rank sums in rank order, so every rank gets the same bits.
        let (first, rest) = tensors.split_first().ok_or(DistributedError::Empty)?;
        rest.iter()
            .try_fold(first.clone(), |sum, tensor| sum.add(tensor))
    }

    fn wait<'a>(&self, mut state: MutexGuard<'a, HostState>) -> Result<MutexGuard<'a, HostState>> {
        if state.aborted {
            return Err(DistributedError::Failed.into());
        }

        state.waiting += 1;
        if state.waiting == self.count {
            state.waiting = 0;
            state.round += 1;
            self.arrived.notify_all();
            return Ok(state);
        }

        let round = state.round;
        while state.round == round && !state.aborted {
            state = self
                .arrived
                .wait(state)
                .map_err(|_| Error::poisoned("host rank group"))?;
        }

        if state.aborted {
            return Err(DistributedError::Failed.into());
        }
        Ok(state)
    }
}
