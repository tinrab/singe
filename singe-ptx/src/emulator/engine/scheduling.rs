use std::sync::atomic::AtomicBool;

use crate::emulator::{
    engine::{Cursor, Result, Warp, cancel},
    random::Random,
    runtime::Schedule,
};

const LONGEST_CHANGE_SPAN: u32 = 12;
const QUANTUM: u32 = 256;

pub(crate) enum WarpOrder {
    RoundRobin {
        next: usize,
        running: Option<usize>,
        left: u32,
    },
    Seeded(Priorities),
}

pub(crate) struct Priorities {
    random: Random,
    of_warp: Vec<u64>,
    running: Option<usize>,
    lowest: u64,
    span: usize,
    next_change: u64,
}

impl WarpOrder {
    pub(crate) fn create(schedule: Schedule, launch: u64) -> Self {
        let Schedule::Seeded(seed) = schedule else {
            return Self::RoundRobin {
                next: 0,
                running: None,
                left: 0,
            };
        };
        let mut random = Random::derive(seed, launch);
        // Each launch draws how far apart its priority changes fall, from one step to 4096, so seeds cover both fine and coarse interleavings.
        let span = 1 << random.below(LONGEST_CHANGE_SPAN as usize + 1);
        let next_change = random.below(span) as u64;
        Self::Seeded(Priorities {
            random,
            of_warp: Vec::new(),
            running: None,
            lowest: 1 << 62,
            span,
            next_change,
        })
    }

    pub(crate) fn draw_resident(&mut self, bound: usize) -> usize {
        match self {
            Self::RoundRobin { .. } => bound,
            Self::Seeded(priorities) => 1 + priorities.random.below(bound),
        }
    }

    pub(crate) fn admit(&mut self, warps: impl Iterator<Item = usize>) {
        let Self::Seeded(priorities) = self else {
            return;
        };
        for warp in warps {
            if let Some(priority) = priorities.of_warp.get_mut(warp) {
                *priority = priorities.lowest + (priorities.random.next() >> 2);
            }
        }
    }

    pub(crate) fn select(
        &mut self,
        warps: &mut [Warp],
        cursors: &[Cursor],
        steps: u64,
        woken: bool,
        cancellation: &AtomicBool,
    ) -> Result<Option<(usize, usize)>> {
        match self {
            Self::RoundRobin {
                next,
                running,
                left,
            } => {
                if let Some(id) = running.take()
                    && !woken
                    && *left > 0
                    && let Some(lane) = ready_lane(&mut warps[id], cursors)
                {
                    *left -= 1;
                    *running = Some(id);
                    return Ok(Some((id, lane)));
                }

                for _ in 0..warps.len() {
                    cancel(cancellation)?;
                    let id = *next;
                    *next = (id + 1) % warps.len();
                    if let Some(lane) = ready_lane(&mut warps[id], cursors) {
                        *running = Some(id);
                        *left = QUANTUM;
                        return Ok(Some((id, lane)));
                    }
                }
                Ok(None)
            }
            Self::Seeded(priorities) => {
                priorities.select(warps, cursors, steps, woken, cancellation)
            }
        }
    }

    pub(crate) fn continue_running(
        &mut self,
        warps: &mut [Warp],
        cursors: &[Cursor],
    ) -> Option<usize> {
        let Self::RoundRobin { running, left, .. } = self else {
            return None;
        };
        let id = (*running)?;
        if *left == 0 {
            return None;
        }

        let lane = ready_lane(&mut warps[id], cursors)?;
        *left -= 1;
        Some(lane)
    }
}

impl Priorities {
    fn select(
        &mut self,
        warps: &mut [Warp],
        cursors: &[Cursor],
        steps: u64,
        woken: bool,
        cancellation: &AtomicBool,
    ) -> Result<Option<(usize, usize)>> {
        while self.of_warp.len() < warps.len() {
            let priority = self.lowest + (self.random.next() >> 2);
            self.of_warp.push(priority);
        }

        // Probabilistic concurrency testing (Burckhardt et al., ASPLOS 2010): the ready warp of highest priority runs, and at random steps the running warp drops below every other.
        if steps >= self.next_change {
            if let Some(running) = self.running.take() {
                self.lowest -= 1;
                self.of_warp[running] = self.lowest;
            }

            self.next_change = steps + 1 + self.random.below(self.span) as u64;
        }

        if woken {
            self.running = None;
        }

        if let Some(running) = self.running {
            let warp = &mut warps[running];
            warp.cursor = self.random.below(warp.lanes.len());
            if let Some(lane) = ready_lane(warp, cursors) {
                return Ok(Some((running, lane)));
            }
        }

        let mut selected: Option<(usize, usize)> = None;
        for (id, warp) in warps.iter_mut().enumerate() {
            cancel(cancellation)?;
            if selected.is_some_and(|(best, _)| self.of_warp[best] >= self.of_warp[id]) {
                continue;
            }

            warp.cursor = self.random.below(warp.lanes.len());
            if let Some(lane) = ready_lane(warp, cursors) {
                selected = Some((id, lane));
            }
        }

        self.running = selected.map(|(id, _)| id);
        Ok(selected)
    }
}

fn ready_lane(warp: &mut Warp, cursors: &[Cursor]) -> Option<usize> {
    let size = warp.lanes.len();
    for _ in 0..size {
        let lane = warp.lanes.start + warp.cursor;
        warp.cursor = (warp.cursor + 1) % size;
        if cursors[lane].depth != 0 && !cursors[lane].waiting {
            return Some(lane);
        }
    }
    None
}
