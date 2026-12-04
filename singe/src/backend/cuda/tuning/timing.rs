use std::time::Duration;

use crate::{
    backend::cuda::{CudaEvent, CudaStream, EventTiming},
    device::Device,
    error::{Error, Result},
};

pub(crate) fn median(mut samples: Vec<Duration>) -> Option<Duration> {
    samples.sort_unstable();
    samples.get(samples.len().checked_sub(1)? / 2).copied()
}

pub(crate) struct EventTimer {
    start: CudaEvent,
    end: CudaEvent,
}

impl EventTimer {
    pub(crate) fn create(device: Device) -> Result<Self> {
        Ok(Self {
            start: CudaEvent::create(device, EventTiming::Recorded)?,
            end: CudaEvent::create(device, EventTiming::Recorded)?,
        })
    }

    pub(crate) fn time<T>(
        &self,
        stream: &CudaStream,
        enqueue: impl FnOnce(&dyn Fn(&CudaStream) -> Result<()>) -> Result<T>,
    ) -> Result<(Duration, T)> {
        // The stream is held until `enqueue` calls `finish`, so a busy host cannot hide what differs between candidates.
        let hold = stream.hold()?;
        self.start.record(stream)?;
        let finish = |stream: &CudaStream| {
            let recorded = self.end.record(stream);
            hold.release();
            recorded
        };
        let enqueued = enqueue(&finish)?;
        self.end.synchronize()?;
        if hold.overran() {
            return Err(Error::unsupported_operation(
                "a timed run that waits for a stream held until it is enqueued",
            ));
        }

        Ok((self.end.elapsed_since(&self.start)?, enqueued))
    }
}
