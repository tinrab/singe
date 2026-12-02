use std::{error::Error as StdError, result::Result as StdResult, sync::Arc};

use crate::{
    distributed::{Rank, RankGroup, RankStore, StoreKey},
    error::{DistributedError, Result},
    generation::Decoder,
    tensor::Tensor,
};

type RankDecoder = Box<dyn Decoder>;

#[derive(Debug)]
pub struct ParallelDecoder {
    group: Arc<RankGroup>,
    key: StoreKey,
    sequences: usize,
    shared_page_size: Option<usize>,
    largest_chunk: Option<usize>,
}

impl ParallelDecoder {
    pub fn create<E, F>(group: &Arc<RankGroup>, create: F) -> Result<Self>
    where
        E: StdError + Send + Sync + 'static,
        F: Fn(&mut RankStore) -> StdResult<RankDecoder, E> + Send + Sync + 'static,
    {
        let key = StoreKey::next();
        let shape = group
            .run(move |store| {
                let decoder = create(store)?;
                let shape = (
                    decoder.sequences(),
                    decoder.shared_page_size(),
                    decoder.largest_chunk(),
                );
                store.insert(key, decoder);
                Ok::<_, E>(shape)
            })
            .and_then(agreed);
        let (sequences, shared_page_size, largest_chunk) = match shape {
            Ok(shape) => shape,
            Err(error) => {
                // Ranks that made their decoder before another failed, or disagreed, free it.
                group.remove(key);
                return Err(error);
            }
        };
        Ok(Self {
            group: Arc::clone(group),
            key,
            sequences,
            shared_page_size,
            largest_chunk,
        })
    }

    fn each<T, F>(&self, work: F) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Fn(&mut RankDecoder, Rank) -> Result<T> + Send + Sync + 'static,
    {
        let key = self.key;
        self.group.run(move |store| {
            let rank = store.rank();
            work(store.get_mut::<RankDecoder>(key)?, rank)
        })
    }
}

fn agreed<T: PartialEq>(values: Vec<T>) -> Result<T> {
    let mut values = values.into_iter();
    let first = values.next().ok_or(DistributedError::Empty)?;
    if values.any(|value| value != first) {
        return Err(DistributedError::Failed.into());
    }
    Ok(first)
}

impl Decoder for ParallelDecoder {
    fn sequences(&self) -> usize {
        self.sequences
    }

    fn step(&mut self, tokens: &[&[i64]], previous: Option<&Tensor>) -> Result<Tensor> {
        let tokens = tokens.iter().map(|row| row.to_vec()).collect::<Vec<_>>();
        let previous = previous.cloned();
        // Ranks split by tensors all return the logits, and of pipeline stages only the last does, so the last rank's are the step's.
        let logits = self.each(move |decoder, rank| {
            let rows = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let previous = previous
                .as_ref()
                .map(|previous| previous.to_device(rank.device))
                .transpose()?;
            let logits = decoder.step(&rows, previous.as_ref())?;
            Ok((rank.index + 1 == rank.count).then_some(logits))
        })?;
        logits
            .into_iter()
            .last()
            .flatten()
            .ok_or_else(|| DistributedError::Stopped.into())
    }

    fn reset(&mut self) {
        // A group that fails here refuses every later call, which reports the failure.
        self.each(|decoder, _| {
            decoder.reset();
            Ok(())
        })
        .ok();
    }

    fn release(&mut self, sequence: usize, tokens: &[i64]) -> Result<()> {
        let tokens = tokens.to_vec();
        self.each(move |decoder, _| decoder.release(sequence, &tokens))?;
        Ok(())
    }

    fn attach(&mut self, sequence: usize, tokens: &[i64]) -> Result<usize> {
        let tokens = tokens.to_vec();
        agreed(self.each(move |decoder, _| decoder.attach(sequence, &tokens))?)
    }

    fn shared_page_size(&self) -> Option<usize> {
        self.shared_page_size
    }

    fn free_pages(&self) -> Option<usize> {
        self.each(|decoder, _| Ok(decoder.free_pages()))
            .ok()?
            .into_iter()
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .min()
    }

    fn pages_needed(&self, sequence: usize, added: usize) -> Result<usize> {
        let needed = self.each(move |decoder, _| decoder.pages_needed(sequence, added))?;
        Ok(needed.into_iter().max().unwrap_or(0))
    }

    fn largest_chunk(&self) -> Option<usize> {
        self.largest_chunk
    }

    fn report(&self) -> Result<Option<String>> {
        let reports = self.each(|decoder, _| decoder.report())?;
        Ok(reports.into_iter().next().flatten())
    }

    fn compile_steps(&mut self) -> Result<()> {
        self.each(|decoder, _| decoder.compile_steps())?;
        Ok(())
    }

    fn cache_bytes(&self) -> Result<u64> {
        // Each rank's device holds its own cache, so a budget for one device counts one rank's.
        let bytes = self.each(|decoder, _| decoder.cache_bytes())?;
        Ok(bytes.into_iter().max().unwrap_or(0))
    }
}

impl Drop for ParallelDecoder {
    fn drop(&mut self) {
        self.group.remove(self.key);
    }
}
