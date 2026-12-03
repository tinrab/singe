use std::{
    collections::HashMap,
    iter,
    sync::{Mutex, MutexGuard},
};

#[cfg(feature = "cuda")]
use crate::backend::cuda::{copy_pinned_async, synchronize};
use crate::{
    data_type::DataType,
    device::Device,
    error::{Error, Result},
    nn::{FileTensor, checkpoint::read_parts},
    shape::Shape,
    tensor::Tensor,
    utility::{Locked, to_i64, to_u64, to_usize},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStatistics {
    pub slots: usize,
    pub hits: u64,
    pub misses: u64,
    pub bytes_copied: u64,
}

#[derive(Debug)]
pub enum ExpertSource {
    Host(Tensor),
    File(ExpertFiles),
}

impl ExpertSource {
    fn data_type(&self) -> DataType {
        match self {
            Self::Host(tensor) => tensor.data_type(),
            Self::File(files) => files.data_type,
        }
    }

    fn dimensions(&self) -> &[i64] {
        match self {
            Self::Host(tensor) => tensor.shape().dimensions(),
            Self::File(files) => files.shape.dimensions(),
        }
    }
}

#[derive(Debug)]
pub struct ExpertFiles {
    data_type: DataType,
    shape: Shape,
    stored: DataType,
    experts: Vec<Vec<FileTensor>>,
}

impl ExpertFiles {
    pub fn create(
        data_type: DataType,
        shape: Shape,
        experts: Vec<Vec<FileTensor>>,
    ) -> Result<Self> {
        let &[count, rows, columns] = shape.dimensions() else {
            return Err(Error::invalid_argument(
                "experts in a checkpoint as [E, rows, columns]",
            ));
        };
        let stored = experts
            .first()
            .and_then(|parts| parts.first())
            .map(FileTensor::data_type)
            .ok_or_else(|| Error::missing_input("experts in a checkpoint"))?;
        let expert =
            to_u64(rows * columns, "expert size")? * to_u64(stored.size_bytes(), "expert size")?;
        if experts.len() != to_usize(count, "expert count")?
            || experts.iter().any(|parts| {
                parts.iter().any(|part| part.data_type() != stored)
                    || parts.iter().map(FileTensor::byte_size).sum::<u64>() != expert
            })
        {
            return Err(Error::invalid_argument(
                "experts in a checkpoint whose parts fill each expert's rows in one type",
            ));
        }

        Ok(Self {
            data_type,
            shape,
            stored,
            experts,
        })
    }

    fn read(&self, first: usize, staging: &Tensor) -> Result<()> {
        let count = staging
            .shape()
            .dimensions()
            .first()
            .and_then(|&count| usize::try_from(count).ok())
            .unwrap_or(0);
        let experts = self
            .experts
            .get(first..first + count)
            .ok_or_else(|| Error::out_of_range("experts read from a checkpoint"))?;
        let storage = staging
            .storage()
            .as_cpu()
            .ok_or_else(|| Error::unsupported_operation("staging experts outside host memory"))?;
        let at = staging.storage_offset() * staging.data_type().size_bytes();
        let bytes = staging
            .shape()
            .byte_size(staging.data_type().size_bytes())?;
        read_parts(
            experts.iter().flatten(),
            storage
                .write_bytes()?
                .get_mut(at..at + bytes)
                .ok_or_else(|| Error::out_of_range("expert staging buffer"))?,
        )
    }
}

#[derive(Debug)]
pub struct ExpertCache {
    device: Device,
    banks: Vec<Tensor>,
    staging: Vec<Option<Tensor>>,
    layers: HashMap<String, CachedLayer>,
    slots: Mutex<Slots>,
}

#[derive(Debug)]
struct CachedLayer {
    index: usize,
    parts: Vec<ExpertSource>,
}

#[derive(Debug)]
struct Slots {
    slot_of: Vec<Vec<Option<usize>>>,
    owners: Vec<Option<(usize, usize)>>,
    chosen_at: Vec<u64>,
    clock: u64,
    usage: Vec<Vec<Usage>>,
    tokens: Vec<u64>,
    statistics: ExpertCacheStatistics,
}

#[derive(Debug, Clone, Copy, Default)]
struct Usage {
    frequency: f64,
    last: u64,
}

#[derive(Debug, Clone, Copy)]
struct Run {
    expert: usize,
    slot: usize,
    count: usize,
}

const HALF_LIFE: f64 = 128.0;

const CLASSES: i32 = 8;

impl ExpertCache {
    pub fn create(
        device: Device,
        layers: Vec<(String, Vec<ExpertSource>)>,
        bytes: usize,
    ) -> Result<Self> {
        let Some((_, first)) = layers.first() else {
            return Err(Error::missing_input("a layer of experts to cache"));
        };
        let parts = first
            .iter()
            .map(|source| match source.dimensions() {
                [_, expert @ ..] if !expert.is_empty() => Ok((source.data_type(), expert.to_vec())),
                _ => Err(Error::invalid_argument(
                    "cached experts need parts of rank two or more, [E, …]",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut counts = Vec::with_capacity(layers.len());
        for (name, sources) in &layers {
            let experts = sources
                .first()
                .and_then(|source| source.dimensions().first().copied())
                .ok_or_else(|| Error::missing_input(format!("experts of `{name}`")))?;
            let alike = sources.len() == parts.len()
                && sources
                    .iter()
                    .zip(&parts)
                    .all(|(source, (data_type, expert))| {
                        source.data_type() == *data_type
                            && source.dimensions().split_first()
                                == Some((&experts, expert.as_slice()))
                    });
            if !alike {
                return Err(Error::invalid_argument(format!(
                    "experts of `{name}` stored in the parts, shapes, and types of the other cached layers'"
                )));
            }

            counts.push(to_usize(experts, "expert count")?);
        }

        let most = counts.iter().copied().max().unwrap_or(0);
        let total = counts.iter().sum::<usize>();
        let expert_bytes = parts
            .iter()
            .map(|(data_type, expert)| {
                Ok(to_usize(expert.iter().product::<i64>(), "expert size")?
                    * data_type.size_bytes())
            })
            .sum::<Result<usize>>()?;
        let slots = (bytes / expert_bytes.max(1)).min(total);
        if slots < most {
            return Err(Error::invalid_argument(format!(
                "an expert cache of {bytes} bytes, which holds {slots} experts of {expert_bytes} bytes, fewer than the {most} of one layer"
            )));
        }

        let count = to_i64(slots, "slot count")?;
        let most = to_i64(most, "expert count")?;
        let rows = |count: i64, expert: &[i64]| {
            Shape::create(iter::once(count).chain(expert.iter().copied()))
        };
        let banks = parts
            .iter()
            .map(|(data_type, expert)| Tensor::zeroed_on(device, *data_type, rows(count, expert)?))
            .collect::<Result<Vec<_>>>()?;
        // A miss read from a file passes through a host buffer of one layer's experts of each part, as they are stored, pinned for a CUDA device.
        let mut staging = Vec::with_capacity(parts.len());
        for (index, (_, expert)) in parts.iter().enumerate() {
            let stored = layers
                .iter()
                .filter_map(|(_, sources)| match &sources[index] {
                    ExpertSource::File(files) => Some(files.stored),
                    ExpertSource::Host(_) => None,
                })
                .collect::<Vec<_>>();
            staging.push(match stored.first() {
                Some(&stored_type) if stored.iter().all(|&other| other == stored_type) => {
                    Some(staging_tensor(device, stored_type, rows(most, expert)?)?)
                }
                Some(_) => {
                    return Err(Error::invalid_argument(
                        "experts in a checkpoint stored in one type",
                    ));
                }
                None => None,
            });
        }

        let mut cached = HashMap::new();
        for (index, (name, sources)) in layers.into_iter().enumerate() {
            // Each layer's host copies replace the tensors they came from before the next layer's are made, so host memory holds one extra layer at a time.
            let parts = sources
                .into_iter()
                .map(|source| host_copy(source, device))
                .collect::<Result<Vec<_>>>()?;
            cached.insert(name, CachedLayer { index, parts });
        }

        Ok(Self {
            device,
            banks,
            staging,
            layers: cached,
            slots: Mutex::new(Slots {
                slot_of: counts.iter().map(|&count| vec![None; count]).collect(),
                owners: vec![None; slots],
                chosen_at: vec![0; slots],
                clock: 0,
                usage: counts
                    .iter()
                    .map(|&count| vec![Usage::default(); count])
                    .collect(),
                tokens: vec![0; counts.len()],
                statistics: ExpertCacheStatistics {
                    slots,
                    ..ExpertCacheStatistics::default()
                },
            }),
        })
    }

    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    #[must_use]
    pub fn has_layer(&self, name: &str) -> bool {
        self.layers.contains_key(name)
    }

    pub fn get_statistics(&self) -> Result<ExpertCacheStatistics> {
        Ok(self.lock()?.statistics)
    }

    pub(crate) fn run(
        &self,
        layer: &str,
        experts: &Tensor,
        run: impl FnOnce(&Tensor, &[Tensor]) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let cached = self
            .layers
            .get(layer)
            .ok_or_else(|| Error::missing_input("cached layer of experts"))?;
        if experts.device().is_meta() {
            return Err(Error::unsupported_operation_with_details(
                "tracing a mixture of experts",
                "cached experts are chosen on the host, step by step",
            ));
        }

        let chosen = experts.cast(DataType::I64)?.to_vec::<i64>()?;
        let mut slots = self.lock()?;
        let tokens = experts
            .shape()
            .dimensions()
            .first()
            .map_or(1, |rows| rows.unsigned_abs());
        let (assigned, runs) = slots.assign(cached.index, &chosen, tokens)?;
        self.fill(cached, &runs, &mut slots.statistics)?;
        let assigned = Tensor::from_vec(self.device, experts.shape().clone(), assigned)?;
        // The slots stay locked until the layer's work is enqueued, so no other call evicts them first.
        let output = run(&assigned, &self.banks);
        drop(slots);
        output
    }

    fn fill(
        &self,
        cached: &CachedLayer,
        runs: &[Run],
        statistics: &mut ExpertCacheStatistics,
    ) -> Result<()> {
        let index = |value: usize| to_i64(value, "expert index");
        let mut staged = 0;
        let mut waited = false;
        for &Run {
            expert,
            slot,
            count,
        } in runs
        {
            for ((bank, source), staging) in self.banks.iter().zip(&cached.parts).zip(&self.staging)
            {
                let target = bank.narrow(0, index(slot)?, index(count)?)?;
                let source = match (source, staging) {
                    (ExpertSource::Host(host), _) => {
                        host.narrow(0, index(expert)?, index(count)?)?
                    }
                    (ExpertSource::File(file), Some(staging)) => {
                        // The staging buffers may still feed the copies of an earlier call.
                        if !waited {
                            wait(self.device)?;
                            waited = true;
                        }

                        let staging = staging.narrow(0, index(staged)?, index(count)?)?;
                        file.read(expert, &staging)?;
                        staging
                    }
                    (ExpertSource::File(_), None) => {
                        return Err(Error::missing_input("staging buffer of an expert cache"));
                    }
                };
                copy(&target, &source)?;
                statistics.bytes_copied += to_u64(
                    source.shape().byte_size(source.data_type().size_bytes())?,
                    "copied bytes",
                )?;
            }

            staged += count;
        }
        Ok(())
    }

    fn lock(&self) -> Result<MutexGuard<'_, Slots>> {
        self.slots.locked("expert cache")
    }
}

impl Slots {
    fn assign(
        &mut self,
        layer: usize,
        chosen: &[i64],
        tokens: u64,
    ) -> Result<(Vec<i64>, Vec<Run>)> {
        self.clock += 1;
        let clock = self.clock;
        self.tokens[layer] += tokens;
        let count = self.slot_of[layer].len();
        // An expert one past the layer's last is another rank's, which runs in no slot.
        let remote = to_i64(count, "expert count")?;
        let mut distinct = chosen
            .iter()
            .filter(|&&expert| expert != remote)
            .map(|&expert| {
                usize::try_from(expert)
                    .ok()
                    .filter(|&expert| expert < count)
                    .ok_or_else(|| Error::invalid_argument("routed expert index"))
            })
            .collect::<Result<Vec<_>>>()?;
        distinct.sort_unstable();
        distinct.dedup();

        let now = self.tokens[layer];
        for &expert in &distinct {
            let usage = &mut self.usage[layer][expert];
            let decay = (-((now - usage.last) as f64) / HALF_LIFE).exp2();
            *usage = Usage {
                frequency: usage.frequency * decay + 1.0,
                last: now,
            };
        }

        let mut misses = Vec::new();
        for &expert in &distinct {
            if let Some(slot) = self.slot_of[layer][expert] {
                self.chosen_at[slot] = clock;
                self.statistics.hits += 1;
            } else {
                misses.push(expert);
            }
        }

        let mut runs: Vec<Run> = Vec::new();
        for expert in misses {
            // Empty slots go first, lowest first, which keeps consecutive misses in consecutive slots.
            let slot = match self.owners.iter().position(Option::is_none) {
                Some(slot) => slot,
                None => self.victim(clock)?,
            };
            if let Some((owner, evicted)) = self.owners[slot] {
                self.slot_of[owner][evicted] = None;
            }

            self.owners[slot] = Some((layer, expert));
            self.slot_of[layer][expert] = Some(slot);
            self.chosen_at[slot] = clock;
            self.statistics.misses += 1;
            // Misses of consecutive experts in consecutive slots are filled by one copy.
            match runs.last_mut() {
                Some(run) if run.expert + run.count == expert && run.slot + run.count == slot => {
                    run.count += 1;
                }
                _ => runs.push(Run {
                    expert,
                    slot,
                    count: 1,
                }),
            }
        }

        let slots = to_i64(self.chosen_at.len(), "slot count")?;
        let assigned = chosen
            .iter()
            .map(|&expert| {
                if expert == remote {
                    return Ok(slots);
                }

                let slot = usize::try_from(expert)
                    .ok()
                    .and_then(|expert| self.slot_of[layer][expert])
                    .ok_or_else(|| Error::invalid_argument("routed expert slot"))?;
                to_i64(slot, "slot index")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((assigned, runs))
    }

    fn victim(&self, clock: u64) -> Result<usize> {
        // As llama.cpp's `moe_cache_lru`, the victim has gone longest unused for how often it was used: tokens since its last use over two to the power of its use count's class.
        // The count decays by half every `HALF_LIFE` tokens and outlives eviction, so experts a layer chooses often stay, where least-recently-used eviction cycles with the layers and evicts each expert before its layer comes round again.
        let score = |slot: usize| {
            self.owners[slot].map_or(f64::INFINITY, |(layer, expert)| {
                let usage = self.usage[layer][expert];
                let class = (usage.frequency.max(1.0).log2().floor() as i32).min(CLASSES - 1);
                (self.tokens[layer] - usage.last) as f64 * (-f64::from(class)).exp2()
            })
        };
        (0..self.chosen_at.len())
            .filter(|&slot| self.chosen_at[slot] < clock)
            .max_by(|&left, &right| score(left).total_cmp(&score(right)))
            .ok_or_else(|| Error::invalid_argument("expert cache slots for one layer"))
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // Copies into the bank may still read the host copies and staging buffers, which drop with the cache.
        if let Err(error) = wait(self.device) {
            eprintln!(
                "failed to wait for an expert cache's copies: {}",
                singe_core::ErrorChain(&error)
            );
        }
    }
}

#[cfg(feature = "cuda")]
fn copy(target: &Tensor, source: &Tensor) -> Result<()> {
    if target.device().is_cuda() && source.is_pinned() && source.data_type() == target.data_type() {
        // SAFETY: the source is a view of a cached layer's host copy, which the cache keeps until it drops, and dropping it waits for the device's copies.
        return unsafe { copy_pinned_async(target, source) };
    }

    target.assign(source)
}

#[cfg(not(feature = "cuda"))]
fn copy(target: &Tensor, source: &Tensor) -> Result<()> {
    target.assign(source)
}

fn host_copy(source: ExpertSource, device: Device) -> Result<ExpertSource> {
    let ExpertSource::Host(tensor) = source else {
        return Ok(source);
    };
    let tensor = if tensor.device().is_cpu() {
        tensor.contiguous()?
    } else {
        tensor.to_device(Device::Cpu)?
    };
    if device.is_cuda() && !tensor.is_pinned() {
        return Ok(ExpertSource::Host(pinned(&tensor)?));
    }

    Ok(ExpertSource::Host(tensor))
}

#[cfg(feature = "cuda")]
fn staging_tensor(device: Device, data_type: DataType, shape: Shape) -> Result<Tensor> {
    if device.is_cuda() {
        return Tensor::zeros_pinned(data_type, shape);
    }

    Tensor::zeroed_on(Device::Cpu, data_type, shape)
}

#[cfg(not(feature = "cuda"))]
fn staging_tensor(_: Device, data_type: DataType, shape: Shape) -> Result<Tensor> {
    Tensor::zeroed_on(Device::Cpu, data_type, shape)
}

#[cfg(feature = "cuda")]
fn wait(device: Device) -> Result<()> {
    if device.is_cuda() {
        return synchronize(device);
    }

    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn wait(_: Device) -> Result<()> {
    Ok(())
}

#[cfg(feature = "cuda")]
fn pinned(tensor: &Tensor) -> Result<Tensor> {
    tensor.pin_memory()
}

#[cfg(not(feature = "cuda"))]
fn pinned(tensor: &Tensor) -> Result<Tensor> {
    Ok(tensor.clone())
}
