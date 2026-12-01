use std::{collections::BTreeMap, path::Path, sync::Arc};

use singe::{
    DataType, Device, Shape, Tensor,
    backend::cuda::{
        self,
        export::compiled::{CompiledProgram, ProgramInstance},
    },
    generation::{
        Decoder,
        step_inputs::{FIRST_TOKENS, PREVIOUS, STREAMS},
    },
    nn::{PageLayout, PageTable, TensorGroup},
};

use crate::{
    error::{Error, Result},
    function::{ExportManifest, GenerationManifest},
    utility::{to_i64, to_u64},
};

struct LogitsStep {
    name: String,
    rows: usize,
    inputs: Vec<String>,
}

pub struct ProgramDecoder {
    instance: ProgramInstance,
    pages: PageTable,
    steps: Vec<LogitsStep>,
    caches: BTreeMap<String, Tensor>,
    unfollowed: Tensor,
    first_tokens: Tensor,
    streams: Tensor,
}

impl ProgramDecoder {
    pub fn open(directory: &Path, weights: Option<Arc<Vec<u8>>>, device: Device) -> Result<Self> {
        let manifest = ExportManifest::read(directory)?;
        let generation = manifest.get_generation()?;
        let program = match weights {
            Some(weights) => CompiledProgram::open_with_weights(directory.to_owned(), weights)?,
            None => CompiledProgram::open(directory.to_owned())?,
        };
        let sized = [
            ("decode_logits", Some(generation.sequences)),
            ("prompt_logits", generation.prompt_rows),
        ];
        let mut steps = Vec::new();
        let mut caches = BTreeMap::new();
        for (name, rows) in sized {
            let Some(rows) = rows else {
                continue;
            };
            let interface = program
                .steps()
                .iter()
                .find(|interface| interface.name == name)
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "a generator without the step {name}; export it again to write its logits steps"
                    ))
                })?;
            // The caches are the inputs a step writes, which the caller holds, one tensor per name across the steps.
            for value in &interface.inputs {
                if value.written && !caches.contains_key(&value.graph_name) {
                    let cache =
                        Tensor::zeroed_on(device, value.data_type, value.layout.shape().clone())?;
                    caches.insert(value.graph_name.clone(), cache);
                }
            }

            steps.push(LogitsStep {
                name: name.to_owned(),
                rows,
                inputs: interface
                    .inputs
                    .iter()
                    .map(|value| value.graph_name.clone())
                    .collect(),
            });
        }

        let pages = page_table(generation)?;
        let sequences = to_i64(generation.sequences, "sequences")?;
        let zeros = |shape: &[i64]| -> Result<Tensor> {
            Ok(Tensor::zeroed_on(
                device,
                DataType::I64,
                Shape::create(shape.to_vec())?,
            )?)
        };
        Ok(Self {
            instance: program.instance(device)?,
            pages,
            steps,
            caches,
            unfollowed: zeros(&[sequences])?,
            first_tokens: zeros(&[sequences])?,
            streams: zeros(&[sequences, 2])?,
        })
    }

    fn input(
        &self,
        name: &str,
        previous: &Tensor,
        step: &[(String, Tensor)],
    ) -> singe::Result<Tensor> {
        let found = match name {
            PREVIOUS => Some(previous),
            FIRST_TOKENS => Some(&self.first_tokens),
            STREAMS => Some(&self.streams),
            _ => self.caches.get(name).or_else(|| {
                step.iter()
                    .find(|(packed, _)| packed == name)
                    .map(|(_, tensor)| tensor)
            }),
        };
        found.cloned().ok_or_else(|| {
            singe::Error::invalid_argument(format!(
                "a generator step's input {name}, which a decoder does not write"
            ))
        })
    }
}

impl Decoder for ProgramDecoder {
    fn sequences(&self) -> usize {
        self.pages.sequences()
    }

    fn step(&mut self, tokens: &[&[i64]], previous: Option<&Tensor>) -> singe::Result<Tensor> {
        let total = PageTable::step_tokens(tokens);
        let step = self
            .steps
            .iter()
            .find(|step| step.rows >= total)
            .ok_or_else(|| {
                singe::Error::invalid_argument(format!(
                    "a decode step of {total} rows, past the {} of the generator's largest step",
                    self.steps.last().map_or(0, |step| step.rows)
                ))
            })?;
        // The table changes only once the step has run, so a failed step leaves it where the caches are.
        let device = self.instance.device();
        let planned = self.pages.step_padded(device, tokens, step.rows)?;
        let previous = match previous {
            Some(previous) if previous.is_contiguous() => previous.clone(),
            Some(previous) => previous.contiguous()?,
            None => self.unfollowed.clone(),
        };
        let packed = planned.step().named_tensors();
        let inputs = step
            .inputs
            .iter()
            .map(|name| self.input(name, &previous, &packed))
            .collect::<singe::Result<Vec<_>>>()?;
        // The program runs on the default stream, which does not wait for this thread's stream, where Singe wrote `previous` and the step.
        if let Some(stream) = cuda::current_stream(device)? {
            stream.synchronize()?;
        }

        let mut outputs = self.instance.run_step(&step.name, &inputs, 1)?;
        self.pages.commit(planned)?;
        outputs
            .pop()
            .ok_or_else(|| singe::Error::missing_output("generator logits"))
    }

    fn reset(&mut self) {
        self.pages.reset();
    }

    fn release(&mut self, sequence: usize, tokens: &[i64]) -> singe::Result<()> {
        self.pages.release(sequence, tokens)
    }

    fn free_pages(&self) -> Option<usize> {
        Some(self.pages.free_pages())
    }

    fn pages_needed(&self, sequence: usize, added: usize) -> singe::Result<usize> {
        self.pages.pages_needed(sequence, added)
    }

    fn largest_chunk(&self) -> Option<usize> {
        self.steps
            .last()
            .map(|step| step.rows - self.pages.sequences())
    }

    fn cache_bytes(&self) -> singe::Result<u64> {
        let mut bytes = 0_u64;
        for cache in self.caches.values() {
            bytes += to_u64(cache.byte_size()?, "cache bytes")?;
        }
        Ok(bytes)
    }
}

fn page_table(generation: &GenerationManifest) -> Result<PageTable> {
    let layout = PageLayout {
        sequences: generation.sequences,
        capacity: to_i64(generation.capacity, "capacity")?,
        page_size: to_i64(generation.page_size, "page size")?,
        scratch_page: to_i64(generation.scratch_page, "scratch page")?,
        table_length: to_i64(generation.table_length, "page table length")?,
    };
    let padding_pages = generation
        .table_length
        .checked_sub(generation.scratch_page + generation.sequences)
        .ok_or_else(|| Error::invalid("a generator whose page table is shorter than its pages"))?;
    let pages = PageTable::create(layout.sequences, layout.capacity, layout.page_size)?
        .with_padding(padding_pages * generation.page_size)?;
    if pages.layout()? != layout {
        return Err(Error::invalid(format!(
            "a generator whose page layout {layout:?} differs from the one Singe plans for its sizes, {:?}",
            pages.layout()?
        )));
    }
    Ok(pages)
}
