use std::{collections::HashMap, iter};

#[cfg(feature = "cuda")]
use crate::graph::GraphCudaOptions;
use crate::{
    data_type::DataType,
    device::Device,
    distributed::Rank,
    error::{Error, Result},
    generation::{
        Choice, Decoder, GenerationOptions, choose,
        compiled::{CompiledStepCache, capture_step},
        step_inputs::{FIRST_TOKENS, PREVIOUS, STREAMS},
    },
    graph::{Graph, GraphExecutor, GraphPrepareOptions, SharedArena},
    nn::{
        CacheSize, ContextRows, ContextSplit, DecodeCache, DecodeStep, DecoderModel, Model,
        ModelState, PageLayout, PageTable, TensorGroup, caches_from_inputs, context_tokens,
        named_cache_inputs,
    },
    shape::Shape,
    tensor::{DrawSource, Tensor},
    utility::{to_i64, to_u64},
};

// The steps past one token per row that a compiled decoder compiles, by the extra tokens they read: `smallest`, then twice as many each time, up to `largest` and to one less than a sequence's capacity, which is always the last.
// A step pads to the smallest compiled one that holds it, so a prompt up to the largest reads in one step, padded to less than twice its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptChunking {
    pub smallest: usize,
    pub largest: usize,
}

impl PromptChunking {
    // Compiles only the step of one token per row, so a prompt reads a token per step.
    pub const NONE: Self = Self {
        smallest: 0,
        largest: 0,
    };

    // Prompts read in steps of at most 1024 tokens, the larger compiled only when the capacity reaches them.
    pub const STANDARD: Self = Self {
        smallest: 16,
        largest: 1024,
    };

    // Returns the extra tokens of each step to compile for sequences of `capacity` tokens, smallest first.
    #[must_use]
    pub fn sizes(self, capacity: i64) -> Vec<usize> {
        let limit = self
            .largest
            .min(usize::try_from(capacity.saturating_sub(1)).unwrap_or(0));
        if limit == 0 {
            return Vec::new();
        }

        let mut sizes = Vec::new();
        let mut size = self.smallest.max(1);
        while size < limit {
            sizes.push(size);
            size = size.saturating_mul(2);
        }

        sizes.push(limit);
        sizes
    }
}

impl Default for PromptChunking {
    fn default() -> Self {
        Self::STANDARD
    }
}

// How much a [`CachedDecoder`] holds, and which steps it compiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderOptions {
    // How many sequences each step takes.
    pub sequences: usize,
    // The most tokens each sequence holds, prompt included.
    pub capacity: i64,
    // The slots per cache page.
    pub page_size: i64,
    // The tokens a cache holds across its sequences, or enough for every sequence's capacity at once.
    pub cache_tokens: Option<i64>,
    // The most bytes the caches take, which holds them to fewer tokens than `cache_tokens` where those take more.
    pub cache_bytes: Option<u64>,
    // The prompt steps a compiled decoder compiles beside the step of one token per row.
    pub prompt_chunks: PromptChunking,
    // Whether sequences that start with the same tokens share their cache pages, where every cache allows it.
    pub shared_prefixes: bool,
    // The rank this decoder runs on when its group splits each sequence's cache by tokens, so its caches hold about `1 / N` of every sequence.
    pub context: Option<ContextSplit>,
}

impl DecoderOptions {
    #[must_use]
    pub const fn new(sequences: usize, capacity: i64) -> Self {
        Self {
            sequences,
            capacity,
            page_size: 32,
            cache_tokens: None,
            cache_bytes: None,
            prompt_chunks: PromptChunking::STANDARD,
            shared_prefixes: false,
            context: None,
        }
    }

    #[must_use]
    pub const fn with_page_size(mut self, page_size: i64) -> Self {
        self.page_size = page_size;
        self
    }

    // Shares a cache of `cache_tokens` tokens among the sequences, which a step overrunning fails on with `Error::CacheFull` and changes nothing.
    #[must_use]
    pub const fn with_cache_tokens(mut self, cache_tokens: i64) -> Self {
        self.cache_tokens = Some(cache_tokens);
        self
    }

    #[must_use]
    pub const fn with_cache_bytes(mut self, cache_bytes: u64) -> Self {
        self.cache_bytes = Some(cache_bytes);
        self
    }

    #[must_use]
    pub const fn with_prompt_chunks(mut self, prompt_chunks: PromptChunking) -> Self {
        self.prompt_chunks = prompt_chunks;
        self
    }

    // Shares the cache pages of prompts that start alike, on a decoder whose caches all allow it, and leaves sharing off on any other.
    // Beam search and truncation then refuse to run, since both would write pages another sequence may read.
    #[must_use]
    pub const fn with_shared_prefixes(mut self) -> Self {
        self.shared_prefixes = true;
        self
    }

    // Caches only `rank`'s share of each sequence's tokens, as `PageTable::with_context` describes; `cache_tokens` and `cache_bytes` then count the rank's tokens.
    // The rank runs only the tokens it caches, unless `fitted` finds a layer whose state follows every token.
    #[must_use]
    pub const fn with_context(mut self, rank: Rank) -> Self {
        self.context = Some(ContextSplit {
            rank,
            rows: ContextRows::Own,
        });
        self
    }

    // Returns the extra tokens of each prompt step a compiled decoder compiles, smallest first.
    #[must_use]
    pub fn chunk_sizes(&self) -> Vec<usize> {
        self.prompt_chunks.sizes(self.capacity)
    }

    // Returns the most tokens of one sequence this decoder's caches hold.
    fn cached_capacity(&self) -> Result<i64> {
        self.context.map_or(Ok(self.capacity), |split| {
            context_tokens(self.capacity, split.rank)
        })
    }

    // Plans the pages of a decoder with these options, with room in each step's page table to pad it up to the largest prompt step.
    pub fn page_table(&self) -> Result<PageTable> {
        let cache_tokens = match (self.cache_tokens, self.context) {
            (None, Some(_)) => {
                // Every sequence may end part way into a page of its own.
                let pages = (self.cached_capacity()? - 1) / self.page_size + 1;
                Some(
                    to_i64(self.sequences, "sequences")?
                        .checked_mul(pages * self.page_size)
                        .ok_or_else(|| Error::out_of_range("page table size"))?,
                )
            }
            (cache_tokens, _) => cache_tokens,
        };
        let mut table = match cache_tokens {
            Some(cache_tokens) => PageTable::create_shared(
                self.sequences,
                self.capacity,
                self.page_size,
                cache_tokens,
            )?,
            None => PageTable::create(self.sequences, self.capacity, self.page_size)?,
        };
        if let Some(split) = self.context {
            table = table.with_context(split);
        }
        table.with_padding(self.chunk_sizes().last().copied().unwrap_or(0))
    }

    pub fn fitted<L: DecoderModel>(self, model: &Model<L>) -> Result<Self> {
        let data_type = model.state().floating_type()?;
        let caches =
            model
                .layer()
                .caches(data_type, Device::Meta, self.page_table()?.cache_size()?)?;
        let attention_only = caches.iter().all(DecodeCache::shares_pages);
        // A rank of a context split holds every `N`th token of a sequence, so its pages hold no run of a prompt's tokens another sequence could share.
        // A recurrent layer's state follows every token in turn, so a model with one runs every token on every rank.
        let options = Self {
            shared_prefixes: self.shared_prefixes && self.context.is_none() && attention_only,
            context: self.context.map(|split| ContextSplit {
                rows: if attention_only {
                    ContextRows::Own
                } else {
                    ContextRows::Every
                },
                ..split
            }),
            ..self
        };
        let Some(budget) = self.cache_bytes else {
            return Ok(options);
        };
        let bytes = caches_bytes(&caches)?;
        if bytes <= budget {
            return Ok(options);
        }

        let sequences = to_i64(self.sequences, "sequences")?;
        let capacity = self.cached_capacity()?;
        let tokens = self
            .cache_tokens
            .unwrap_or_else(|| sequences.saturating_mul(capacity));
        let fitting = to_i64(
            i128::from(tokens) * i128::from(budget) / i128::from(bytes),
            "cache tokens",
        )?;
        if fitting < capacity {
            return Err(Error::invalid_argument(format!(
                "a decoder cache for one sequence of {} tokens takes more than its budget of {budget} bytes",
                self.capacity
            )));
        }

        Ok(Self {
            cache_tokens: Some(fitting),
            ..options
        })
    }
}

// One decode step as a graph, the inputs it reads, and what it computed on them: the logits of each sequence's last token, or with a choice, the token each sequence chose.
#[derive(Debug)]
pub struct DecoderStepGraph {
    pub graph: Graph,
    pub inputs: HashMap<String, Tensor>,
    pub output: Tensor,
    // A choosing step's twin, on the same inputs, that returns the logits it chooses from.
    // Rounding can swap a near tie between two tokens, so tuning measures the twin, judging its logits within their type's rounding, and checking a program tells such a swap in its choice from a wrong one by the twin's output.
    pub scoring: Option<Box<Self>>,
    // Where the step's tokens fall in its paged cache, which `CudaExport::with_decoding` writes a generation loop from.
    pub layout: PageLayout,
    pub rows: usize,
}

// A model's generation state: its pages and caches, and optionally compiled steps, by the tokens they read.
//
// Once compiled, a decoder runs only steps it compiled: a step pads to the smallest compiled one that holds it, and a larger step fails.
#[derive(Debug)]
pub struct CachedDecoder<L: DecoderModel> {
    model: Model<L>,
    device: Device,
    pages: PageTable,
    tables: L::Tables,
    caches: Vec<L::Cache>,
    chunks: Vec<usize>,
    compiled: Option<(CompiledStepCache, GraphPrepareOptions)>,
    unfollowed: Tensor,
}

// What a captured step returns: its logits, or, when it chooses, the tokens it chose from them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Returns {
    Logits,
    Tokens,
}

fn previous_tokens(device: Device, sequences: usize) -> Result<Tensor> {
    let sequences = to_i64(sequences, "sequences")?;
    Tensor::zeroed_on(device, DataType::I64, Shape::create([sequences])?)
}

fn step_forward<L: DecoderModel>(
    layer: &L,
    choice: Option<&GenerationOptions>,
    step: &DecodeStep,
    tables: &L::Tables,
    caches: &[L::Cache],
    extra: &[Tensor],
    state: &ModelState,
) -> Result<Vec<Tensor>> {
    // A step reads the tokens the step before chose, then `first_tokens` when it chooses, and `streams` when it samples.
    let [previous, rest @ ..] = extra else {
        return Err(Error::missing_input("the tokens the step before chose"));
    };
    let logits = layer.forward(&step.follow(previous)?, tables, caches, state)?;
    let Some(options) = choice else {
        return Ok(vec![logits]);
    };
    let (first, draws) = match rest {
        [first] => (first, DrawSource::Generator(None)),
        [first, streams] => (first, DrawSource::Streams(streams)),
        _ => return Err(Error::missing_input("the rows choosing their first token")),
    };
    let sampling = [options.sampling];
    let chosen = choose(&logits, &Choice::new(first, options, &sampling, draws))?;
    Ok(vec![chosen.tokens])
}

fn cache_bytes<L: DecoderModel>(layer: &L, data_type: DataType, size: CacheSize) -> Result<u64> {
    caches_bytes(&layer.caches(data_type, Device::Meta, size)?)
}

fn caches_bytes<C: DecodeCache>(caches: &[C]) -> Result<u64> {
    let mut bytes = 0_u64;
    for cache in caches {
        for (_, tensor) in cache.named_tensors() {
            bytes = bytes.saturating_add(to_u64(tensor.byte_size()?, "decoder cache bytes")?);
        }
    }
    Ok(bytes)
}

impl<L: DecoderModel> CachedDecoder<L> {
    // Creates a decoder on the device `model`'s state is on, in the type of its weights.
    pub fn create(model: &Model<L>, options: DecoderOptions) -> Result<Self> {
        let device = model.state().device()?;
        let data_type = model.state().floating_type()?;
        let options = options.fitted(model)?;
        let mut pages = options.page_table()?;
        let caches = model
            .layer()
            .caches(data_type, device, pages.cache_size()?)?;
        if options.shared_prefixes {
            pages = pages.with_shared_prefixes();
        }
        Ok(Self {
            model: model.clone(),
            device,
            tables: model.layer().tables(data_type, device, options.capacity)?,
            caches,
            unfollowed: previous_tokens(device, pages.sequences())?,
            pages,
            chunks: options.chunk_sizes(),
            compiled: None,
        })
    }

    // Compiles the step of one token per sequence and a step for each prompt chunk the options asked for, which every later step then runs.
    //
    // Preparing freezes bound state, and the cache changes on every step, so the cache is an input the step reads and writes in place.
    pub fn compile(&mut self) -> Result<()> {
        self.compile_under(GraphPrepareOptions::new(self.device))
    }

    // Compiles the steps as `compile` does, under `cuda`, whose records hold for a step only if they were tuned on `chunk_step_graph` of its size.
    #[cfg(feature = "cuda")]
    pub fn compile_with(&mut self, cuda: GraphCudaOptions) -> Result<()> {
        self.compile_under(GraphPrepareOptions::new(self.device).with_cuda_options(cuda))
    }

    fn compile_under(&mut self, options: GraphPrepareOptions) -> Result<()> {
        if self.model.state().expert_cache().is_some() {
            return Err(Error::unsupported_operation_with_details(
                "compiling a decoder",
                "its cached experts are chosen on the host, step by step",
            ));
        }

        // Only one step runs at a time, so the steps share their buffers.
        let options = options.sharing_buffers(&SharedArena::default());
        self.compiled = Some((CompiledStepCache::default(), options));
        let compiled = self.compile_chunk(0);
        if compiled.is_err() {
            self.compiled = None;
        }
        compiled
    }

    // Compiles the step that reads `chunk` extra tokens per sequence, under the options `compile` took.
    fn compile_chunk(&mut self, chunk: usize) -> Result<()> {
        let (layer, data_type) = (self.model.layer(), self.model.state().floating_type()?);
        let meta = layer.caches(data_type, Device::Meta, self.pages.cache_size()?)?;
        let (steps, options) = self
            .compiled
            .as_mut()
            .ok_or_else(|| Error::invalid_argument("a decoder that did not compile"))?;
        steps.compile(
            &self.model,
            &self.tables,
            &self.pages,
            self.pages.sequences() + chunk,
            &meta,
            &self.caches,
            vec![(
                PREVIOUS.to_owned(),
                previous_tokens(Device::Meta, self.pages.sequences())?,
            )],
            options.clone(),
            |step, tables, caches, extra, state| {
                step_forward(layer, None, step, tables, caches, extra, state)
            },
        )
    }

    // Compiles the step a step of `tokens` runs, the smallest of the planned sizes that holds it, if it is not yet compiled.
    fn compile_for(&mut self, tokens: &[&[i64]]) -> Result<()> {
        let (total, sequences) = (self.pages.step_rows(tokens)?, self.pages.sequences());
        let needed = iter::once(0)
            .chain(self.chunks.iter().copied())
            .find(|&chunk| chunk + sequences >= total);
        match needed {
            Some(chunk)
                if self
                    .compiled
                    .as_ref()
                    .is_some_and(|(steps, _)| steps.get(chunk + sequences).is_none()) =>
            {
                self.compile_chunk(chunk)
            }
            _ => Ok(()),
        }
    }

    // The step of one token per sequence over this model's weights, with inputs of its own, which tuning and exporting take.
    // Its keys and layouts are those of the step this decoder compiles, so records tuned on it hold there.
    pub fn step_graph(&self) -> Result<DecoderStepGraph> {
        self.chunk_step_graph(0)
    }

    // The step that reads `chunk` extra tokens, as `step_graph` gives the step that reads none.
    pub fn chunk_step_graph(&self, chunk: usize) -> Result<DecoderStepGraph> {
        self.capture_step(chunk, None, Returns::Logits, &[])
    }

    // The step that reads `chunk` extra tokens and chooses each sequence's next token as `options` asks, captured on the first sequence reading `prompt`, repeated to the step's length, or zeros when it is empty.
    // Real text gives a choice with a margin, where repeated zeros can leave the top two logits close enough for rounding to swap them.
    // Besides the step's own inputs it reads `first_tokens`, `[S]` of `I64`, one where a sequence's next token is its first, and when it samples, `streams`, `[S, 2]` of `I64`, each sequence's random stream as a running batch keeps it; it returns the chosen tokens, `[S]` of `I64`, so a program of it chooses as a running batch does.
    pub fn choosing_step_graph(
        &self,
        chunk: usize,
        options: &GenerationOptions,
        prompt: &[i64],
    ) -> Result<DecoderStepGraph> {
        self.capture_step(chunk, Some(options), Returns::Tokens, prompt)
    }

    fn capture_step(
        &self,
        chunk: usize,
        choice: Option<&GenerationOptions>,
        returns: Returns,
        prompt: &[i64],
    ) -> Result<DecoderStepGraph> {
        let scoring = match (choice, returns) {
            (Some(_), Returns::Tokens) => Some(Box::new(self.capture_step(
                chunk,
                choice,
                Returns::Logits,
                prompt,
            )?)),
            _ => None,
        };
        let layer = self.model.layer();
        let data_type = self.model.state().floating_type()?;
        let caches = layer.caches(data_type, self.device, self.pages.cache_size()?)?;
        let mut pages = self.pages.clone();
        pages.reset();
        let first = if prompt.is_empty() {
            vec![0_i64; chunk + 1]
        } else {
            prompt.iter().copied().cycle().take(chunk + 1).collect()
        };
        let tokens = iter::once(first.as_slice())
            .chain(iter::repeat_n(
                &[0_i64][..],
                pages.sequences().saturating_sub(1),
            ))
            .collect::<Vec<_>>();
        let planned = pages.step(self.device, &tokens)?;
        let step = pages.commit(planned)?;
        let mut extra = vec![(
            PREVIOUS.to_owned(),
            previous_tokens(self.device, pages.sequences())?,
        )];
        if let Some(options) = choice {
            extra.push((
                FIRST_TOKENS.to_owned(),
                previous_tokens(self.device, pages.sequences())?,
            ));
            if options.sampling.is_some() {
                let sequences = to_i64(pages.sequences(), "sequences")?;
                extra.push((
                    STREAMS.to_owned(),
                    Tensor::zeroed_on(self.device, DataType::I64, Shape::create([sequences, 2])?)?,
                ));
            }
        }

        // The scoring twin reads the choosing step's inputs but returns the logits.
        let chooses = choice.filter(|_| returns == Returns::Tokens);
        let (graph, outputs) = capture_step(
            self.model.state(),
            &self.tables,
            &step,
            &caches,
            extra.clone(),
            |step, tables, caches, extra, state| {
                step_forward(layer, chooses, step, tables, caches, extra, state)
            },
        )?;
        let output = outputs
            .into_iter()
            .next()
            .ok_or_else(|| Error::missing_output("decoder step graph"))?;
        // Capturing ran the step, and tuning must compare a candidate's writes against caches no step has written.
        for (_, cache) in named_cache_inputs(&caches) {
            cache.fill_(0.0)?;
        }

        Ok(DecoderStepGraph {
            layout: pages.layout()?,
            rows: pages.sequences() + chunk,
            graph,
            inputs: step
                .named_tensors()
                .into_iter()
                .chain(named_cache_inputs(&caches))
                .chain(extra)
                .collect(),
            output,
            scoring,
        })
    }

    pub fn encode_step_graph(
        &self,
        encoder: &ModelState,
        inputs: Vec<(String, Tensor)>,
        write: impl Fn(&[Tensor], &[L::Cache]) -> Result<Vec<Tensor>>,
    ) -> Result<(Graph, HashMap<String, Tensor>)> {
        // An encode step reads its own inputs, then this decoder's caches, which it writes the encoding to.
        let own = inputs.len();
        let inputs = inputs
            .into_iter()
            .chain(named_cache_inputs(&self.caches))
            .collect::<Vec<_>>();
        let bindings = encoder
            .capture_bindings()?
            .merged(self.model.state().capture_bindings()?);
        let (graph, _) = Graph::capture_with_bindings(inputs.clone(), bindings, |tensors| {
            let (own, captured) = tensors.split_at(own);
            write(own, &caches_from_inputs(&self.caches, captured)?)
        })?;
        Ok((graph, inputs.into_iter().collect()))
    }

    // Takes the step `other` compiled, for this decoder's own caches, so a new sequence does not prepare again.
    pub fn share_compiled(&mut self, other: &Self) -> Result<()> {
        let Some((steps, options)) = &other.compiled else {
            return Err(Error::invalid_argument(
                "decoder has no compiled step to share",
            ));
        };

        if self.pages.sequences() != other.pages.sequences()
            || self.pages.capacity() != other.pages.capacity()
            || self.pages.page_size() != other.pages.page_size()
            || self.pages.table_length()? != other.pages.table_length()?
            || self.chunks != other.chunks
        {
            return Err(Error::invalid_argument(
                "decoders share a compiled step only at one size",
            ));
        }

        if self.device != other.device
            || self.model.state().snapshot().revision() != other.model.state().snapshot().revision()
        {
            return Err(Error::invalid_argument(
                "decoders share a compiled step only over the same weights on one device",
            ));
        }

        self.compiled = Some((steps.shared_with(&self.caches)?, options.clone()));
        Ok(())
    }

    // The executor of the compiled step of one token per sequence, whose report says how many specializations it needed.
    #[must_use]
    pub fn executor(&self) -> Option<&GraphExecutor> {
        self.compiled
            .as_ref()
            .and_then(|(steps, _)| steps.get(self.pages.sequences()))
    }

    // Every compiled step's executor.
    pub fn executors(&self) -> impl Iterator<Item = &GraphExecutor> {
        self.compiled
            .iter()
            .flat_map(|(steps, _)| steps.executors())
    }

    // Gives each sequence the cached keys of `parents[sequence]`, as beam search continues each row from its parent's; a sequence must be as long as its parent.
    pub fn reorder(&self, parents: &[usize]) -> Result<()> {
        let (from, to) = self.pages.parent_pages(parents)?;
        if from.is_empty() {
            return Ok(());
        }

        let count = to_i64(from.len(), "pages")?;
        let indices =
            |pages: Vec<i64>| Tensor::from_vec(self.device, Shape::create([count])?, pages);
        let (from, to) = (indices(from)?, indices(to)?);
        for cache in &self.caches {
            cache.copy_pages(&from, &to)?;
        }
        Ok(())
    }

    // Returns each block's cache, which a model may write outside a step, such as an encoder-decoder's cross-attention keys and values.
    #[must_use]
    pub fn caches(&self) -> &[L::Cache] {
        &self.caches
    }

    // Returns the most tokens each sequence holds.
    #[must_use]
    pub const fn capacity(&self) -> i64 {
        self.pages.capacity()
    }

    // Returns the model this decoder runs.
    #[must_use]
    pub const fn model(&self) -> &Model<L> {
        &self.model
    }

    // Returns the slots per cache page.
    #[must_use]
    pub const fn page_size(&self) -> i64 {
        self.pages.page_size()
    }
}

impl<L: DecoderModel> Decoder for CachedDecoder<L> {
    fn sequences(&self) -> usize {
        self.pages.sequences()
    }

    fn step(&mut self, tokens: &[&[i64]], previous: Option<&Tensor>) -> Result<Tensor> {
        self.compile_for(tokens)?;
        if let Some((steps, _)) = &mut self.compiled {
            let previous = previous.unwrap_or(&self.unfollowed).clone();
            return steps
                .run(
                    &mut self.pages,
                    self.device,
                    tokens,
                    &self.caches,
                    |_| Ok(vec![(PREVIOUS.to_owned(), previous)]),
                    |_| Ok(()),
                )?
                .pop()
                .ok_or_else(|| Error::missing_output("compiled decode step"));
        }

        // The table changes only once the step has run, so a failed step leaves it where the cache's contents are.
        let planned = self.pages.step(self.device, tokens)?;
        let step = match previous {
            Some(previous) => planned.step().follow(previous)?,
            None => planned.step().clone(),
        };
        let logits =
            self.model
                .layer()
                .forward(&step, &self.tables, &self.caches, self.model.state())?;
        self.pages.commit(planned)?;
        Ok(logits)
    }

    fn reset(&mut self) {
        self.pages.reset();
    }

    fn release(&mut self, sequence: usize, tokens: &[i64]) -> Result<()> {
        self.pages.release(sequence, tokens)
    }

    fn attach(&mut self, sequence: usize, tokens: &[i64]) -> Result<usize> {
        self.pages.attach(sequence, tokens)
    }

    fn shared_page_size(&self) -> Option<usize> {
        if !self.pages.shares_prefixes() {
            return None;
        }

        usize::try_from(self.pages.page_size()).ok()
    }

    fn free_pages(&self) -> Option<usize> {
        Some(self.pages.free_pages())
    }

    fn pages_needed(&self, sequence: usize, added: usize) -> Result<usize> {
        self.pages.pages_needed(sequence, added)
    }

    fn largest_chunk(&self) -> Option<usize> {
        let (steps, _) = self.compiled.as_ref()?;
        let sequences = self.pages.sequences();
        let compiled = steps.largest().map(|tokens| tokens - sequences);
        let rows = compiled.max(self.chunks.last().copied())?;
        // A rank that runs its own rows runs at most `⌈t / N⌉` of a sequence's `t` tokens, so a step of `N` times as many extra tokens fits the rows it compiled.
        match self.pages.context() {
            Some(split) if split.rows == ContextRows::Own => rows.checked_mul(split.rank.count),
            _ => Some(rows),
        }
    }

    fn compile_steps(&mut self) -> Result<()> {
        let sequences = self.pages.sequences();
        for chunk in self.chunks.clone() {
            if self
                .compiled
                .as_ref()
                .is_some_and(|(steps, _)| steps.get(chunk + sequences).is_none())
            {
                self.compile_chunk(chunk)?;
            }
        }
        Ok(())
    }

    fn cache_bytes(&self) -> Result<u64> {
        cache_bytes(
            self.model.layer(),
            self.model.state().floating_type()?,
            self.pages.cache_size()?,
        )
    }

    fn report(&self) -> Result<Option<String>> {
        let Some((steps, _)) = &self.compiled else {
            return Ok(None);
        };

        let reports = steps
            .executors()
            .map(GraphExecutor::report)
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(reports.join("\n")))
    }
}
