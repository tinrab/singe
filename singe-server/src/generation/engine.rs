//! The thread a text model generates on: one decoder of `max_num_seqs` rows, and a running batch requests join between its steps.
//! Requests join in order once a row is free and the shared cache holds the part of the prompt it doesn't already have.
//! Sequences share the cache pages of prompts that start alike, where the model's caches allow it.
//! When a step needs more pages than are free, the running batch parks the newest sequences and resumes them, oldest first, once there is room.

use std::{
    collections::HashMap,
    io,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

use singe::{
    Device,
    generation::{
        Decoder, DecoderOptions, GenerationOptions, RunningBatch, SequenceOptions, TokenLogprobs,
    },
    random::Generator,
};
#[cfg(feature = "cuda_13_4")]
use singe::{
    backend::cuda::{allocator_stats, memory_info, reset_peak_memory},
    generation::PenaltySet,
    tensor::SamplingOptions,
};
#[cfg(feature = "cuda_13_4")]
use singe_model::function::generator::ProgramDecoder;
use singe_model::task::text::text_generation::TextGenerationPipeline;
use tokio::sync::{
    mpsc::{self, error::TrySendError},
    watch,
};

#[cfg(feature = "cuda_13_4")]
use crate::api::completion::MAX_LOGPROBS;
use crate::{
    error::{ApiError, ApiResult, error_chain},
    worker::{self, LoadError, LoadTurn, ModelState},
};

/// A model the engine generates with: anything that gives a decoder over rows and a capacity.
pub trait TextModel: 'static {
    /// Creates a decoder over `options`' rows and cache, compiled when `compile` is set.
    fn decoder(
        &self,
        options: DecoderOptions,
        compile: bool,
    ) -> singe_model::Result<Box<dyn Decoder>>;

    fn has_fixed_cache(&self) -> bool {
        false
    }
}

impl TextModel for TextGenerationPipeline {
    fn decoder(
        &self,
        options: DecoderOptions,
        compile: bool,
    ) -> singe_model::Result<Box<dyn Decoder>> {
        Self::decoder(self, options, compile)
    }
}

#[derive(Debug, Clone)]
pub struct ProgramModel {
    directory: PathBuf,
    device: Device,
}

impl ProgramModel {
    #[must_use]
    pub const fn new(directory: PathBuf, device: Device) -> Self {
        Self { directory, device }
    }
}

impl TextModel for ProgramModel {
    fn decoder(
        &self,
        options: DecoderOptions,
        _compile: bool,
    ) -> singe_model::Result<Box<dyn Decoder>> {
        open_generator(&self.directory, self.device, options.sequences)
    }

    fn has_fixed_cache(&self) -> bool {
        true
    }
}

#[cfg(feature = "cuda_13_4")]
fn open_generator(
    directory: &Path,
    device: Device,
    sequences: usize,
) -> singe_model::Result<Box<dyn Decoder>> {
    let decoder = ProgramDecoder::open(directory, None, device)?;
    if decoder.sequences() != sequences {
        return Err(singe_model::Error::invalid(format!(
            "a generator of {} rows, where the engine runs {sequences}",
            decoder.sequences()
        )));
    }
    Ok(Box::new(decoder))
}

#[cfg(not(feature = "cuda_13_4"))]
fn open_generator(
    _directory: &Path,
    _device: Device,
    _sequences: usize,
) -> singe_model::Result<Box<dyn Decoder>> {
    Err(singe_model::Error::unsupported(
        "serving an exported generator in a build without CUDA",
    ))
}

/// How a [`TextEngine`] runs its model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextEngineOptions {
    /// The sequences a step runs at most.
    pub max_num_seqs: usize,
    /// The most tokens a sequence holds, prompt included.
    pub max_model_len: usize,
    /// The tokens the shared cache holds across sequences, or else as many as the memory holds up to `max_num_seqs` sequences of `max_model_len`.
    pub cache_tokens: Option<usize>,
    /// The tokens in one page of the cache.
    pub page_size: usize,
    pub gpu_memory_utilization: f64,
    /// Runs compiled steps rather than eager ones.
    pub compile: bool,
    /// The requests that wait for a row at most; more are refused with 429.
    pub max_queued_requests: usize,
    /// Seeds the generator that draws a seed for each request that names none.
    pub seed: u64,
}

impl TextEngineOptions {
    const fn limits(&self) -> TextLimits {
        TextLimits {
            max_model_len: self.max_model_len,
            page_size: self.page_size,
        }
    }
}

/// What a request may ask of an engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextLimits {
    /// The most tokens a sequence holds, prompt included.
    pub max_model_len: usize,
    /// The tokens in one page of the cache.
    pub page_size: usize,
}

impl TextLimits {
    /// Returns the cache tokens a sequence of `tokens` takes at most: whole pages.
    #[must_use]
    pub const fn reservation(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.page_size) * self.page_size
    }

    /// Checks that a prompt of `prompt` tokens and `max_tokens` more fit a sequence.
    ///
    /// # Errors
    ///
    /// Returns a 400 error if they exceed `max_model_len`; the cache holds at least one sequence of `max_model_len`, so any other request runs at least alone.
    pub fn check(&self, prompt: usize, max_tokens: usize) -> ApiResult<()> {
        let total = prompt + max_tokens;
        if total > self.max_model_len {
            return Err(ApiError::invalid(format!(
                "a prompt of {prompt} tokens and {max_tokens} to generate exceed the model's {} tokens",
                self.max_model_len
            )));
        }
        Ok(())
    }
}

/// Why a sequence ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token or a stop string ended the sequence.
    Stop,
    /// The sequence reached its token limit.
    Length,
}

impl FinishReason {
    /// Returns the reason as OpenAI's `finish_reason` names it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// What the engine sends a request.
#[derive(Debug, Clone, PartialEq)]
pub enum GenerationEvent {
    /// The request joined the running batch, the first event it gets.
    Joined {
        /// The prompt tokens the cache already held, which the sequence doesn't compute.
        cached_tokens: usize,
    },
    /// A generated token, the stop token included, with its log probabilities when the request asks for them.
    Token {
        /// The token's id.
        token: i64,
        /// Its log probability and alternatives.
        logprobs: Option<TokenLogprobs>,
    },
    /// The sequence ended; no event follows.
    Finished(FinishReason),
    /// The request failed to join, or a step failed, for this reason; no event follows.
    Failed(String),
}

/// A request's events, in order; dropping it cancels the request.
#[derive(Debug)]
pub struct GenerationStream {
    events: mpsc::UnboundedReceiver<GenerationEvent>,
    _in_flight: InFlight,
}

#[derive(Debug)]
struct InFlight(Arc<AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl GenerationStream {
    /// Returns the next event, or `None` once the engine has dropped the request.
    pub async fn recv(&mut self) -> Option<GenerationEvent> {
        self.events.recv().await
    }
}

struct Submission {
    prompt: Vec<i64>,
    options: SequenceOptions,
    events: mpsc::UnboundedSender<GenerationEvent>,
}

struct Running {
    events: mpsc::UnboundedSender<GenerationEvent>,
    stop_tokens: Vec<i64>,
}

/// A handle to a text model's engine threads, one per copy of the model, which requests are submitted through.
#[derive(Clone)]
pub struct TextEngine {
    name: String,
    copies: Arc<[EngineCopy]>,
    limits: TextLimits,
}

#[derive(Clone)]
struct EngineCopy {
    submissions: mpsc::Sender<Submission>,
    state: watch::Receiver<ModelState>,
    requests: Arc<AtomicUsize>,
}

impl TextEngine {
    /// Spawns an engine thread per entry of `copies`, named `singe-{name}`, or `singe-{name}-{index}` for several, which loads a copy of the model on the entry's devices with `load` once no other model loads there, sizes its cache, then generates, on a stream of its own on the first device if it is a CUDA device.
    /// A model split over several devices sizes its cache by the device with the least room.
    /// A load that fails or panics, or a later failure that stops a copy, leaves the engine [`ModelState::Failed`].
    ///
    /// # Errors
    ///
    /// Returns an error if `copies` or one of its entries is empty, or if a thread cannot be spawned.
    pub fn spawn<M: TextModel>(
        name: &str,
        copies: Vec<Vec<Device>>,
        options: TextEngineOptions,
        load: impl Fn(&[Device]) -> Result<M, LoadError> + Send + Sync + 'static,
    ) -> io::Result<Self> {
        if copies.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a text engine of no copies",
            ));
        }

        let load = Arc::new(load);
        let count = copies.len();
        let copies = copies
            .into_iter()
            .enumerate()
            .map(|(index, devices)| {
                let thread = if count > 1 {
                    format!("singe-{name}-{index}")
                } else {
                    format!("singe-{name}")
                };
                let load = Arc::clone(&load);
                spawn_copy(thread, devices, options, move |devices| load(devices))
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            name: name.to_owned(),
            copies: Arc::from(copies),
            limits: options.limits(),
        })
    }

    /// Returns what a request may ask of the engine.
    #[must_use]
    pub const fn limits(&self) -> TextLimits {
        self.limits
    }

    /// Returns whether the engine can take requests: ready once every copy is, and failed once any copy failed.
    #[must_use]
    pub fn state(&self) -> ModelState {
        let mut state = ModelState::Ready;
        for copy in self.copies.iter() {
            match &*copy.state.borrow() {
                ModelState::Ready => {}
                ModelState::Loading => state = ModelState::Loading,
                failed @ ModelState::Failed(_) => return failed.clone(),
            }
        }
        state
    }

    /// Waits until every copy of the model has loaded, or one failed to.
    pub async fn loaded(&self) -> ModelState {
        for copy in self.copies.iter() {
            let state = worker::loaded(copy.state.clone()).await;
            if state != ModelState::Ready {
                return state;
            }
        }
        ModelState::Ready
    }

    /// Queues a request to generate after `prompt` as `options` asks, and returns its events.
    /// The request goes to the ready copy with the fewest requests in flight, and joins its running batch once a row is free and the cache has room for its prompt.
    ///
    /// # Errors
    ///
    /// Returns a 503 error while the model loads, a 400 error for an empty prompt, a token limit of zero, or a request beyond [`TextLimits`], a 429 error when `max_queued_requests` wait already, and a 500 error if the model failed to load or the engine stopped.
    pub fn submit(
        &self,
        prompt: Vec<i64>,
        options: SequenceOptions,
    ) -> ApiResult<GenerationStream> {
        let (copy, in_flight) = self.reserve()?;
        if prompt.is_empty() {
            return Err(ApiError::invalid("an empty prompt"));
        }

        if options.max_new_tokens == 0 {
            return Err(ApiError::invalid("a limit of no tokens to generate"));
        }

        self.limits.check(prompt.len(), options.max_new_tokens)?;
        let (events, receiver) = mpsc::unbounded_channel();
        let submission = Submission {
            prompt,
            options,
            events,
        };
        copy.submissions
            .try_send(submission)
            .map_err(|error| match error {
                TrySendError::Full(_) => ApiError::busy(&self.name),
                TrySendError::Closed(_) => {
                    ApiError::internal(format!("model {}'s engine stopped", self.name))
                }
            })?;
        Ok(GenerationStream {
            events: receiver,
            _in_flight: in_flight,
        })
    }

    fn reserve(&self) -> ApiResult<(&EngineCopy, InFlight)> {
        // Requests that arrive together each count themselves in before the next chooses, so they spread over the copies.
        loop {
            let least = self
                .copies
                .iter()
                .filter(|copy| *copy.state.borrow() == ModelState::Ready)
                .map(|copy| (copy, copy.requests.load(Ordering::Acquire)))
                .min_by_key(|&(_, requests)| requests);
            let Some((copy, requests)) = least else {
                for copy in self.copies.iter() {
                    worker::ready(&self.name, &copy.state)?;
                }
                return Err(ApiError::loading(&self.name));
            };
            if copy
                .requests
                .compare_exchange(requests, requests + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((copy, InFlight(Arc::clone(&copy.requests))));
            }
        }
    }
}

fn spawn_copy<M: TextModel>(
    thread: String,
    devices: Vec<Device>,
    options: TextEngineOptions,
    load: impl FnOnce(&[Device]) -> Result<M, LoadError> + Send + 'static,
) -> io::Result<EngineCopy> {
    let &device = devices.first().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "a copy of a text model on no devices",
        )
    })?;
    let (submissions, mut receiver) = mpsc::channel(options.max_queued_requests.max(1));
    let (states, state) = watch::channel(ModelState::Loading);
    thread::Builder::new().name(thread).spawn(move || {
        let _stream = match worker::own_stream(device) {
            Ok(stream) => stream,
            Err(error) => {
                states.send_replace(ModelState::Failed(error_chain(&error)));
                return;
            }
        };
        // A failure before the first step fails the load; a later one stops the engine.
        let failure = panic::catch_unwind(AssertUnwindSafe(|| {
            let turn = LoadTurn::wait(&devices);
            match load(&devices) {
                Ok(model) => run(&model, &devices, options, &mut receiver, &states, turn)
                    .err()
                    .map(|error| error_chain(&error)),
                Err(error) => Some(error_chain(&*error)),
            }
        }))
        .unwrap_or_else(|_| Some("the engine panicked".to_owned()));
        if let Some(failure) = failure {
            states.send_replace(ModelState::Failed(failure));
        }
    })?;
    Ok(EngineCopy {
        submissions,
        state,
        requests: Arc::new(AtomicUsize::new(0)),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheBudget {
    device: Device,
    loaded: usize,
    steps: usize,
    cache: usize,
}

#[cfg(feature = "cuda_13_4")]
fn cache_budget<M: TextModel>(
    model: &M,
    devices: &[Device],
    profiled: DecoderOptions,
    options: &TextEngineOptions,
) -> singe_model::Result<Option<CacheBudget>> {
    let devices = devices
        .iter()
        .copied()
        .filter(|device| device.cuda_id().is_some())
        .collect::<Vec<_>>();
    if devices.is_empty() {
        return Ok(None);
    }

    // As vLLM's profiling run: what the steps hold and what the costliest step allocates on top, the allocator's peak, plus what grows outside the allocator, such as library workspaces and instantiated graphs.
    let mut before = Vec::with_capacity(devices.len());
    for &device in &devices {
        before.push((
            memory_info(device)?,
            allocator_stats(device)?.active_bytes(),
        ));
        reset_peak_memory(device)?;
    }

    let mut decoder = model.decoder(profiled, options.compile)?;
    decoder.compile_steps()?;
    profile(decoder.as_mut(), options.max_model_len)?;
    // A model split over devices holds a cache on each, and reports the largest.
    let sequence = to_usize(decoder.cache_bytes()?, "profiled cache bytes")?;
    let mut budgets = Vec::with_capacity(devices.len());
    for (&device, (before, active)) in devices.iter().zip(before) {
        let peak = allocator_stats(device)?.peak_bytes();
        let during = memory_info(device)?;
        let held = allocator_stats(device)?.active_bytes();
        let outside = before
            .free
            .saturating_sub(during.free)
            .saturating_sub(held.saturating_sub(active));
        let steps = peak.saturating_sub(active).saturating_sub(sequence) + outside;
        let loaded = before.total - before.free;
        let limit = memory_limit(before.total, options.gpu_memory_utilization);
        budgets.push(CacheBudget {
            device,
            loaded,
            steps,
            cache: limit.saturating_sub(loaded + steps),
        });
    }

    drop(decoder);

    let Some(budget) = budgets.into_iter().min_by_key(|budget| budget.cache) else {
        return Ok(None);
    };
    let CacheBudget {
        device,
        loaded,
        steps,
        cache,
    } = budget;
    if cache < sequence {
        return Err(singe_model::Error::invalid(format!(
            "a cache for one sequence of {} tokens, which takes {} MiB, where gpu_memory_utilization {} leaves {} MiB on {device} beside the {} MiB in use after loading and the {} MiB the steps take; lower max_model_len or max_num_seqs, or raise gpu_memory_utilization",
            options.max_model_len,
            sequence >> 20,
            options.gpu_memory_utilization,
            cache >> 20,
            loaded >> 20,
            steps >> 20,
        )));
    }

    Ok(Some(budget))
}

#[cfg(feature = "cuda_13_4")]
fn memory_limit(total: usize, utilization: f64) -> usize {
    (total as f64 * utilization) as usize
}

#[cfg(not(feature = "cuda_13_4"))]
const fn cache_budget<M: TextModel>(
    _model: &M,
    _devices: &[Device],
    _profiled: DecoderOptions,
    _options: &TextEngineOptions,
) -> singe_model::Result<Option<CacheBudget>> {
    Ok(None)
}

#[cfg(feature = "cuda_13_4")]
fn check_memory(devices: &[Device], utilization: f64) -> singe_model::Result<()> {
    for &device in devices.iter().filter(|device| device.cuda_id().is_some()) {
        let memory = memory_info(device)?;
        let used = memory.total - memory.free;
        let limit = memory_limit(memory.total, utilization);
        if used > limit {
            tracing::warn!(
                %device,
                used_mib = used >> 20,
                limit_mib = limit >> 20,
                "the device holds more than gpu_memory_utilization allows",
            );
        }
    }

    Ok(())
}

#[cfg(not(feature = "cuda_13_4"))]
const fn check_memory(_devices: &[Device], _utilization: f64) -> singe_model::Result<()> {
    Ok(())
}

#[cfg(feature = "cuda_13_4")]
fn profile(decoder: &mut dyn Decoder, max_model_len: usize) -> singe_model::Result<()> {
    let defaults = GenerationOptions {
        max_new_tokens: 1,
        ..GenerationOptions::default()
    };
    let mut batch = RunningBatch::create(decoder, defaults)?;
    let options = SequenceOptions {
        max_new_tokens: 1,
        sampling: Some(
            SamplingOptions::new()
                .with_top_k(Some(50))
                .with_top_p(0.9)
                .with_min_p(0.05),
        ),
        logit_bias: vec![(0, 1.0)],
        penalties: PenaltySet {
            repetition: 1.1,
            frequency: 0.5,
            presence: 0.5,
        },
        logprobs: Some(MAX_LOGPROBS),
        ..SequenceOptions::default()
    };
    let prompt = vec![0; max_model_len - 1];
    if batch
        .join_with_options(&prompt, options, |_, _| Ok(()))?
        .is_none()
    {
        return Err(singe_model::Error::invalid(
            "a cache that cannot hold one sequence of max_model_len",
        ));
    }

    let generator = Generator::new(0);
    while !batch.is_empty() {
        batch.advance(Some(&generator))?;
        if let Some(failed) = batch.take_failures().pop() {
            return Err(failed.error.into());
        }
    }
    Ok(())
}

fn to_i64(value: usize, what: &str) -> singe_model::Result<i64> {
    Ok(i64::try_from(value).map_err(|_| singe::Error::out_of_range(what.to_owned()))?)
}

#[cfg(feature = "cuda_13_4")]
fn to_usize(value: u64, what: &str) -> singe_model::Result<usize> {
    Ok(usize::try_from(value).map_err(|_| singe::Error::out_of_range(what.to_owned()))?)
}

fn run<M: TextModel>(
    model: &M,
    devices: &[Device],
    options: TextEngineOptions,
    submissions: &mut mpsc::Receiver<Submission>,
    states: &watch::Sender<ModelState>,
    turn: LoadTurn,
) -> singe_model::Result<()> {
    let longest = options.limits().reservation(options.max_model_len);
    let decoder_options = DecoderOptions::new(
        options.max_num_seqs,
        to_i64(options.max_model_len, "max model length")?,
    )
    .with_page_size(to_i64(options.page_size, "page size")?)
    .with_shared_prefixes();
    let budget = if model.has_fixed_cache() {
        None
    } else {
        cache_budget(
            model,
            devices,
            decoder_options.with_cache_tokens(to_i64(longest, "cache tokens")?),
            &options,
        )?
    };
    let wanted = options
        .cache_tokens
        .unwrap_or(longest * options.max_num_seqs);
    let decoder_options = decoder_options.with_cache_tokens(to_i64(wanted, "cache tokens")?);
    let decoder_options = match budget {
        Some(budget) => decoder_options.with_cache_bytes(
            u64::try_from(budget.cache).map_err(|_| singe::Error::out_of_range("cache bytes"))?,
        ),
        None => decoder_options,
    };
    let mut decoder = model.decoder(decoder_options, options.compile)?;
    // Each prompt length's step compiles before the first request, which would otherwise wait for it.
    decoder.compile_steps()?;
    // Releases the blocks compiling freed, which the allocator would otherwise keep beside the cache, before the next model on the device measures what is left.
    if budget.is_some() {
        check_memory(devices, options.gpu_memory_utilization)?;
    }

    if let Some(pages) = decoder.free_pages() {
        let tokens = pages * options.page_size;
        if let Some(asked) = options.cache_tokens
            && tokens < asked
        {
            return Err(singe_model::Error::invalid(format!(
                "a cache_tokens of {asked}, where the memory under gpu_memory_utilization holds {tokens}"
            )));
        }

        tracing::info!(
            cache_tokens = tokens,
            cache_mib = decoder.cache_bytes()? >> 20,
            devices = ?devices,
            least_room = budget.map(|budget| budget.device.to_string()),
            loaded_mib = budget.map(|budget| budget.loaded >> 20),
            steps_mib = budget.map(|budget| budget.steps >> 20),
            sequences_at_max_model_len = tokens / longest,
            "sized the text cache",
        );
    }

    drop(turn);
    // The batch's own options only bound `join`, which the engine doesn't call.
    let defaults = GenerationOptions {
        max_new_tokens: 1,
        ..GenerationOptions::default()
    };
    let mut batch = RunningBatch::create(decoder.as_mut(), defaults)?;
    let generator = Generator::new(options.seed);
    states.send_replace(ModelState::Ready);

    // The request that came first and couldn't join yet; the others wait in the channel, whose capacity bounds the queue.
    let mut waiting = None::<Submission>;
    let mut running = HashMap::<usize, Running>::new();
    let mut parked = 0;
    loop {
        if running.is_empty() && waiting.is_none() {
            match submissions.blocking_recv() {
                Some(submission) => waiting = Some(submission),
                None => return Ok(()),
            }
        }

        // Requests join in the order they came, while the batch takes the first.
        while let Some(submission) = waiting.take().or_else(|| submissions.try_recv().ok()) {
            if submission.events.is_closed() {
                continue;
            }

            match batch.join_with_options(&submission.prompt, submission.options.clone(), |_, _| {
                Ok(())
            }) {
                Ok(Some(id)) => {
                    let cached_tokens = batch.cached_tokens(id).unwrap_or(0);
                    submission
                        .events
                        .send(GenerationEvent::Joined { cached_tokens })
                        .ok();
                    running.insert(
                        id,
                        Running {
                            events: submission.events,
                            stop_tokens: submission.options.stop_tokens,
                        },
                    );
                }
                Ok(None) => {
                    waiting = Some(submission);
                    break;
                }
                Err(error) => {
                    submission
                        .events
                        .send(GenerationEvent::Failed(error.to_string()))
                        .ok();
                }
            }
        }

        // A request whose receiver is gone was cancelled: its client left, or its text met a stop string.
        let cancelled = running
            .iter()
            .filter(|(_, request)| request.events.is_closed())
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        for id in cancelled {
            batch.leave(id)?;
            running.remove(&id);
        }

        if batch.is_empty() {
            continue;
        }

        let advanced = batch.advance(Some(&generator));
        if batch.parked() != parked {
            parked = batch.parked();
            tracing::info!(parked, "sequences parked until the cache has room");
        }

        match advanced {
            Ok(tokens) => {
                for token in tokens {
                    let Some(request) = running.get(&token.sequence) else {
                        continue;
                    };
                    let delivered = request
                        .events
                        .send(GenerationEvent::Token {
                            token: token.token,
                            logprobs: token.logprobs,
                        })
                        .is_ok();
                    if token.finished {
                        let reason = if request.stop_tokens.contains(&token.token) {
                            FinishReason::Stop
                        } else {
                            FinishReason::Length
                        };
                        request.events.send(GenerationEvent::Finished(reason)).ok();
                    } else if delivered {
                        continue;
                    } else {
                        batch.leave(token.sequence)?;
                    }

                    running.remove(&token.sequence);
                }
                for failed in batch.take_failures() {
                    if let Some(request) = running.remove(&failed.sequence) {
                        request
                            .events
                            .send(GenerationEvent::Failed(failed.error.to_string()))
                            .ok();
                    }
                }
            }
            Err(error) => {
                // A failed step changes nothing, so every running request fails with it and leaves; a full cache parks sequences instead of failing.
                tracing::error!("a generation step failed: {error}");
                for (id, request) in running.drain() {
                    request
                        .events
                        .send(GenerationEvent::Failed(error.to_string()))
                        .ok();
                    batch.leave(id)?;
                }
            }
        }
    }
}
