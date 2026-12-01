//! The thread a text model generates on: one decoder of `max_num_seqs` rows, and a running batch requests join between its steps.
//! Requests join in order once a row is free and the shared cache holds the part of the prompt it doesn't already have.
//! Sequences share the cache pages of prompts that start alike, where the model's caches allow it.
//! When a step needs more pages than are free, the running batch parks the newest sequences and resumes them, oldest first, once there is room.

use std::{
    collections::HashMap,
    io,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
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

/// A handle to a text model's engine thread, which requests are submitted through.
#[derive(Clone)]
pub struct TextEngine {
    name: String,
    submissions: mpsc::Sender<Submission>,
    state: watch::Receiver<ModelState>,
    limits: TextLimits,
}

impl TextEngine {
    /// Spawns the engine's thread, named `singe-{name}`, which loads its model on `device` with `load` once no other model loads there, sizes its cache, then generates, on a stream of its own on a CUDA device.
    /// A load that fails or panics, or a later failure that stops the engine, leaves it [`ModelState::Failed`].
    ///
    /// # Errors
    ///
    /// Returns an error if the thread cannot be spawned.
    pub fn spawn<M: TextModel>(
        name: &str,
        device: Device,
        options: TextEngineOptions,
        load: impl FnOnce() -> Result<M, LoadError> + Send + 'static,
    ) -> io::Result<Self> {
        let (submissions, mut receiver) = mpsc::channel(options.max_queued_requests.max(1));
        let (states, state) = watch::channel(ModelState::Loading);
        thread::Builder::new()
            .name(format!("singe-{name}"))
            .spawn(move || {
                let _stream = match worker::own_stream(device) {
                    Ok(stream) => stream,
                    Err(error) => {
                        states.send_replace(ModelState::Failed(error_chain(&error)));
                        return;
                    }
                };
                // A failure before the first step fails the load; a later one stops the engine.
                let failure = panic::catch_unwind(AssertUnwindSafe(|| {
                    let turn = LoadTurn::wait(device);
                    match load() {
                        Ok(model) => run(&model, device, options, &mut receiver, &states, turn)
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
        Ok(Self {
            name: name.to_owned(),
            submissions,
            state,
            limits: options.limits(),
        })
    }

    /// Returns what a request may ask of the engine.
    #[must_use]
    pub const fn limits(&self) -> TextLimits {
        self.limits
    }

    /// Returns whether the engine can take requests.
    #[must_use]
    pub fn state(&self) -> ModelState {
        self.state.borrow().clone()
    }

    /// Waits until the model has loaded or failed to.
    pub async fn loaded(&self) -> ModelState {
        worker::loaded(self.state.clone()).await
    }

    /// Queues a request to generate after `prompt` as `options` asks, and returns its events.
    /// The request joins the running batch once a row is free and the cache has room for its prompt.
    ///
    /// # Errors
    ///
    /// Returns a 503 error while the model loads, a 400 error for an empty prompt, a token limit of zero, or a request beyond [`TextLimits`], a 429 error when `max_queued_requests` wait already, and a 500 error if the model failed to load or the engine stopped.
    pub fn submit(
        &self,
        prompt: Vec<i64>,
        options: SequenceOptions,
    ) -> ApiResult<GenerationStream> {
        worker::ready(&self.name, &self.state)?;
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
        self.submissions
            .try_send(submission)
            .map_err(|error| match error {
                TrySendError::Full(_) => ApiError::busy(&self.name),
                TrySendError::Closed(_) => {
                    ApiError::internal(format!("model {}'s engine stopped", self.name))
                }
            })?;
        Ok(GenerationStream { events: receiver })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheBudget {
    limit: usize,
    loaded: usize,
    steps: usize,
    cache: usize,
}

#[cfg(feature = "cuda_13_4")]
fn cache_budget<M: TextModel>(
    model: &M,
    device: Device,
    profiled: DecoderOptions,
    options: &TextEngineOptions,
) -> singe_model::Result<Option<CacheBudget>> {
    if device.cuda_id().is_none() {
        return Ok(None);
    }

    // As vLLM's profiling run: what the steps hold and what the costliest step allocates on top, the allocator's peak, plus what grows outside the allocator, such as library workspaces and instantiated graphs.
    let before = memory_info(device)?;
    let active = allocator_stats(device)?.active_bytes();
    reset_peak_memory(device)?;
    let mut decoder = model.decoder(profiled, options.compile)?;
    decoder.compile_steps()?;
    profile(decoder.as_mut(), options.max_model_len)?;
    let peak = allocator_stats(device)?.peak_bytes();
    let during = memory_info(device)?;
    let held = allocator_stats(device)?.active_bytes();
    let sequence = to_usize(decoder.cache_bytes()?, "profiled cache bytes")?;
    drop(decoder);

    let outside = before
        .free
        .saturating_sub(during.free)
        .saturating_sub(held.saturating_sub(active));
    let steps = peak.saturating_sub(active).saturating_sub(sequence) + outside;
    let loaded = before.total - before.free;
    let limit = (before.total as f64 * options.gpu_memory_utilization) as usize;
    let cache = limit.saturating_sub(loaded + steps);
    if cache < sequence {
        return Err(singe_model::Error::invalid(format!(
            "a cache for one sequence of {} tokens, which takes {} MiB, where gpu_memory_utilization {} leaves {} MiB beside the {} MiB in use after loading and the {} MiB the steps take; lower max_model_len or max_num_seqs, or raise gpu_memory_utilization",
            options.max_model_len,
            sequence >> 20,
            options.gpu_memory_utilization,
            cache >> 20,
            loaded >> 20,
            steps >> 20,
        )));
    }

    Ok(Some(CacheBudget {
        limit,
        loaded,
        steps,
        cache,
    }))
}

#[cfg(not(feature = "cuda_13_4"))]
const fn cache_budget<M: TextModel>(
    _model: &M,
    _device: Device,
    _profiled: DecoderOptions,
    _options: &TextEngineOptions,
) -> singe_model::Result<Option<CacheBudget>> {
    Ok(None)
}

#[cfg(feature = "cuda_13_4")]
fn check_memory(device: Device, limit: usize) -> singe_model::Result<()> {
    let memory = memory_info(device)?;
    let used = memory.total - memory.free;
    if used > limit {
        tracing::warn!(
            used_mib = used >> 20,
            limit_mib = limit >> 20,
            "the device holds more than gpu_memory_utilization allows",
        );
    }

    Ok(())
}

#[cfg(not(feature = "cuda_13_4"))]
const fn check_memory(_device: Device, _limit: usize) -> singe_model::Result<()> {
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
    device: Device,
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
            device,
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
    if let Some(budget) = budget {
        check_memory(device, budget.limit)?;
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
