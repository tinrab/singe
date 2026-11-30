use crate::{
    error::{Error, Result},
    generation::{ConstraintSource, PenaltySet, RunningBatch},
    random::Generator,
    tensor::{SamplingOptions, Tensor},
};

// A decoder that keeps its own cache between steps.
pub trait Decoder {
    // Returns how many sequences each step takes.
    fn sequences(&self) -> usize;

    // Extends each sequence with its `tokens`, and returns the logits of each sequence's last token, `[S, V]`.
    //
    // An empty slice holds a finished sequence, which then costs no capacity, and whose row of logits means nothing.
    // A negative token stands for the one `previous`, `[S]` of `I64`, holds for its sequence, as the step before chose it on the device.
    // At least one sequence must have tokens, and a step that fails changes nothing.
    fn step(&mut self, tokens: &[&[i64]], previous: Option<&Tensor>) -> Result<Tensor>;

    // Forgets every sequence, so the next step starts at position zero.
    fn reset(&mut self);

    // Forgets one sequence and frees what it holds, so its row can start another while the others run.
    // `tokens` are the sequence's tokens from the start, as far as the host knows them, which a decoder that shares prefixes indexes its full pages by.
    fn release(&mut self, sequence: usize, tokens: &[i64]) -> Result<()>;

    // Gives a sequence that holds nothing yet the cached pages that start `tokens`, short of its last token, and returns how many tokens they hold, which its first step then skips.
    fn attach(&mut self, _sequence: usize, _tokens: &[i64]) -> Result<usize> {
        Ok(0)
    }

    // Returns the slots per cache page when sequences share the pages of prompts that start alike, or `None` when they don't.
    fn shared_page_size(&self) -> Option<usize> {
        None
    }

    // Returns the cache pages a step can still take, or `None` when the decoder doesn't count them.
    fn free_pages(&self) -> Option<usize> {
        None
    }

    // Returns how many more cache pages `sequence` takes to hold `added` more tokens.
    fn pages_needed(&self, _sequence: usize, _added: usize) -> Result<usize> {
        Ok(0)
    }

    // The most extra tokens a step may read, past one token per row, or `None` when a step takes whatever it is given, and a whole prompt reads in one step.
    fn largest_chunk(&self) -> Option<usize> {
        None
    }

    // Summarizes what a compiled decoder prepared, if it did.
    fn report(&self) -> Result<Option<String>> {
        Ok(None)
    }

    // Compiles now every step a compiled decoder would compile on first use, so no prompt waits for one.
    fn compile_steps(&mut self) -> Result<()> {
        Ok(())
    }

    fn cache_bytes(&self) -> Result<u64> {
        Ok(0)
    }
}

// A boxed decoder decodes as the one it holds, so a holder of decoders resets any of them alike.
impl<D: Decoder + ?Sized> Decoder for Box<D> {
    fn sequences(&self) -> usize {
        (**self).sequences()
    }

    fn step(&mut self, tokens: &[&[i64]], previous: Option<&Tensor>) -> Result<Tensor> {
        (**self).step(tokens, previous)
    }

    fn reset(&mut self) {
        (**self).reset();
    }

    fn release(&mut self, sequence: usize, tokens: &[i64]) -> Result<()> {
        (**self).release(sequence, tokens)
    }

    fn attach(&mut self, sequence: usize, tokens: &[i64]) -> Result<usize> {
        (**self).attach(sequence, tokens)
    }

    fn shared_page_size(&self) -> Option<usize> {
        (**self).shared_page_size()
    }

    fn free_pages(&self) -> Option<usize> {
        (**self).free_pages()
    }

    fn pages_needed(&self, sequence: usize, added: usize) -> Result<usize> {
        (**self).pages_needed(sequence, added)
    }

    fn largest_chunk(&self) -> Option<usize> {
        (**self).largest_chunk()
    }

    fn report(&self) -> Result<Option<String>> {
        (**self).report()
    }

    fn compile_steps(&mut self) -> Result<()> {
        (**self).compile_steps()
    }

    fn cache_bytes(&self) -> Result<u64> {
        (**self).cache_bytes()
    }
}

// What to generate and when to stop.
#[derive(Debug, Clone, Default)]
pub struct GenerationOptions {
    // The most tokens to generate for each sequence.
    pub max_new_tokens: usize,
    // Tokens that end a sequence, and are returned as its last token.
    pub stop_tokens: Vec<i64>,
    // How to choose each token, or the most likely one for `None`.
    pub sampling: Option<SamplingOptions>,
    // Tokens never chosen, as Whisper's generation config lists in `suppress_tokens`.
    pub suppressed_tokens: Vec<i64>,
    // Tokens not chosen as a sequence's first, as Whisper's `begin_suppress_tokens`.
    pub first_suppressed_tokens: Vec<i64>,
    pub penalties: PenaltySet,
}

impl GenerationOptions {
    #[must_use]
    pub fn sequence(&self) -> SequenceOptions {
        SequenceOptions {
            max_new_tokens: self.max_new_tokens,
            stop_tokens: self.stop_tokens.clone(),
            sampling: self.sampling,
            penalties: self.penalties,
            ..SequenceOptions::default()
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SequenceOptions {
    pub max_new_tokens: usize,
    pub stop_tokens: Vec<i64>,
    pub sampling: Option<SamplingOptions>,
    pub seed: Option<u64>,
    pub logit_bias: Vec<(i64, f32)>,
    pub min_tokens: usize,
    pub penalties: PenaltySet,
    pub logprobs: Option<usize>,
    pub constraint: Option<ConstraintSource>,
}

impl SequenceOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_new_tokens == 0 {
            return Err(Error::invalid_argument(
                "a running batch generates at least one token per sequence",
            ));
        }

        self.penalties.validate()?;
        if self.logit_bias.iter().any(|(_, bias)| bias.is_nan()) {
            return Err(Error::invalid_argument("a logit bias is not a number"));
        }
        Ok(())
    }
}

// Generates tokens after `prompt`, calling `on_token` with each as it is chosen, and returns them.
pub fn generate(
    decoder: &mut (impl Decoder + ?Sized),
    prompt: &[i64],
    options: &GenerationOptions,
    generator: Option<&Generator>,
    mut on_token: impl FnMut(i64) -> Result<()>,
) -> Result<Vec<i64>> {
    let mut sequences = generate_batch(
        decoder,
        &[prompt],
        options,
        generator,
        |_, _, _| Ok(()),
        |_, token| on_token(token),
    )?;
    sequences
        .pop()
        .ok_or_else(|| Error::missing_output("generated sequence"))
}

// Generates tokens after each of `prompts`, which may differ in length, calling `on_token` with a sequence's index and each token as it is chosen, and returns each sequence's tokens.
//
// Prompts beyond the decoder's rows wait, and each takes the first row a finished sequence frees, before the next step.
// `prepare` runs with the decoder, the row a prompt takes, and the prompt's index before it joins, as an encoder-decoder writes the row's sources there.
pub fn generate_batch<D: Decoder + ?Sized>(
    decoder: &mut D,
    prompts: &[&[i64]],
    options: &GenerationOptions,
    generator: Option<&Generator>,
    mut prepare: impl FnMut(&D, usize, usize) -> Result<()>,
    mut on_token: impl FnMut(usize, i64) -> Result<()>,
) -> Result<Vec<Vec<i64>>> {
    if prompts.is_empty() || prompts.iter().any(|prompt| prompt.is_empty()) {
        return Err(Error::invalid_argument("generation prompt is empty"));
    }

    let mut tokens = vec![Vec::new(); prompts.len()];
    if options.max_new_tokens == 0 {
        decoder.reset();
        return Ok(tokens);
    }

    let mut batch = RunningBatch::create(decoder, options.clone())?;
    let mut next = 0;
    loop {
        while let Some(prompt) = prompts.get(next) {
            if batch
                .join_with(prompt, |decoder, row| prepare(decoder, row, next))?
                .is_none()
            {
                break;
            }

            next += 1;
        }

        if batch.is_empty() {
            break;
        }

        for generated in batch.advance(generator)? {
            tokens[generated.sequence].push(generated.token);
            on_token(generated.sequence, generated.token)?;
        }
    }
    Ok(tokens)
}
