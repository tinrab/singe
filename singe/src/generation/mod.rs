// Token generation over any decoder that turns tokens into logits, and the decoder machinery a cached model shares.
// A step reads the tokens the step before chose on the device, and the host reads them while it runs, for stop checks and tokenizers.

mod batch;
mod cached;
mod choosing;
mod compiled;
mod constraint;
mod decoder;
mod parallel;
mod reading;
mod speculative;
pub mod step_inputs;

pub use self::{
    batch::{FailedSequence, GeneratedToken, RunningBatch, TokenLogprobs},
    cached::{CachedDecoder, DecoderOptions, DecoderStepGraph, PromptChunking},
    choosing::{Bias, Choice, Chosen, ChosenLogprobs, Mask, PenaltyCounts, PenaltySet, choose},
    constraint::{Constraint, ConstraintSource},
    decoder::{Decoder, GenerationOptions, SequenceOptions, generate, generate_batch},
    parallel::ParallelDecoder,
    speculative::{DraftingModel, Speculation, SpeculativeDecoder},
};
