//! What an exported generation loop runs, which the generating heads give.

use std::collections::HashMap;

#[cfg(feature = "cuda_13_4")]
use singe::backend::cuda::export::ImagePreparation;
use singe::{
    Tensor,
    generation::{CachedDecoder, DecoderOptions, DecoderStepGraph, GenerationOptions},
    graph::Graph,
    nn::{DecoderModel, Model},
};

use crate::error::Result;

/// The sizes an exported generation loop fixes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopLimits {
    /// The tokens a sequence holds, prompt included.
    pub capacity: i64,
    /// The rows the prompt step reads at once, beside the one-token step.
    pub prompt_rows: usize,
    /// The sequences the loop runs at once, one per row.
    pub rows: usize,
    /// The seconds of audio an encode step reads.
    pub audio_seconds: i64,
    /// The most patches of an image an encode step reads.
    pub image_patches: i64,
    /// A fixed prompt's tokens, which the captured steps read in place of zeros, so checking a program's chosen tokens against Singe's compares choices the model makes with a margin.
    pub prompt: Vec<i64>,
}

/// A step's graph with the inputs it was captured on, which tuning and checking an export run it on.
#[derive(Debug)]
pub struct CapturedStep {
    /// The step's graph.
    pub graph: Graph,
    /// The inputs the graph was captured on, by name.
    pub inputs: HashMap<String, Tensor>,
}

/// What an exported generation loop runs: an encode step that writes a prompt's sources, the one-token step, a prompt step, and how they choose tokens.
#[derive(Debug)]
pub struct LoopStepSet {
    pub encode: Option<CapturedStep>,
    pub step: DecoderStepGraph,
    pub prompt: Option<DecoderStepGraph>,
    pub generation: GenerationOptions,
    #[cfg(feature = "cuda_13_4")]
    pub image: Option<ImagePreparation>,
}

impl LoopStepSet {
    /// Captures `decoder`'s one-token step and, with `prompt_rows`, a step that reads that many rows at once, at least two, each choosing tokens as `generation` asks, on `prompt_tokens`.
    pub fn create<L: DecoderModel>(
        decoder: &CachedDecoder<L>,
        encode: Option<CapturedStep>,
        generation: &GenerationOptions,
        prompt_rows: Option<usize>,
        prompt_tokens: &[i64],
    ) -> Result<Self> {
        let step = decoder.choosing_step_graph(0, generation, prompt_tokens)?;
        let prompt = prompt_rows
            .map(|rows| {
                decoder.choosing_step_graph(
                    rows.saturating_sub(1).max(1),
                    generation,
                    prompt_tokens,
                )
            })
            .transpose()?;
        Ok(Self {
            encode,
            step,
            prompt,
            generation: generation.clone(),
            #[cfg(feature = "cuda_13_4")]
            image: None,
        })
    }

    pub fn one_sequence<L: DecoderModel>(
        model: &Model<L>,
        limits: &LoopLimits,
        generation: &GenerationOptions,
        encode: impl FnOnce(&CachedDecoder<L>) -> Result<Option<CapturedStep>>,
    ) -> Result<Self> {
        let decoder = CachedDecoder::create(model, DecoderOptions::new(1, limits.capacity))?;
        let encode = encode(&decoder)?;
        Self::create(
            &decoder,
            encode,
            generation,
            Some(limits.prompt_rows),
            &limits.prompt,
        )
    }
}
