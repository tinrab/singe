use std::{fmt::Debug, sync::Arc};

use singe::{
    generation::{CachedDecoder, Decoder, DecoderOptions, GenerationOptions},
    nn::{DecoderModel, ExpertCache, Model},
};

use crate::{
    decoder_cache::cached_decoder,
    error::Result,
    head::{LoopLimits, LoopStepSet},
};
#[cfg(feature = "cuda_13_4")]
use crate::{decoder_cache::tuned_decoder, tune::TuneConfig};

/// A model that generates text a token at a time.
pub trait CausalLm: Debug {
    /// Returns a decoder over the model, compiled if `compile` is true.
    fn decoder(&self, options: DecoderOptions, compile: bool) -> Result<Box<dyn Decoder>>;

    /// Returns a compiled decoder over the model whose steps run the records `tuning` names, or those tuning each step measures.
    #[cfg(feature = "cuda_13_4")]
    fn tuned_decoder(
        &self,
        options: DecoderOptions,
        tuning: &TuneConfig,
    ) -> Result<Box<dyn Decoder>>;

    /// Returns the steps an exported generation loop runs within `limits`, each choosing tokens as `generation` asks.
    fn loop_steps(
        &self,
        limits: &LoopLimits,
        generation: &GenerationOptions,
    ) -> Result<LoopStepSet>;

    fn expert_cache(&self) -> Option<&Arc<ExpertCache>>;
}

impl<L: DecoderModel> CausalLm for Model<L> {
    fn decoder(&self, options: DecoderOptions, compile: bool) -> Result<Box<dyn Decoder>> {
        // A model whose experts are cached reads its routing back each step, which only eager decoding can.
        let compile = compile && self.expert_cache().is_none();
        Ok(Box::new(cached_decoder(self, options, compile)?))
    }

    #[cfg(feature = "cuda_13_4")]
    fn tuned_decoder(
        &self,
        options: DecoderOptions,
        tuning: &TuneConfig,
    ) -> Result<Box<dyn Decoder>> {
        if self.expert_cache().is_some() {
            return self.decoder(options, false);
        }

        Ok(Box::new(tuned_decoder(self, options, tuning)?))
    }

    fn loop_steps(
        &self,
        limits: &LoopLimits,
        generation: &GenerationOptions,
    ) -> Result<LoopStepSet> {
        let decoder =
            CachedDecoder::create(self, DecoderOptions::new(limits.rows, limits.capacity))?;
        LoopStepSet::create(
            &decoder,
            None,
            generation,
            Some(limits.prompt_rows),
            &limits.prompt,
        )
    }

    fn expert_cache(&self) -> Option<&Arc<ExpertCache>> {
        self.state().expert_cache()
    }
}
