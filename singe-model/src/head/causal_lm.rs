use std::{fmt::Debug, sync::Arc};

use singe::{
    distributed::{DeviceSet, RankGroup, StoreKey},
    generation::{CachedDecoder, Decoder, DecoderOptions, GenerationOptions, ParallelDecoder},
    nn::{DecoderModel, ExpertCache, Model},
};

use crate::{
    decoder_cache::cached_decoder,
    error::{Error, Result},
    head::{LoopLimits, LoopStepSet},
    model,
    source::{LoadOptions, Source},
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

type RankModel = Box<dyn CausalLm>;

#[derive(Debug)]
pub struct ParallelCausalLm {
    group: Arc<RankGroup>,
    key: StoreKey,
}

impl ParallelCausalLm {
    pub fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        let group = Arc::new(RankGroup::create(&options.devices.devices())?);
        let key = StoreKey::next();
        let source = source.clone();
        let loaded = group.run(move |store| {
            let rank = store.rank();
            let rank_model: RankModel = model::load(
                &source,
                LoadOptions {
                    device: rank.device,
                    devices: DeviceSet::empty(),
                    rank: Some(rank),
                    ..options
                },
            )?;
            store.insert(key, rank_model);
            Ok::<_, Error>(())
        });
        if let Err(error) = loaded {
            // Ranks that loaded their part before another failed free it.
            group.remove(key);
            return Err(error.into());
        }

        Ok(Self { group, key })
    }
}

impl CausalLm for ParallelCausalLm {
    fn decoder(&self, options: DecoderOptions, _compile: bool) -> Result<Box<dyn Decoder>> {
        // Collectives run only in eager steps, so every rank decodes eagerly.
        let key = self.key;
        let decoder = ParallelDecoder::create(&self.group, move |store| {
            store.get::<RankModel>(key)?.decoder(options, false)
        })?;
        Ok(Box::new(decoder))
    }

    #[cfg(feature = "cuda_13_4")]
    fn tuned_decoder(
        &self,
        options: DecoderOptions,
        _tuning: &TuneConfig,
    ) -> Result<Box<dyn Decoder>> {
        self.decoder(options, false)
    }

    fn loop_steps(
        &self,
        _limits: &LoopLimits,
        _generation: &GenerationOptions,
    ) -> Result<LoopStepSet> {
        Err(Error::unsupported(
            "an exported generation loop of a model split over ranks",
        ))
    }

    fn expert_cache(&self) -> Option<&Arc<ExpertCache>> {
        None
    }
}

impl Drop for ParallelCausalLm {
    fn drop(&mut self) {
        self.group.remove(self.key);
    }
}
