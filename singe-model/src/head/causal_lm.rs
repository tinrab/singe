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

    fn fitted(&self, options: DecoderOptions) -> Result<DecoderOptions>;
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

    fn fitted(&self, options: DecoderOptions) -> Result<DecoderOptions> {
        Ok(options.fitted(self)?)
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
    fn decoder(&self, options: DecoderOptions, compile: bool) -> Result<Box<dyn Decoder>> {
        let options = self.fitted(options)?;
        // A compiled step on the emulator's virtual GPUs posts each collective from its stream, which can queue on the real GPU behind a stream of another rank waiting at that collective, while an eager step posts it from the host.
        let compile = compile && !self.group.is_virtual();
        let key = self.key;
        let decoder = ParallelDecoder::create(&self.group, move |store| {
            store.get::<RankModel>(key)?.decoder(options, compile)
        })?;
        Ok(Box::new(decoder))
    }

    #[cfg(feature = "cuda_13_4")]
    fn tuned_decoder(
        &self,
        options: DecoderOptions,
        _tuning: &TuneConfig,
    ) -> Result<Box<dyn Decoder>> {
        // Tuning measures each rank's candidates on its own, and a measured step that calls a collective would wait for ranks measuring something else, so the ranks compile untuned.
        self.decoder(options, true)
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

    fn fitted(&self, options: DecoderOptions) -> Result<DecoderOptions> {
        let key = self.key;
        let fitted = self
            .group
            .run(move |store| store.get::<RankModel>(key)?.fitted(options))?;
        // Each rank's decoder schedules its own cache pages, so every rank takes the fewest cache tokens any rank's caches fit, and shares prefixes only if every rank can.
        Ok(DecoderOptions {
            cache_tokens: fitted.iter().filter_map(|fitted| fitted.cache_tokens).min(),
            shared_prefixes: fitted.iter().all(|fitted| fitted.shared_prefixes),
            ..options
        })
    }
}

impl Drop for ParallelCausalLm {
    fn drop(&mut self) {
        self.group.remove(self.key);
    }
}
