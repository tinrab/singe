mod transformers;

use std::iter;

use serde::{Deserialize, Serialize};
use singe::{
    Error as SingeError, Result as SingeResult, Tensor,
    generation::{GenerationOptions, generate_batch},
    nn::{
        Activation, GatedMlp, GroupedQueryAttention, Layer, Mlp, ModelState, PreNormBlock, RmsNorm,
        SourcedCausalLm,
    },
    shape::spatial::Padding,
    signal::{LogMelOptions, LogMelSpectrogram},
};

use crate::{
    BatchOptions,
    assembly::{DecoderConfig, SpeechModel, causal, grouped_decoder},
    error::{Error, Result},
    format::Loader,
    head::{HeadLoader, LoopLimits, LoopStepSet, SpeechToText, Transcription},
    model::{
        ModelEntry,
        audio::whisper::{WhisperEncoderConfig, WhisperEncoderLayers},
    },
    processor::text::TextTokenizer,
    schema::Schema,
    source::Format,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxtralConfig {
    pub encoder: WhisperEncoderConfig,
    pub projector_activation: Activation,
    pub decoder: DecoderConfig,
    pub audio_token: i64,
}

impl VoxtralConfig {
    const fn log_mel(&self) -> LogMelOptions {
        LogMelOptions::whisper(self.encoder.mels)
    }

    #[must_use]
    pub const fn chunk_samples(&self) -> i64 {
        self.encoder.frames() * self.log_mel().hop
    }
}

#[derive(Debug, Clone)]
pub struct VoxtralEncoderLayers {
    encoder: WhisperEncoderLayers,
    projector: Mlp,
    joined: i64,
}

impl VoxtralEncoderLayers {
    pub fn create(schema: &mut Schema<'_>, config: &VoxtralConfig) -> SingeResult<Self> {
        let joined = config.encoder.inner;
        let width = config.decoder.width;
        Ok(Self {
            encoder: WhisperEncoderLayers::create(schema, &config.encoder)?,
            projector: schema.scope("encoder").mlp(
                "projector",
                [joined, width, width],
                config.projector_activation,
                false,
            )?,
            joined,
        })
    }
}

impl Layer for VoxtralEncoderLayers {
    fn forward(&self, input: &Tensor, state: &ModelState) -> SingeResult<Tensor> {
        let hidden = self.encoder.forward(input, state)?;
        let &[chunks, rows, width] = hidden.shape().dimensions() else {
            return Err(SingeError::invalid_argument("Voxtral's encoder rows"));
        };
        hidden
            .reshape([chunks * rows * width / self.joined, self.joined])?
            .apply(&self.projector, state)
    }
}

pub type VoxtralDecoderLayers =
    SourcedCausalLm<PreNormBlock<GroupedQueryAttention, GatedMlp>, RmsNorm>;

pub type Voxtral = SpeechModel<VoxtralConfig, VoxtralEncoderLayers, VoxtralDecoderLayers>;

impl Voxtral {
    pub fn features(&self, samples: &Tensor) -> SingeResult<Tensor> {
        let &[length] = samples.shape().dimensions() else {
            return Err(SingeError::invalid_argument(
                "Voxtral reads one clip's samples, [samples]",
            ));
        };
        let config = self.config();
        let chunk = config.chunk_samples();
        let chunks = ((length + chunk - 1) / chunk).max(1);
        let padded = samples
            .pad(&[Padding::new(0, chunks * chunk - length)], 0.0)?;
        let options = LogMelOptions {
            samples: chunks * chunk,
            ..config.log_mel()
        };
        let encoder = self.encoder();
        let mels = config.encoder.mels;
        LogMelSpectrogram::create(options)?
            .forward(&padded, encoder.state())?
            .reshape([mels, chunks, config.encoder.frames()])?
            .permute(&[1, 0, 2])?
            .contiguous()?
            .cast(encoder.state().floating_type()?)
    }

    pub fn encode_clip(&self, samples: &Tensor) -> SingeResult<Tensor> {
        self.encoder().forward(&self.features(samples)?)
    }

    pub fn transcription_prompt(
        &self,
        tokenizer: &TextTokenizer,
        audio_tokens: i64,
        language: Option<&str>,
    ) -> Result<Vec<i64>> {
        let mut prompt = self.audio_prompt(tokenizer, audio_tokens)?;
        prompt.extend(tokenizer.encode("[/INST]", false)?);
        if let Some(language) = language {
            prompt.extend(tokenizer.encode(&format!("lang:{language}"), false)?);
        }

        prompt.extend(tokenizer.encode("[TRANSCRIBE]", false)?);
        Ok(prompt)
    }

    pub fn instruction_prompt(
        &self,
        tokenizer: &TextTokenizer,
        audio_tokens: i64,
        instruction: &str,
    ) -> Result<Vec<i64>> {
        let mut prompt = self.audio_prompt(tokenizer, audio_tokens)?;
        prompt.extend(tokenizer.encode(instruction, false)?);
        prompt.extend(tokenizer.encode("[/INST]", false)?);
        Ok(prompt)
    }

    fn audio_prompt(&self, tokenizer: &TextTokenizer, audio_tokens: i64) -> Result<Vec<i64>> {
        let audio =
            usize::try_from(audio_tokens).map_err(|_| SingeError::out_of_range("audio tokens"))?;
        let mut prompt = tokenizer.encode("<s>[INST][BEGIN_AUDIO]", false)?;
        prompt.extend(iter::repeat_n(self.config().audio_token, audio));
        Ok(prompt)
    }

    fn generate(
        &self,
        samples: &Tensor,
        prompt: impl FnOnce(i64) -> Result<Vec<i64>>,
        options: &BatchOptions,
    ) -> Result<Vec<i64>> {
        let encoded = self.encode_clip(samples)?;
        let &[rows, _] = encoded.shape().dimensions() else {
            return Err(SingeError::invalid_argument("Voxtral's encoded rows").into());
        };
        let prompt = prompt(rows)?;
        let audio = self.config().audio_token;
        let first = prompt
            .iter()
            .position(|&token| token == audio)
            .ok_or_else(|| SingeError::invalid_argument("a prompt without audio"))?;
        let first = i64::try_from(first).map_err(|_| SingeError::out_of_range("prompt"))?;
        let options = options.including_tokens_of(self.generation());
        let tokens = options.run_decoder(
            self.decoders(),
            self.decoder(),
            options.decoder_options(iter::once(prompt.len())),
            |decoder| {
                generate_batch(
                    decoder,
                    &[prompt.as_slice()],
                    &options.generation,
                    None,
                    |decoder, row, _| {
                        VoxtralDecoderLayers::write_sources(decoder.caches(), row, first, &encoded)
                    },
                    |_, token| options.emit(token),
                )
            },
        )?;
        tokens
            .into_iter()
            .next()
            .ok_or_else(|| SingeError::missing_output("generated tokens").into())
    }
}

impl SpeechToText for Voxtral {
    fn sample_rate(&self) -> i64 {
        self.config().log_mel().sample_rate
    }

    fn default_max_new_tokens(&self) -> Option<usize> {
        Some(1024)
    }

    fn loop_steps(&self, _: &LoopLimits, _: &GenerationOptions) -> Result<LoopStepSet> {
        Err(Error::unsupported("exporting Voxtral's decoding loop"))
    }

    fn respond(
        &self,
        tokenizer: &TextTokenizer,
        samples: &Tensor,
        instruction: &str,
        options: &BatchOptions,
    ) -> Result<String> {
        let tokens = self.generate(
            samples,
            |rows| self.instruction_prompt(tokenizer, rows, instruction),
            options,
        )?;
        tokenizer.decode(&tokens, true)
    }

    fn transcribe(
        &self,
        tokenizer: &TextTokenizer,
        samples: &Tensor,
        language: Option<&str>,
        options: &BatchOptions,
    ) -> Result<Transcription> {
        let tokens = self.generate(
            samples,
            |rows| self.transcription_prompt(tokenizer, rows, language),
            options,
        )?;
        Ok(Transcription {
            language: language.map(str::to_owned),
            text: tokenizer.decode(&tokens, true)?.trim().to_owned(),
        })
    }
}

pub(crate) const MODEL: ModelEntry = ModelEntry {
    name: "voxtral",
    formats: &[(Format::Transformers, &["voxtral"])],
    loaders: &[HeadLoader::SpeechToText(|loader| {
        Ok(Box::new(load(loader)?))
    })],
};

pub fn load(loader: &mut Loader<'_>) -> Result<Voxtral> {
    let config: VoxtralConfig = loader.config(transformers::config)?;
    let data_type = loader.options().data_type;
    let encoder = Schema::model(data_type, |schema| {
        VoxtralEncoderLayers::create(schema, &config)
    })?;
    let decoder = Schema::model(data_type, |schema| {
        grouped_decoder(schema, &config.decoder, causal())
            .map(|layers| SourcedCausalLm::new(layers, config.audio_token, config.decoder.width))
    })?;
    SpeechModel::load(
        loader,
        config,
        (&encoder, &transformers::encoder_rules()),
        (&decoder, &transformers::decoder_rules()),
    )
}
