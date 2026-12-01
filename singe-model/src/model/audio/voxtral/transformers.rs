use serde::Deserialize;
use serde_json::Value;
use singe::nn::Activation;

use crate::{
    assembly::llama_rules,
    error::{Error, Result},
    format::{
        RuleSet,
        transformers::{DecoderDefaults, DecoderFields, activation_field},
    },
    model::audio::{
        voxtral::VoxtralConfig,
        whisper::{WhisperEncoderConfig, transformers as whisper},
    },
    source::Source,
};

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Fields {
    audio_config: AudioFields,
    text_config: DecoderFields,
    audio_token_id: i64,
    #[serde(deserialize_with = "activation_field")]
    projector_hidden_act: Activation,
    #[serde(default)]
    quantization_config: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct AudioFields {
    num_mel_bins: i64,
    hidden_size: i64,
    num_hidden_layers: i64,
    num_attention_heads: i64,
    intermediate_size: i64,
    max_source_positions: i64,
    #[serde(deserialize_with = "activation_field")]
    activation_function: Activation,
    #[serde(default)]
    scale_embedding: bool,
}

pub(crate) fn config(source: &Source) -> Result<VoxtralConfig> {
    let fields: Fields = source.json("config.json")?;
    let audio = &fields.audio_config;
    if audio.scale_embedding {
        return Err(Error::unsupported("scaled audio embeddings"));
    }

    // The projector joins whole rows of the encoder into each audio token.
    if audio.intermediate_size % audio.hidden_size != 0
        || (audio.max_source_positions * audio.hidden_size) % audio.intermediate_size != 0
    {
        return Err(Error::unsupported(
            "a Voxtral projector that does not join whole encoder rows",
        ));
    }

    let mut text = fields.text_config;
    text.refuse_sliding_layers()?;
    // A quantized checkpoint records its scheme beside the model's configs, not in the text config.
    if text.quantization_config.is_none() {
        text.quantization_config = fields.quantization_config;
    }

    Ok(VoxtralConfig {
        encoder: WhisperEncoderConfig {
            mels: audio.num_mel_bins,
            width: audio.hidden_size,
            layers: audio.num_hidden_layers,
            heads: audio.num_attention_heads,
            inner: audio.intermediate_size,
            positions: audio.max_source_positions,
            activation: audio.activation_function,
            f32_positions: true,
        },
        projector_activation: fields.projector_hidden_act,
        decoder: text.config(DecoderDefaults {
            tied: false,
            head_dim: None,
        })?,
        audio_token: fields.audio_token_id,
    })
}

pub(crate) fn encoder_rules() -> RuleSet {
    whisper::encoder_rules("audio_tower").rename_each(
        "multi_modal_projector",
        "encoder.projector",
        &[("linear_1", "up"), ("linear_2", "down")],
    )
}

pub(crate) fn decoder_rules() -> RuleSet {
    llama_rules("language_model.model").rename("language_model.lm_head", "head")
}
