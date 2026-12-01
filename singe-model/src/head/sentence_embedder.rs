use std::{path::Path, sync::Arc};

use serde::Deserialize;
use singe::{
    DataType, Error as SingeError, Result as SingeResult, Tensor,
    nn::{Layer, Model, ModelState, Pooling, PoolingInput, PoolingMode, TokenBatch},
};

use crate::{
    error::{Error, Result},
    function::forward::{External, Forward},
    head::{Boxed, TextEncoder},
    model,
    source::{LoadOptions, Source},
};

/// A text encoder and the pooling that turns its hidden states into each sentence's vector, `[B, W]`.
/// Without pooling, the encoder gives those vectors itself.
#[derive(Debug)]
pub struct SentenceLayers {
    encoder: Boxed<dyn Layer<TokenBatch>>,
    pooling: Option<Pooling>,
}

impl SentenceLayers {
    #[must_use]
    pub const fn has_pooling(&self) -> bool {
        self.pooling.is_some()
    }

    /// Returns each token's hidden state, `[B, T, W]`, and each sentence's vector pooled from them, `[B, W]`.
    /// An encoder that pools itself gives its vectors for both.
    ///
    /// # Errors
    ///
    /// Returns an error if running the encoder or the pooling fails, or if an encoder without pooling does not give one vector per sentence.
    pub fn embeddings(&self, input: &TokenBatch, state: &ModelState) -> SingeResult<[Tensor; 2]> {
        let hidden = self.encoder.forward(input, state)?;
        let Some(pooling) = &self.pooling else {
            if hidden.shape().dimensions().len() != 2 {
                return Err(SingeError::invalid_argument(
                    "a text encoder without pooling whose output is one vector per text",
                ));
            }
            return Ok([hidden.clone(), hidden]);
        };
        let pooled = pooling.forward(
            &PoolingInput {
                hidden: &hidden,
                mask: &input.mask()?,
            },
            state,
        )?;
        Ok([hidden, pooled])
    }
}

impl Layer<TokenBatch> for SentenceLayers {
    fn forward(&self, input: &TokenBatch, state: &ModelState) -> SingeResult<Tensor> {
        let [_, pooled] = self.embeddings(input, state)?;
        Ok(pooled)
    }
}

#[derive(Debug)]
pub struct SentenceEmbedder {
    model: Forward<SentenceLayers>,
}

impl SentenceEmbedder {
    pub fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        if let Some(function) = source.function() {
            return Ok(Self {
                model: Forward::External(External::create(
                    Arc::clone(function),
                    &["sentence_embedding"],
                )?),
            });
        }

        let pooling = pooling(source)?;
        let encoder: TextEncoder = model::load(source, options)?;
        let layers = SentenceLayers {
            encoder: Boxed::<dyn Layer<TokenBatch>>(Box::new(EncoderLayer(encoder.clone()))),
            pooling,
        };
        Ok(Self {
            model: Forward::Native(Model::new(layers, encoder.state().clone())),
        })
    }

    pub fn get_model(&self) -> Result<&Model<SentenceLayers>> {
        self.model.get_native()
    }

    pub fn embed(&self, batch: &TokenBatch) -> Result<Tensor> {
        Ok(self.model.forward_group(batch)?.cast(DataType::F32)?)
    }
}

/// A loaded encoder used as a layer, whose state is the embedder's own.
#[derive(Debug)]
struct EncoderLayer(TextEncoder);

impl Layer<TokenBatch> for EncoderLayer {
    fn forward(&self, input: &TokenBatch, state: &ModelState) -> SingeResult<Tensor> {
        self.0.layer().forward(input, state)
    }
}

/// One entry of a `sentence-transformers` snapshot's `modules.json`.
#[derive(Debug, Deserialize)]
struct Module {
    path: String,
    #[serde(rename = "type")]
    kind: String,
}

/// The mode flags of a `sentence-transformers` `Pooling` module's `config.json`, of which [`pooling`] accepts exactly one set.
#[derive(Debug, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "sentence-transformers stores each pooling mode as its own flag"
)]
struct PoolingConfig {
    #[serde(default)]
    pooling_mode_cls_token: bool,
    #[serde(default)]
    pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pooling_mode_max_tokens: bool,
    #[serde(default)]
    pooling_mode_mean_sqrt_len_tokens: bool,
    #[serde(default)]
    pooling_mode_weightedmean_tokens: bool,
    #[serde(default)]
    pooling_mode_lasttoken: bool,
}

const TRANSFORMER: &str = "sentence_transformers.models.Transformer";
const POOLING: &str = "sentence_transformers.models.Pooling";
const NORMALIZE: &str = "sentence_transformers.models.Normalize";

/// Reads the pooling `modules.json` describes: a transformer first, then one pooling mode, then an optional normalization.
/// A snapshot without the file holds a model that pools itself, so it gets no pooling.
fn pooling(source: &Source) -> Result<Option<Pooling>> {
    let Some(modules) = source.optional_json::<Vec<Module>>("modules.json")? else {
        return Ok(None);
    };
    let Some((first, rest)) = modules.split_first() else {
        return Err(Error::unsupported(
            "sentence-transformers modules without a transformer",
        ));
    };
    if first.kind != TRANSFORMER {
        return Err(Error::unsupported(
            "sentence-transformers modules without a transformer",
        ));
    }

    let mut mode = None;
    let mut normalize = false;
    for module in rest {
        match module.kind.as_str() {
            POOLING if mode.is_none() => {
                let config: PoolingConfig =
                    source.json(Path::new(&module.path).join("config.json"))?;
                let modes = [
                    (config.pooling_mode_cls_token, PoolingMode::Cls),
                    (config.pooling_mode_mean_tokens, PoolingMode::Mean),
                    (config.pooling_mode_max_tokens, PoolingMode::Max),
                    (
                        config.pooling_mode_mean_sqrt_len_tokens,
                        PoolingMode::MeanSqrtLength,
                    ),
                    (config.pooling_mode_lasttoken, PoolingMode::LastToken),
                ]
                .into_iter()
                .filter_map(|(set, mode)| set.then_some(mode))
                .collect::<Vec<_>>();
                let ([chosen], false) = (modes.as_slice(), config.pooling_mode_weightedmean_tokens)
                else {
                    return Err(Error::unsupported(
                        "pooling other than one of the plain modes",
                    ));
                };
                mode = Some(*chosen);
            }
            NORMALIZE if mode.is_some() && !normalize => normalize = true,
            other => {
                return Err(Error::unsupported(format!(
                    "sentence-transformers module {other} outside transformer, pooling, normalize"
                )));
            }
        }
    }

    let mode =
        mode.ok_or_else(|| Error::unsupported("sentence-transformers modules without pooling"))?;
    Ok(Some(Pooling::new(mode, normalize)))
}
