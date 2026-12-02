//! GPT-2: learned positions, `LayerNorm`, and attention whose projections all have a bias.

pub(crate) mod transformers;

use serde::{Deserialize, Serialize};
use singe::{
    DataType, Device, Error as SingeError, Result as SingeResult, Tensor,
    nn::{
        Activation, AttentionInput, CacheSize, DecodeStep, DecoderModel, DecodingLayer, Embedding,
        GroupedQueryAttention, KvCache, KvCacheSpec, LayerNorm, Linear, LogitHead, Mlp, Model,
        ModelState, PreNormBlock, StageInput, StageOutput,
    },
};

use crate::{
    assembly::{GroupedAttentionSpec, causal, grouped_attention_layers, kv_caches},
    error::Result,
    format::Loader,
    head::HeadLoader,
    model::ModelEntry,
    schema::Schema,
    source::Format,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gpt2Config {
    pub vocab_size: i64,
    pub width: i64,
    pub heads: i64,
    pub layers: i64,
    /// The positions the learned position table holds.
    pub max_positions: i64,
    pub inner: i64,
    pub eps: f32,
    pub activation: Activation,
}

type Block = PreNormBlock<GroupedQueryAttention, Mlp, LayerNorm>;

fn block(schema: &mut Schema<'_>, config: &Gpt2Config) -> SingeResult<Block> {
    let (width, eps) = (config.width, config.eps);
    let attention_norm = schema.layer_norm("attention_norm", width, eps)?;
    let attention = GroupedQueryAttention::create(
        grouped_attention_layers(
            &mut schema.scope("attention"),
            &GroupedAttentionSpec::multi_head(width, config.heads, true),
        )?,
        causal(),
    )?;
    let feed_forward_norm = schema.layer_norm("feed_forward_norm", width, eps)?;
    let feed_forward = schema.mlp(
        "feed_forward",
        [width, config.inner, width],
        config.activation,
        true,
    )?;
    Ok(PreNormBlock::new(
        attention_norm,
        attention,
        feed_forward_norm,
        feed_forward,
    ))
}

/// GPT-2's layers: token and learned position embeddings, pre-norm blocks, a final norm, and a head tied to the token embeddings.
/// GPT-2 shares no assembly with the Llama family, so its layers and their `forward` are written out here.
#[derive(Debug)]
pub struct Gpt2Layers {
    input: StageInput<Gpt2Embeddings>,
    blocks: Vec<Block>,
    output: StageOutput<LogitHead<LayerNorm>>,
    cache: KvCacheSpec,
}

#[derive(Debug)]
struct Gpt2Embeddings {
    tokens: Embedding,
    positions: Embedding,
}

impl Gpt2Layers {
    /// Creates GPT-2's state: `embeddings.tokens`, `embeddings.positions`, `blocks.N`, `norm`, and `head`, which shares the token embeddings' weight.
    /// A pipeline stage creates only its range of the blocks, the embeddings if it is the first, and the norm and the head, with the token embeddings it shares, if it is the last.
    pub fn create(schema: &mut Schema<'_>, config: &Gpt2Config) -> SingeResult<Self> {
        let width = config.width;
        let received = schema.received(width);
        let sent = schema.sent(width);
        let tokens = if received.is_none() || sent.is_none() {
            Some(schema.parameter("embeddings.tokens.weight", [config.vocab_size, width])?)
        } else {
            schema.elsewhere("embeddings.tokens");
            None
        };
        let input = match (received, &tokens) {
            (Some(link), _) => {
                schema.elsewhere("embeddings.positions");
                StageInput::Received(link)
            }
            (None, Some(tokens)) => StageInput::Embedded(Gpt2Embeddings {
                tokens: Embedding::new(tokens.clone()),
                positions: Embedding::new(
                    schema
                        .parameter("embeddings.positions.weight", [config.max_positions, width])?,
                ),
            }),
            (None, None) => {
                return Err(SingeError::missing_input(
                    "the embedding table on a pipeline stage that holds it",
                ));
            }
        };
        let blocks = schema
            .stage_layers("blocks", config.layers)?
            .map(|layer| block(&mut schema.scope(format!("blocks.{layer}")), config))
            .collect::<SingeResult<Vec<_>>>()?;
        let output = match (sent, tokens) {
            (Some(link), _) => {
                schema.elsewhere("norm");
                schema.elsewhere("head");
                StageOutput::Sent(link)
            }
            (None, Some(tokens)) => StageOutput::Head(LogitHead {
                norm: schema.layer_norm("norm", width, config.eps)?,
                head: Linear::new(schema.tie("head.weight", &tokens)?, None),
            }),
            (None, None) => {
                return Err(SingeError::missing_input(
                    "the embedding table on a pipeline stage that holds it",
                ));
            }
        };
        Ok(Self {
            input,
            blocks,
            output,
            cache: KvCacheSpec {
                kv_heads: config.heads,
                head_dim: width / config.heads,
            },
        })
    }
}

impl DecoderModel for Gpt2Layers {
    type Cache = KvCache;

    /// No tables: positions are looked up in the state, so nothing depends on the capacity.
    type Tables = ();

    fn tables(&self, _: DataType, _: Device, _: i64) -> SingeResult<()> {
        Ok(())
    }

    fn caches(
        &self,
        data_type: DataType,
        device: Device,
        size: CacheSize,
    ) -> SingeResult<Vec<KvCache>> {
        kv_caches(self.blocks.len(), data_type, device, size, self.cache)
    }

    fn forward(
        &self,
        step: &DecodeStep,
        (): &(),
        caches: &[KvCache],
        state: &ModelState,
    ) -> SingeResult<Tensor> {
        let mut hidden = match &self.input {
            StageInput::Embedded(Gpt2Embeddings { tokens, positions }) => step
                .tokens()
                .apply(tokens, state)?
                .add(&step.positions().apply(positions, state)?)?,
            StageInput::Received(link) => link.receive(step)?,
        };
        for (block, cache) in self.blocks.iter().zip(caches) {
            hidden = block.decode(
                &AttentionInput {
                    hidden: &hidden,
                    step,
                    angles: None,
                    cache,
                },
                state,
            )?;
        }
        match &self.output {
            StageOutput::Head(LogitHead { norm, head }) => hidden
                .apply(norm, state)?
                .index_select(0, step.last_rows())?
                .apply(head, state),
            StageOutput::Sent(link) => {
                link.send(&hidden)?;
                Ok(hidden)
            }
        }
    }
}

pub type Gpt2 = Model<Gpt2Layers>;

pub(crate) const MODEL: ModelEntry = ModelEntry {
    name: "gpt2",
    formats: &[(Format::Transformers, &["gpt2"])],
    loaders: &[HeadLoader::CausalLm(|loader| Ok(Box::new(load(loader)?)))],
};

pub fn load(loader: &mut Loader<'_>) -> Result<Gpt2> {
    let config: Gpt2Config = loader.config(transformers::config)?;
    let options = loader.options();
    let model = Schema::staged_model(options.data_type, options.rank, |schema| {
        Gpt2Layers::create(schema, &config)
    })?;
    loader.load_whole(&model, &transformers::rules())
}
