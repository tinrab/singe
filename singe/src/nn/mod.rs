//! Inference layers over checked operations, run on tensors and recorded by capture.
//! Models pair a layer with immutable named state; layers retain keys rather than independently replaceable tensors.

pub mod checkpoint;
mod decode;
mod encode;
mod experts;
mod layers;
mod model;
mod state;

pub(crate) use self::state::joined_rows;
pub use self::{
    checkpoint::{
        Checkpoint, CheckpointOptions, Derivation, FileTensor, LoadPlan, StatePiece, TensorSource,
    },
    decode::{
        CacheSize, ContextRows, ContextSplit, ContextStep, DecodeCache, DecodeStep, DecoderModel,
        DecodingLayer, EncoderDecoderCache, EncoderDecoderCacheSpec, HybridCache, HybridCacheSpec,
        InputGroup, KvCache, KvCacheSpec, LatentKvCache, LatentKvCacheSpec, PACKED_ORDER,
        PageLayout, PageTable, PlannedStep, PositionCache, SourceCache, SourceCacheSpec,
        SourcedCache, SourcedCacheSpec, StateCache, StateCacheSpec, TensorGroup,
        caches_from_inputs, context_tokens, named_cache_inputs,
    },
    encode::{Placement, TokenBatch},
    experts::{ExpertCache, ExpertCacheStatistics, ExpertFiles, ExpertSource},
    layers::*,
    model::{Layer, Model, ModelProgram, Sequential},
    state::{ModelState, StateBuilder, StateKey, StateScope, StateSlice},
};

#[cfg(test)]
mod tests;
