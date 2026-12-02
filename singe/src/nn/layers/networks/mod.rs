// Whole networks composed of blocks, such as a causal language model.

mod causal_lm;
mod stage;

pub use self::{
    causal_lm::{CausalLm, CausalLmParts, Decoder, MultiTokenPrediction, SourcedCausalLm},
    stage::{LogitHead, StageInput, StageLink, StageOutput},
};
