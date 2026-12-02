//! Llama, through SmolLM2-135M, generating greedily after two prompts, the first also as an exported CUDA C++ generation loop, and through its Q4_K_M GGUF file, in the compiled pipeline and exported, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{ExpertPlacement, task::text::text_generation::TextGenerationPipeline};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_parallel::<TextGenerationPipeline>("prompt", 3, ExpertPlacement::Device);
    session.check_exported("prompt");
    session.check::<TextGenerationPipeline>("story");
    session.check::<TextGenerationPipeline>("gguf-q4_k_m");
    session.check_exported("gguf-q4_k_m");
}
