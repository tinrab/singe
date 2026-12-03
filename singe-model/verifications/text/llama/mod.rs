//! Llama, through SmolLM2-135M, generating greedily after two prompts, the first also split by tensors over 3 devices, by layers over 4, by context over 2 and 4, and as an exported CUDA C++ generation loop, and through its Q4_K_M GGUF file, in the compiled pipeline, split by tensors over 3 devices and by layers over 2, and exported, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement, source::Split, task::text::text_generation::TextGenerationPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        3,
        Split::Model,
        ExpertPlacement::Device,
    );
    // SmolLM2-135M's 30 layers on 4 stages are 7, 8, 8, and 7.
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        4,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Context,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        4,
        Split::Context,
        ExpertPlacement::Device,
    );
    session.check_exported("prompt");
    session.check::<TextGenerationPipeline>("story");
    session.check::<TextGenerationPipeline>("gguf-q4_k_m");
    session.check_parallel::<TextGenerationPipeline>(
        "gguf-q4_k_m",
        3,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "gguf-q4_k_m",
        2,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check_exported("gguf-q4_k_m");
}
