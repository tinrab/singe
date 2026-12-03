//! Qwen3, generating greedily after a prompt, also split by tensors over 2 and 4 devices and by context over 2, and as an exported CUDA C++ generation loop, and after a chat and answering decision questions, and from FP8, 4-bit, AWQ, GPTQ and GGUF checkpoints after a prompt, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement,
    source::Split,
    task::{multimodal::decision::DecisionPipeline, text::text_generation::TextGenerationPipeline},
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        4,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Context,
        ExpertPlacement::Device,
    );
    session.check_exported("prompt");
    session.check::<TextGenerationPipeline>("chat");
    session.check::<TextGenerationPipeline>("prompt-bf16");
    session.check::<TextGenerationPipeline>("fp8");
    session.check::<TextGenerationPipeline>("fp8-bf16");
    session.check::<TextGenerationPipeline>("fp8-block-bf16");
    session.check::<TextGenerationPipeline>("w4a16");
    session.check::<TextGenerationPipeline>("w4a16-bf16");
    session.check::<TextGenerationPipeline>("w4a16-asymmetric-bf16");
    session.check::<TextGenerationPipeline>("gguf-q8_0");
    session.check::<TextGenerationPipeline>("gguf-q4_k_m");
    session.check::<TextGenerationPipeline>("gguf-q4_k_m-bf16");
    session.check::<TextGenerationPipeline>("awq");
    session.check::<TextGenerationPipeline>("awq-bf16");
    session.check::<TextGenerationPipeline>("gptq");
    session.check::<TextGenerationPipeline>("gptq-bf16");
    session.check::<DecisionPipeline>("decision");
}
