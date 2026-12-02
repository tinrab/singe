//! Mamba, through mamba-130m, generating greedily after two prompts, the first also split by layers over 2 and 4 devices, and as an exported CUDA C++ generation loop, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement, source::Split, task::text::text_generation::TextGenerationPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        4,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check_exported("prompt");
    session.check::<TextGenerationPipeline>("story");
}
