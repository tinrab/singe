//! GPT-2 generating greedily after two prompts, the first also split by layers over 2 and 3 devices, and after one with a repetition penalty, as `verify.py` generates with `transformers`' `generate`.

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
        3,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check::<TextGenerationPipeline>("story");
    session.check::<TextGenerationPipeline>("repetition");
}
