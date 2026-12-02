//! BitNet b1.58 2B in BF16, generating greedily after a count, also split by layers over 2 devices, and after a function header, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement, source::Split, task::text::text_generation::TextGenerationPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("count");
    session.check_parallel::<TextGenerationPipeline>(
        "count",
        2,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check::<TextGenerationPipeline>("code");
}
