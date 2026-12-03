//! DeepSeek-V3, through a tiny random checkpoint of a dense layer and a mixture-of-experts layer, generating greedily after two prompts, the second also with its experts in host memory and in its files behind a device cache, and rounded to INT8 at load, also with its experts in host memory, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement, source::Split, task::text::text_generation::TextGenerationPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check::<TextGenerationPipeline>("story");
    // A bank of the mixture's 256 experts, each 3 KiB in F32.
    session.check_cached::<TextGenerationPipeline>("story", 256 * 3 << 10);
    session.check::<TextGenerationPipeline>("story-int8");
    // Each expert in 768 bytes of INT8 values and 192 of scales.
    session.check_placed::<TextGenerationPipeline>(
        "story-int8",
        ExpertPlacement::Host {
            cache_bytes: 256 * 960,
        },
    );
    session.check_parallel::<TextGenerationPipeline>(
        "story",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "story",
        4,
        Split::Model,
        ExpertPlacement::Device,
    );
}
