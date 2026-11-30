//! RecurrentGemma 2B in BF16, generating greedily after a function header and after a count to one hundred, as `verify.py` generates with `transformers`' `generate`.
//! It has no exported check, which would need more than 8 GB: the exported loop's buffers beside the 5.4 GB of weights.

use singe_model::task::text::text_generation::TextGenerationPipeline;

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check::<TextGenerationPipeline>("long");
}
