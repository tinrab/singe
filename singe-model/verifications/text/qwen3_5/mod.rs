//! Qwen3.5, generating greedily after a prompt and about an image, after each also as an exported CUDA C++ generation loop, as `verify.py` generates with `transformers`' `generate`.

use singe_model::task::{
    multimodal::{any_to_any::AnyToAnyPipeline, image_text_to_text::ImageTextToTextPipeline},
    text::text_generation::TextGenerationPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_exported("prompt");
    session.check::<ImageTextToTextPipeline>("image");
    session.check_exported("image");
    session.check::<AnyToAnyPipeline>("any");
}
