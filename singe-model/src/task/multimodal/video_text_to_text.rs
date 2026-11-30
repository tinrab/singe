//! `video-text-to-text`: a conversation whose messages hold a clip to the text a vision-language model writes after it, as `transformers`' processors render and expand such a conversation before `generate`, here through the image-text-to-text pipeline's steps.

use crate::{
    BatchOptions,
    error::Result,
    processor::chat::Message,
    source::{LoadOptions, Source},
    task::{
        Pipeline,
        multimodal::image_text_to_text::{
            ImageTextToTextParameters, ImageTextToTextPipeline, MediaKind,
        },
        outputs::GeneratedSequence,
    },
};

#[derive(Debug)]
pub struct VideoTextToTextPipeline(ImageTextToTextPipeline);

impl VideoTextToTextPipeline {
    #[must_use]
    pub const fn inner(&self) -> &ImageTextToTextPipeline {
        &self.0
    }
}

impl Pipeline for VideoTextToTextPipeline {
    type Input = Vec<Message>;

    type Parameters = ImageTextToTextParameters;

    type Output = GeneratedSequence;

    fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        Ok(Self(ImageTextToTextPipeline::load_for(
            source,
            options,
            MediaKind::Clip,
        )?))
    }

    fn run_one(
        &self,
        messages: &Self::Input,
        parameters: &Self::Parameters,
    ) -> Result<Self::Output> {
        self.0.chat(
            messages,
            &parameters.chat_template_kwargs,
            &BatchOptions::new(parameters.max_new_tokens, parameters.compile),
        )
    }
}
