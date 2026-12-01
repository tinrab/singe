//! `zero-shot-image-classification`: an image and candidate labels to each label's score, best first: the softmax of the image's scaled cosines with each label's hypothesis, as `transformers`' pipeline scores them with a CLIP-style model, or each one's sigmoid with `SigLIP`'s bias added.

use std::sync::Arc;

use serde::Deserialize;
use singe::{Device, Tensor, nn::TokenBatch};

use crate::{
    error::Result,
    function::forward::External,
    head::{ContrastiveEncoder, ContrastiveScorer, ScoreFunction},
    model,
    processor::{
        image::{Image, ImagePreprocessor},
        text::TextTokenizer,
        video::Video,
    },
    source::{LoadOptions, Source},
    task::{
        Pipeline,
        embedder::{self, Embedder, EmbeddingKind},
        hypotheses,
        inputs::ZeroShotImageInput,
        ranking::{LabelScore, ranked},
    },
};

#[derive(Debug)]
pub struct ZeroShotImageClassificationPipeline {
    model: ContrastiveScorer,
    processor: ImagePreprocessor,
    tokenizer: TextTokenizer,
    options: LoadOptions,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct ZeroShotImageClassificationParameters {
    /// The hypothesis a label goes in, in place of its `{}`; `This is a photo of {}.` by default.
    pub hypothesis_template: String,
}

impl Default for ZeroShotImageClassificationParameters {
    fn default() -> Self {
        Self {
            hypothesis_template: "This is a photo of {}.".to_owned(),
        }
    }
}

impl Pipeline for ZeroShotImageClassificationPipeline {
    type Input = ZeroShotImageInput;

    type Parameters = ZeroShotImageClassificationParameters;

    type Output = Vec<LabelScore>;

    fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        let model = match source.function() {
            // An exported file does not say how to score its logits, so the model type picks the sigmoid, as `transformers`' pipeline picks it.
            Some(function) => ContrastiveScorer::External {
                model: External::create(Arc::clone(function), &["logits_per_image"])?,
                scores: if source.kind().contains("siglip") {
                    ScoreFunction::Sigmoid
                } else {
                    ScoreFunction::Softmax
                },
            },
            None => ContrastiveScorer::Native(Box::new(model::load(source, options)?)),
        };
        Ok(Self {
            model,
            processor: ImagePreprocessor::load(source)?,
            tokenizer: TextTokenizer::load(source)?,
            options,
        })
    }

    fn run_one(&self, input: &Self::Input, parameters: &Self::Parameters) -> Result<Self::Output> {
        let LoadOptions {
            device, data_type, ..
        } = self.options;
        let hypotheses = hypotheses(&parameters.hypothesis_template, &input.candidate_labels)?;
        let texts = hypotheses.iter().map(String::as_str).collect::<Vec<_>>();
        let tokens = self.tokenizer.encode_batch(&texts, None, device)?;
        let pixels = self.processor.preprocess(&input.image, device, data_type)?;
        let logits = self.model.logits(&pixels, &tokens)?;
        Ok(ranked(
            &logits[0],
            &input.candidate_labels,
            self.model.score_function(),
            usize::MAX,
        ))
    }
}

impl Embedder for ZeroShotImageClassificationPipeline {
    fn kinds(&self) -> Vec<EmbeddingKind> {
        let Ok(model) = self.model.get_native() else {
            return Vec::new();
        };
        let mut kinds = vec![
            EmbeddingKind::Text,
            EmbeddingKind::Tokens,
            EmbeddingKind::Image,
        ];
        if model.has_videos() {
            kinds.push(EmbeddingKind::Video);
        }
        kinds
    }

    fn device(&self) -> Device {
        self.options.device
    }

    fn video_frames(&self) -> usize {
        self.model
            .get_native()
            .ok()
            .and_then(ContrastiveEncoder::video_frames)
            .unwrap_or(embedder::DEFAULT_VIDEO_FRAMES)
    }

    fn embed_texts(&self, texts: &[&str]) -> Result<Tensor> {
        let tokens = self
            .tokenizer
            .encode_batch(texts, None, self.options.device)?;
        self.model.get_native()?.text_vectors(&tokens)
    }

    fn embed_tokens(&self, batch: &TokenBatch) -> Result<Tensor> {
        self.model.get_native()?.text_vectors(batch)
    }

    fn embed_image(&self, image: &Image) -> Result<Tensor> {
        let pixels =
            self.processor
                .preprocess(image, self.options.device, self.options.data_type)?;
        self.model.get_native()?.input_vectors(&pixels)
    }

    fn embed_video(&self, video: &Video) -> Result<Tensor> {
        let clip = self
            .processor
            .preprocess_batch(
                &video.spread(self.video_frames()),
                self.options.device,
                self.options.data_type,
            )?
            .unsqueeze(0)?;
        self.model.get_native()?.video_vectors(&clip)
    }
}
