//! `text-to-3d`: a prompt and a seed to a colored mesh, as `diffusers`' `ShapEPipeline` generates one: the prompt's CLIP embedding, normed and scaled, conditions the prior's denoising of a latent under the snapshot's scheduler, Heun's in Shap-E's, with classifier-free guidance against a zero embedding, and the renderer meshes the latent.

use singe::{DataType, Error as SingeError, nn::TokenBatch};

use crate::{
    error::Result,
    head::{Mesh, TextEncoder},
    processor::text::TextTokenizer,
    source::{LoadOptions, Source},
    task::{
        Pipeline,
        diffusion::{ShapEParameters, prompt_tokens},
        inputs::SeededPrompt,
    },
};
#[cfg(feature = "model_shap_e")]
use crate::{model::multimodal::clip::load_text_with_projection, task::diffusion::ShapE};

#[cfg(feature = "model_shap_e")]
#[derive(Debug)]
pub struct TextTo3dPipeline {
    shap_e: ShapE,
    text_encoder: TextEncoder,
    tokenizer: TextTokenizer,
}

#[cfg(feature = "model_shap_e")]
impl Pipeline for TextTo3dPipeline {
    type Input = SeededPrompt;

    type Parameters = ShapEParameters;

    type Output = Mesh;

    fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        Ok(Self {
            shap_e: ShapE::load(source, options)?,
            text_encoder: load_text_with_projection(&source.component("text_encoder")?, options)?,
            tokenizer: TextTokenizer::load(&source.subdirectory("tokenizer"))?,
        })
    }

    fn run_one(&self, input: &Self::Input, parameters: &Self::Parameters) -> Result<Self::Output> {
        // The end-of-text state, which causal attention leaves the padding after it unread, so the tokens go unpadded.
        let tokens = prompt_tokens(&self.tokenizer, &input.prompt)?;
        let batch = TokenBatch::from_sequences(self.shap_e.options().device, &[&tokens])?;
        let embedding = self
            .text_encoder
            .forward_group(&batch)?
            .cast(DataType::F32)?;
        let &[_, width] = embedding.shape().dimensions() else {
            return Err(SingeError::invalid_argument("text embeddings, [1, D]").into());
        };
        let norm = embedding.mul(&embedding)?.sum(&[1], true)?.sqrt()?;
        let scale = (width as f64).sqrt();
        let condition = embedding.div(&norm)?.mul_scalar(scale)?;
        self.shap_e.generate(&condition, input.seed, parameters)
    }
}

#[cfg(not(feature = "model_shap_e"))]
crate::task::pipeline_without!(
    TextTo3dPipeline(SeededPrompt, ShapEParameters, Mesh),
    "model_shap_e"
);
