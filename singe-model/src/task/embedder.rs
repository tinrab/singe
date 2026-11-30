use std::fmt::{Display, Formatter, Result as FmtResult};

use singe::{DataType, Device, Error as SingeError, Tensor, nn::TokenBatch};

use crate::{
    error::{Error, Result},
    processor::{audio::Audio, image::Image, video::Video},
    task::{
        AnyPipeline, audio::zero_shot_audio_classification::ZeroShotAudioClassificationPipeline,
        text::sentence_similarity::SentenceSimilarityPipeline,
        vision::zero_shot_image_classification::ZeroShotImageClassificationPipeline,
    },
};

#[derive(Debug, Clone)]
pub enum EmbeddingInput {
    Text(String),
    Tokens(Vec<i64>),
    Image(Image),
    Video(Video),
    Audio(Audio),
}

impl EmbeddingInput {
    #[must_use]
    pub const fn kind(&self) -> EmbeddingKind {
        match self {
            Self::Text(_) => EmbeddingKind::Text,
            Self::Tokens(_) => EmbeddingKind::Tokens,
            Self::Image(_) => EmbeddingKind::Image,
            Self::Video(_) => EmbeddingKind::Video,
            Self::Audio(_) => EmbeddingKind::Audio,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingKind {
    Text,
    Tokens,
    Image,
    Video,
    Audio,
}

impl Display for EmbeddingKind {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str(match self {
            Self::Text => "texts",
            Self::Tokens => "token ids",
            Self::Image => "images",
            Self::Video => "videos",
            Self::Audio => "audio",
        })
    }
}

pub const DEFAULT_VIDEO_FRAMES: usize = 16;

pub trait Embedder {
    fn kinds(&self) -> Vec<EmbeddingKind>;

    fn device(&self) -> Device;

    fn video_frames(&self) -> usize {
        DEFAULT_VIDEO_FRAMES
    }

    fn embed_texts(&self, texts: &[&str]) -> Result<Tensor>;

    fn embed_tokens(&self, batch: &TokenBatch) -> Result<Tensor>;

    fn embed_image(&self, _image: &Image) -> Result<Tensor> {
        Err(refusal(self, EmbeddingKind::Image))
    }

    fn embed_video(&self, _video: &Video) -> Result<Tensor> {
        Err(refusal(self, EmbeddingKind::Video))
    }

    fn embed_audio(&self, _audio: &Audio) -> Result<Tensor> {
        Err(refusal(self, EmbeddingKind::Audio))
    }

    fn embed(&self, inputs: &[EmbeddingInput]) -> Result<Vec<Vec<f32>>> {
        let kinds = self.kinds();
        if let Some(input) = inputs.iter().find(|input| !kinds.contains(&input.kind())) {
            return Err(refusal(self, input.kind()));
        }

        let mut vectors = vec![Vec::new(); inputs.len()];
        let (text_indices, texts): (Vec<_>, Vec<_>) = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| match input {
                EmbeddingInput::Text(text) => Some((index, text.as_str())),
                _ => None,
            })
            .unzip();
        if !texts.is_empty() {
            place(&mut vectors, &text_indices, &self.embed_texts(&texts)?)?;
        }

        let (token_indices, sequences): (Vec<_>, Vec<_>) = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| match input {
                EmbeddingInput::Tokens(tokens) => Some((index, tokens.as_slice())),
                _ => None,
            })
            .unzip();
        if sequences.iter().any(|tokens| tokens.is_empty()) {
            return Err(Error::invalid("an empty token input"));
        }

        if !sequences.is_empty() {
            let batch = TokenBatch::from_sequences(self.device(), &sequences)?;
            place(&mut vectors, &token_indices, &self.embed_tokens(&batch)?)?;
        }

        for (index, input) in inputs.iter().enumerate() {
            let vector = match input {
                EmbeddingInput::Text(_) | EmbeddingInput::Tokens(_) => continue,
                EmbeddingInput::Image(image) => self.embed_image(image)?,
                EmbeddingInput::Video(video) => self.embed_video(video)?,
                EmbeddingInput::Audio(audio) => self.embed_audio(audio)?,
            };
            place(&mut vectors, &[index], &vector)?;
        }
        Ok(vectors)
    }
}

#[must_use]
pub fn truncated(vector: Vec<f32>, dimensions: Option<usize>) -> Vec<f32> {
    match dimensions {
        Some(dimensions) if dimensions < vector.len() => {
            let kept = &vector[..dimensions];
            let length = kept.iter().map(|value| value * value).sum::<f32>().sqrt();
            kept.iter()
                .map(|value| value / length.max(f32::EPSILON))
                .collect()
        }
        _ => vector,
    }
}

fn refusal(embedder: &(impl Embedder + ?Sized), kind: EmbeddingKind) -> Error {
    let kinds = embedder
        .kinds()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Error::invalid(format!("{kind} for a model that embeds {kinds}"))
}

fn place(vectors: &mut [Vec<f32>], indices: &[usize], rows: &Tensor) -> Result<()> {
    let &[count, width] = rows.shape().dimensions() else {
        return Err(SingeError::invalid_argument("embeddings, [B, W]").into());
    };
    if usize::try_from(count).ok() != Some(indices.len()) {
        return Err(SingeError::invalid_argument("one embedding per input").into());
    }

    let width = usize::try_from(width).map_err(|_| SingeError::out_of_range("embedding width"))?;
    let values = rows.cast(DataType::F32)?.contiguous()?.to_vec::<f32>()?;
    for (&index, row) in indices.iter().zip(values.chunks(width.max(1))) {
        vectors[index] = row.to_vec();
    }
    Ok(())
}

impl dyn AnyPipeline {
    #[must_use]
    pub fn embedder(&self) -> Option<&dyn Embedder> {
        if let Some(pipeline) = self.downcast::<SentenceSimilarityPipeline>() {
            return Some(pipeline);
        }

        if let Some(pipeline) = self.downcast::<ZeroShotImageClassificationPipeline>() {
            return Some(pipeline);
        }

        if let Some(pipeline) = self.downcast::<ZeroShotAudioClassificationPipeline>() {
            return Some(pipeline);
        }
        None
    }
}
