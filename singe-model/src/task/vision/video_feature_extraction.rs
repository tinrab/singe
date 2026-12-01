//! `video-feature-extraction`: a clip to its encoder's token states, or the clip's vector, as `VJEPA2Model.get_vision_features` and Mistral Multimodal Embed's `get_video_features` give them.
//! `transformers` has no pipeline for it.

use std::sync::Arc;

use serde::Deserialize;
use singe::DataType;

use crate::{
    error::{Error, Result},
    function::forward::{External, Forward},
    head::{Boxed, PooledLayer, VideoEncoder},
    host, model,
    processor::{image::ImagePreprocessor, video::Video},
    source::{LoadOptions, Source},
    task::Pipeline,
};

#[derive(Debug)]
pub struct VideoFeatureExtractionPipeline {
    model: Forward<Boxed<dyn PooledLayer>>,
    pooled: Option<External>,
    frames: Option<usize>,
    processor: ImagePreprocessor,
    options: LoadOptions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct VideoFeatureExtractionParameters {
    /// The frames to sample evenly.
    /// When `None`, a model that reads a fixed number of frames takes that many, spread evenly over a longer clip, and other models take every frame.
    pub num_frames: Option<usize>,
    /// The multiple of `num_frames` the samples spread evenly over, 1 by default.
    pub frame_sampling_rate: usize,
    /// Whether to return the clip's pooled vector rather than each token's state.
    pub pool: bool,
}

impl Default for VideoFeatureExtractionParameters {
    fn default() -> Self {
        Self {
            num_frames: None,
            frame_sampling_rate: 1,
            pool: false,
        }
    }
}

impl Pipeline for VideoFeatureExtractionPipeline {
    type Input = Video;

    type Parameters = VideoFeatureExtractionParameters;

    /// Each token's state, or the clip's vector as one row when pooled.
    type Output = Vec<Vec<f32>>;

    fn load(source: &Source, options: LoadOptions) -> Result<Self> {
        let (model, pooled, frames) = if let Some(function) = source.function() {
            let hidden = External::create(Arc::clone(function), &["last_hidden_state"])?;
            let pooled = hidden
                .output("pooler_output")
                .is_some()
                .then(|| External::create(Arc::clone(function), &["pooler_output"]))
                .transpose()?;
            // An export without a frames axis reads the number of frames it was traced with.
            let frames = hidden
                .input("pixel_values")
                .filter(|spec| spec.axes.get(1).is_some_and(Option::is_none))
                .and_then(|spec| spec.shape.get(1))
                .and_then(|&frames| usize::try_from(frames).ok());
            (Forward::External(hidden), pooled, frames)
        } else {
            let model: VideoEncoder = model::load(source, options)?;
            (Forward::Native(model.model().clone()), None, model.frames())
        };
        Ok(Self {
            model,
            pooled,
            frames,
            processor: ImagePreprocessor::load(source)?,
            options,
        })
    }

    fn run_one(&self, video: &Self::Input, parameters: &Self::Parameters) -> Result<Self::Output> {
        let frames = match parameters.num_frames {
            Some(count) => video
                .sample(count, parameters.frame_sampling_rate)?
                .into_iter()
                .cloned()
                .collect(),
            None => self
                .frames
                .map_or_else(|| video.frames.clone(), |count| video.spread(count)),
        };
        // `[T, C, H, W]` of processed frames, as a batch of one clip.
        let pixels = self
            .processor
            .preprocess_batch(&frames, self.options.device, self.options.data_type)?
            .unsqueeze(0)?;
        let states = match (&self.model, &self.pooled, parameters.pool) {
            (Forward::Native(model), _, true) => model
                .layer()
                .pooled(&model.forward(&pixels)?, model.state())?,
            (Forward::External(_), Some(pooled), true) => pooled.single(&pixels)?,
            (Forward::External(_), None, true) => {
                return Err(Error::unsupported(
                    "pooling with a model without the output pooler_output",
                ));
            }
            (model, _, false) => model.forward(&pixels)?.squeeze(0)?,
        };

        let &[_, width] = states.shape().dimensions() else {
            return Err(Error::invalid("a video encoder's states, [N, D]"));
        };
        let width = usize::try_from(width).map_err(|_| Error::invalid("a negative width"))?;
        Ok(host::rows(
            &states.cast(DataType::F32)?.contiguous()?.to_vec::<f32>()?,
            width,
        ))
    }
}
