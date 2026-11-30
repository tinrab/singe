//! Clips as models see them: frames, read from a directory of images in name order, as cases store a clip's decoded frames.
//! The `video` feature decodes frames from a video file with `ffmpeg-next`, and the `nvdec` feature adds NVDEC decoding on the GPU.
//! A model's processor samples frames and transforms each as an image.

#[cfg(feature = "video")]
mod decode;
#[cfg(feature = "nvdec")]
mod nvdec;

use std::{fs, path::Path, result::Result as StdResult};

use serde::{Deserialize, Deserializer, Serialize, de::Error as DeError};
#[cfg(not(feature = "video"))]
use singe::Device;

use crate::{
    error::{Error, Result},
    processor::image::Image,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Video {
    pub frames: Vec<Image>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoDecoder {
    #[default]
    Auto,
    Cpu,
    Nvdec,
}

impl Video {
    /// Reads every `png` and `jpg` image in `directory`, in name order, as the clip's frames.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory or one of its images cannot be read, or if it holds no image.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let mut paths = fs::read_dir(directory)
            .map_err(Error::io(directory))?
            .map(|entry| {
                entry
                    .map(|entry| entry.path())
                    .map_err(Error::io(directory))
            })
            .collect::<Result<Vec<_>>>()?;
        paths.retain(|path| {
            path.extension()
                .is_some_and(|extension| extension == "png" || extension == "jpg")
        });
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Media(format!(
                "{}: a clip without frames",
                directory.display()
            )));
        }

        Ok(Self {
            frames: paths.iter().map(Image::open).collect::<Result<_>>()?,
        })
    }

    /// Samples `count` frames from the first `count · rate`, evenly, as `transformers`' video pipeline does: `numpy.linspace(0, count · rate - 1, count)` truncated to indices.
    ///
    /// # Errors
    ///
    /// Returns an error if `count · rate` is zero or overflows, or if the clip lacks a sampled frame.
    pub fn sample(&self, count: usize, rate: usize) -> Result<Vec<&Image>> {
        let last = count
            .checked_mul(rate)
            .and_then(|span| span.checked_sub(1))
            .ok_or_else(|| {
                Error::invalid(format!("a sample of {count} frames at a rate of {rate}"))
            })?;
        (0..count)
            .map(|index| {
                let frame = if count == 1 {
                    0
                } else {
                    (index as f64 * last as f64 / (count - 1) as f64) as usize
                };
                self.frames.get(frame).ok_or_else(|| {
                    Error::Media(format!(
                        "frame {frame} of a clip of {} frames",
                        self.frames.len()
                    ))
                })
            })
            .collect()
    }

    #[must_use]
    pub fn spread(&self, count: usize) -> Vec<Image> {
        if self.frames.len() <= count {
            return self.frames.clone();
        }

        spread(self.frames.len(), count)
            .into_iter()
            .map(|index| self.frames[index].clone())
            .collect()
    }
}

#[cfg(not(feature = "video"))]
impl Video {
    pub fn decode(
        _bytes: &[u8],
        _count: usize,
        _decoder: VideoDecoder,
        _device: Device,
    ) -> Result<(Self, f64)> {
        Err(Error::unsupported(
            "video decoding in a build without the `video` feature",
        ))
    }
}

fn spread(total: usize, count: usize) -> Vec<usize> {
    if total == 0 || count == 0 {
        return Vec::new();
    }

    let last = (total - 1) as f64;
    (0..count)
        .map(|index| {
            if count == 1 {
                0
            } else {
                (index as f64 * last / (count - 1) as f64).round_ties_even() as usize
            }
        })
        .collect()
}

/// A clip in JSON is its frames, each an image as JSON carries one.
impl<'de> Deserialize<'de> for Video {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> StdResult<Self, D::Error> {
        let frames = Vec::<Image>::deserialize(deserializer)?;
        if frames.is_empty() {
            return Err(DeError::custom("a clip without frames"));
        }
        Ok(Self { frames })
    }
}
