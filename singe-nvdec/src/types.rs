//! Codecs, chroma and surface formats, sequence formats, and decoder capabilities.

use std::sync::Arc;

use singe_core::impl_enum_display;
use singe_cuda::context::Context as CudaContext;
use singe_nvdec_sys as sys;

use crate::{
    error::{Error, Result, try_ffi},
    utility::{checked_add, checked_mul, to_u32, to_usize},
};

singe_core::native_enum! {
    /// Compression format of a video elementary stream.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    #[repr(u32)]
    #[non_exhaustive]
    pub enum Codec: sys::cudaVideoCodec {
        /// MPEG-1 video.
        Mpeg1 = cudaVideoCodec_MPEG1,
        /// MPEG-2 video.
        Mpeg2 = cudaVideoCodec_MPEG2,
        /// MPEG-4 Part 2 video.
        Mpeg4 = cudaVideoCodec_MPEG4,
        /// VC-1.
        Vc1 = cudaVideoCodec_VC1,
        /// H.264, also called AVC.
        H264 = cudaVideoCodec_H264,
        /// Motion JPEG.
        Jpeg = cudaVideoCodec_JPEG,
        /// H.264 Scalable Video Coding.
        H264Svc = cudaVideoCodec_H264_SVC,
        /// H.264 Multiview Video Coding.
        H264Mvc = cudaVideoCodec_H264_MVC,
        /// HEVC, also called H.265.
        Hevc = cudaVideoCodec_HEVC,
        /// VP8.
        Vp8 = cudaVideoCodec_VP8,
        /// VP9.
        Vp9 = cudaVideoCodec_VP9,
        /// AV1.
        Av1 = cudaVideoCodec_AV1,
        /// Uncompressed planar 4:2:0, Y then U then V.
        Yuv420 = cudaVideoCodec_YUV420,
        /// Uncompressed planar 4:2:0, Y then V then U.
        Yv12 = cudaVideoCodec_YV12,
        /// Uncompressed semi-planar 4:2:0, Y then interleaved U and V.
        Nv12 = cudaVideoCodec_NV12,
        /// Uncompressed packed 4:2:2 in Y, U, Y, V order.
        Yuyv = cudaVideoCodec_YUYV,
        /// Uncompressed packed 4:2:2 in U, Y, V, Y order.
        Uyvy = cudaVideoCodec_UYVY,
    }
}

impl_enum_display!(Codec, {
    Self::Mpeg1 => "cudaVideoCodec_MPEG1",
    Self::Mpeg2 => "cudaVideoCodec_MPEG2",
    Self::Mpeg4 => "cudaVideoCodec_MPEG4",
    Self::Vc1 => "cudaVideoCodec_VC1",
    Self::H264 => "cudaVideoCodec_H264",
    Self::Jpeg => "cudaVideoCodec_JPEG",
    Self::H264Svc => "cudaVideoCodec_H264_SVC",
    Self::H264Mvc => "cudaVideoCodec_H264_MVC",
    Self::Hevc => "cudaVideoCodec_HEVC",
    Self::Vp8 => "cudaVideoCodec_VP8",
    Self::Vp9 => "cudaVideoCodec_VP9",
    Self::Av1 => "cudaVideoCodec_AV1",
    Self::Yuv420 => "cudaVideoCodec_YUV420",
    Self::Yv12 => "cudaVideoCodec_YV12",
    Self::Nv12 => "cudaVideoCodec_NV12",
    Self::Yuyv => "cudaVideoCodec_YUYV",
    Self::Uyvy => "cudaVideoCodec_UYVY",
});

singe_core::native_enum! {
    /// Chroma subsampling of a video.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    #[repr(u32)]
    #[non_exhaustive]
    pub enum ChromaFormat: sys::cudaVideoChromaFormat {
        /// Luma only.
        Monochrome = cudaVideoChromaFormat_Monochrome,
        /// Chroma at half the luma's width and height.
        Yuv420 = cudaVideoChromaFormat_420,
        /// Chroma at half the luma's width and its full height.
        Yuv422 = cudaVideoChromaFormat_422,
        /// Chroma at the luma's full size.
        Yuv444 = cudaVideoChromaFormat_444,
    }
}

impl_enum_display!(ChromaFormat, {
    Self::Monochrome => "cudaVideoChromaFormat_Monochrome",
    Self::Yuv420 => "cudaVideoChromaFormat_420",
    Self::Yuv422 => "cudaVideoChromaFormat_422",
    Self::Yuv444 => "cudaVideoChromaFormat_444",
});

singe_core::native_enum! {
    /// Layout of a decoded picture's surface.
    ///
    /// The 16-bit formats hold 10-bit and 12-bit samples in each little-endian word's high bits, with the low bits zero.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    #[repr(u32)]
    #[non_exhaustive]
    pub enum SurfaceFormat: sys::cudaVideoSurfaceFormat {
        /// 8-bit semi-planar 4:2:0: the luma plane, then a plane of interleaved U and V samples at half its width and height.
        Nv12 = cudaVideoSurfaceFormat_NV12,
        /// 16-bit semi-planar 4:2:0, laid out as [`Nv12`](Self::Nv12).
        P016 = cudaVideoSurfaceFormat_P016,
        /// 8-bit planar 4:4:4: the Y, U, and V planes at full size.
        Yuv444 = cudaVideoSurfaceFormat_YUV444,
        /// 16-bit planar 4:4:4, laid out as [`Yuv444`](Self::Yuv444).
        Yuv444_16Bit = cudaVideoSurfaceFormat_YUV444_16Bit,
    }
}

impl_enum_display!(SurfaceFormat, {
    Self::Nv12 => "cudaVideoSurfaceFormat_NV12",
    Self::P016 => "cudaVideoSurfaceFormat_P016",
    Self::Yuv444 => "cudaVideoSurfaceFormat_YUV444",
    Self::Yuv444_16Bit => "cudaVideoSurfaceFormat_YUV444_16Bit",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plane {
    pub(crate) first_row: usize,
    pub(crate) rows: usize,
    pub(crate) row_bytes: usize,
}

impl SurfaceFormat {
    const ALL: &[Self] = &[Self::Nv12, Self::P016, Self::Yuv444, Self::Yuv444_16Bit];

    /// Returns the bytes each sample takes: 1 for the 8-bit formats and 2 for the 16-bit ones.
    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 | Self::Yuv444 => 1,
            Self::P016 | Self::Yuv444_16Bit => 2,
        }
    }

    pub(crate) fn planes(self, width: u32, height: u32) -> Result<Vec<Plane>> {
        let width = to_usize(width, "width")?;
        let height = to_usize(height, "height")?;
        let sample = self.bytes_per_sample();
        // Each plane starts a whole number of surface rows, the height rounded up to even, after the previous one's start.
        let surface_rows = checked_add(height, height % 2, "surface height")?;
        let row_bytes = checked_mul(width, sample, "row bytes")?;
        match self {
            Self::Nv12 | Self::P016 => Ok(vec![
                Plane {
                    first_row: 0,
                    rows: height,
                    row_bytes,
                },
                Plane {
                    first_row: surface_rows,
                    rows: height.div_ceil(2),
                    row_bytes: checked_mul(width.div_ceil(2), 2 * sample, "chroma row bytes")?,
                },
            ]),
            Self::Yuv444 | Self::Yuv444_16Bit => (0..3)
                .map(|plane| {
                    Ok(Plane {
                        first_row: checked_mul(plane, surface_rows, "plane offset")?,
                        rows: height,
                        row_bytes,
                    })
                })
                .collect(),
        }
    }
}

/// The region of the coded picture that is meant for display, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayArea {
    /// Left edge.
    pub left: u32,
    /// Top edge.
    pub top: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

/// The format of a video sequence, as the parser reads it from the stream's sequence header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SequenceFormat {
    /// Compression format.
    pub codec: Codec,
    /// Chroma subsampling.
    pub chroma_format: ChromaFormat,
    /// Bits per luma sample.
    pub bit_depth: u8,
    /// Bits per chroma sample.
    pub chroma_bit_depth: u8,
    /// Width of the coded picture, which can exceed the displayed width.
    pub coded_width: u32,
    /// Height of the coded picture, which can exceed the displayed height.
    pub coded_height: u32,
    /// The displayed region of the coded picture.
    pub display: DisplayArea,
    /// Frames per second as a numerator and denominator, or zeros when the stream does not say.
    pub frame_rate: (u32, u32),
    /// Whether every picture is a progressive frame rather than interlaced fields.
    pub is_progressive: bool,
    /// Color primaries, as ITU-T H.273 numbers them.
    pub color_primaries: u8,
    /// Transfer characteristics, as ITU-T H.273 numbers them.
    pub transfer_characteristics: u8,
    /// Matrix coefficients that convert between YUV and RGB, as ITU-T H.273 numbers them: 1 for BT.709, 5 or 6 for BT.601, 9 for BT.2020.
    pub matrix_coefficients: u8,
    /// Whether samples span the full range rather than the limited range of 16 to 235 for 8-bit luma.
    pub is_full_range: bool,
    /// Fewest decode surfaces the stream needs.
    pub min_decode_surfaces: u8,
}

impl SequenceFormat {
    pub(crate) fn from_raw(raw: &sys::CUVIDEOFORMAT) -> Result<Self> {
        let area = raw.display_area;
        let edge = |value: i32, name: &'static str| to_u32(value, name);
        let size = |from: i32, to: i32, name: &'static str| {
            to.checked_sub(from)
                .ok_or_else(|| Error::out_of_range(name))
                .and_then(|size| to_u32(size, name))
        };
        let bit_depth = |minus8: u8, name: &'static str| {
            minus8
                .checked_add(8)
                .ok_or_else(|| Error::out_of_range(name))
        };
        let signal = raw.video_signal_description;
        Ok(Self {
            codec: raw.codec.try_into()?,
            chroma_format: raw.chroma_format.try_into()?,
            bit_depth: bit_depth(raw.bit_depth_luma_minus8, "luma bit depth")?,
            chroma_bit_depth: bit_depth(raw.bit_depth_chroma_minus8, "chroma bit depth")?,
            coded_width: raw.coded_width,
            coded_height: raw.coded_height,
            display: DisplayArea {
                left: edge(area.left, "display left")?,
                top: edge(area.top, "display top")?,
                width: size(area.left, area.right, "display width")?,
                height: size(area.top, area.bottom, "display height")?,
            },
            frame_rate: (raw.frame_rate.numerator, raw.frame_rate.denominator),
            is_progressive: raw.progressive_sequence != 0,
            color_primaries: signal.color_primaries,
            transfer_characteristics: signal.transfer_characteristics,
            matrix_coefficients: signal.matrix_coefficients,
            is_full_range: signal.video_full_range_flag() != 0,
            min_decode_surfaces: raw.min_num_decode_surfaces,
        })
    }

    /// Returns the surface format pictures of this sequence decode to.
    ///
    /// Monochrome and 4:2:0 video decode to [`Nv12`](SurfaceFormat::Nv12), or [`P016`](SurfaceFormat::P016) above 8 bits.
    /// Video in 4:4:4 decodes to [`Yuv444`](SurfaceFormat::Yuv444), or [`Yuv444_16Bit`](SurfaceFormat::Yuv444_16Bit) above 8 bits.
    ///
    /// # Errors
    ///
    /// Returns an error if the chroma format is 4:2:2, which NVDEC 12.1 has no surface format for.
    pub fn surface_format(&self) -> Result<SurfaceFormat> {
        let is_wide = self.bit_depth > 8;
        match self.chroma_format {
            ChromaFormat::Monochrome | ChromaFormat::Yuv420 if is_wide => Ok(SurfaceFormat::P016),
            ChromaFormat::Monochrome | ChromaFormat::Yuv420 => Ok(SurfaceFormat::Nv12),
            ChromaFormat::Yuv444 if is_wide => Ok(SurfaceFormat::Yuv444_16Bit),
            ChromaFormat::Yuv444 => Ok(SurfaceFormat::Yuv444),
            ChromaFormat::Yuv422 => Err(Error::unsupported(
                "4:2:2 chroma, which has no nvdec surface format",
            )),
        }
    }
}

/// What the GPU's NVDEC engines decode for one codec, chroma format, and bit depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderCaps {
    /// Whether the GPU decodes the combination at all.
    pub is_supported: bool,
    /// Number of NVDEC engines on the GPU.
    pub decoder_count: u8,
    /// Surface formats decoded pictures can take.
    pub output_formats: Vec<SurfaceFormat>,
    /// Smallest coded width.
    pub min_width: u32,
    /// Smallest coded height.
    pub min_height: u32,
    /// Largest coded width.
    pub max_width: u32,
    /// Largest coded height.
    pub max_height: u32,
    /// Largest picture area, in 16 × 16 macroblocks.
    pub max_macroblock_count: u32,
}

impl DecoderCaps {
    /// Returns what the GPU of `context` decodes for `codec` at `chroma_format` and `bit_depth`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bit_depth` is below 8, the CUDA context cannot be bound, or NVDEC fails the query.
    pub fn query(
        context: &Arc<CudaContext>,
        codec: Codec,
        chroma_format: ChromaFormat,
        bit_depth: u8,
    ) -> Result<Self> {
        let bit_depth_minus8 = bit_depth
            .checked_sub(8)
            .ok_or_else(|| Error::out_of_range("bit depth"))?;
        context.bind()?;
        let mut caps = sys::CUVIDDECODECAPS {
            eCodecType: codec.into(),
            eChromaFormat: chroma_format.into(),
            nBitDepthMinus8: u32::from(bit_depth_minus8),
            ..Default::default()
        };
        // SAFETY: `caps` is a local the call reads its codec, chroma format, and bit depth from and writes its answer into, and the context is current.
        unsafe {
            try_ffi!(sys::cuvidGetDecoderCaps(&raw mut caps))?;
        }

        let output_formats = SurfaceFormat::ALL
            .iter()
            .copied()
            .filter(|&format| {
                caps.nOutputFormatMask & (1 << sys::cudaVideoSurfaceFormat::from(format).0) != 0
            })
            .collect();
        Ok(Self {
            is_supported: caps.bIsSupported != 0,
            decoder_count: caps.nNumNVDECs,
            output_formats,
            min_width: u32::from(caps.nMinWidth),
            min_height: u32::from(caps.nMinHeight),
            max_width: caps.nMaxWidth,
            max_height: caps.nMaxHeight,
            max_macroblock_count: caps.nMaxMBCount,
        })
    }

    /// Returns whether the GPU decodes pictures of `width` × `height` coded pixels.
    #[must_use]
    pub fn is_size_supported(&self, width: u32, height: u32) -> bool {
        let macroblocks = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
        self.is_supported
            && (self.min_width..=self.max_width).contains(&width)
            && (self.min_height..=self.max_height).contains(&height)
            && macroblocks <= u64::from(self.max_macroblock_count)
    }
}
