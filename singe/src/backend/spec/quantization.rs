use half::f16;

use crate::{
    backend::{
        registry::{GgmlFormat, PackedFormat},
        spec::{ExtentSign, dimension_product_usize},
    },
    data_type::DataType,
    error::{Error, Result},
    shape::{Shape, normalize_dim_usize},
    utility::to_usize,
};

/// How quantization scales and zero points map onto input elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationGranularity {
    /// One scale and zero point for every element.
    Tensor,
    /// One scale and zero point per position along an axis of extent `axis_size`, with `inner_size` elements after it.
    Channel { axis_size: usize, inner_size: usize },
    /// One scale and zero point per `block_size` consecutive positions along an axis, with the parameters shaped like the input with that axis divided by `block_size`.
    Block {
        axis_size: usize,
        inner_size: usize,
        block_size: usize,
    },
}

/// The parameter shape and element mapping of a quantization operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizationProblem {
    /// The shape every scale and zero point tensor must have.
    pub parameter_shape: Shape,
    /// How parameters map onto input elements.
    pub granularity: QuantizationGranularity,
}

impl QuantizationProblem {
    /// Returns the row-major index into the parameters of the input element at row-major index `linear`.
    #[must_use]
    pub const fn parameter_index(&self, linear: usize) -> usize {
        match self.granularity {
            QuantizationGranularity::Tensor => 0,
            QuantizationGranularity::Channel {
                axis_size,
                inner_size,
            } => (linear / inner_size) % axis_size,
            QuantizationGranularity::Block {
                axis_size,
                inner_size,
                block_size,
            } => {
                let outer = linear / (inner_size * axis_size);
                let position = (linear / inner_size) % axis_size;
                (outer * (axis_size / block_size) + position / block_size) * inner_size
                    + linear % inner_size
            }
        }
    }
}

/// Returns whether dequantization takes `data_type` as a scale and writes it as its output: `F16`, `BF16`, or `F32`.
#[must_use]
pub const fn is_dequantized_type(data_type: DataType) -> bool {
    matches!(data_type, DataType::F16 | DataType::Bf16 | DataType::F32)
}

/// Returns whether dequantization takes `data_type` as a zero point: any integer type, or a floating one, as formats that store a minimum per group need.
#[must_use]
pub const fn is_zero_point_type(data_type: DataType) -> bool {
    data_type.is_int() || is_dequantized_type(data_type)
}

/// Returns whether dequantization reads values of `data_type`: `I8` or `U8`, which may pack two 4-bit values per byte, or FP8, unpacked and without a zero point.
#[must_use]
pub const fn can_dequantize(data_type: DataType, packed: bool, zero_point: bool) -> bool {
    match data_type {
        DataType::I8 | DataType::U8 => true,
        DataType::F8E4M3 | DataType::F8E5M2 => !packed && !zero_point,
        _ => false,
    }
}

/// Infers the parameter shape of quantizing `input` per tensor, per channel along `axis`, or per block of `block_size` positions along `axis`.
///
/// # Errors
///
/// Returns an error if `block_size` is given without `axis`, is not positive, or does not divide the axis extent, or if `axis` is out of range.
pub fn quantization_problem(
    input: &Shape,
    axis: Option<i64>,
    block_size: Option<i64>,
) -> Result<QuantizationProblem> {
    let Some(axis) = axis else {
        if block_size.is_some() {
            return Err(Error::invalid_argument(
                "block-scaled quantization needs an axis",
            ));
        }
        return Ok(QuantizationProblem {
            parameter_shape: Shape::scalar(),
            granularity: QuantizationGranularity::Tensor,
        });
    };
    let axis = normalize_dim_usize(axis, input.rank())?;
    let dimensions = input.dimensions();
    let extent = dimensions[axis];
    let axis_size = to_usize(extent, "quantization axis extent")?;
    let inner_size = dimension_product_usize(
        "quantization inner size",
        &dimensions[axis + 1..],
        ExtentSign::NonNegative,
    )?;
    let Some(block_size) = block_size else {
        return Ok(QuantizationProblem {
            parameter_shape: Shape::create([extent])?,
            granularity: QuantizationGranularity::Channel {
                axis_size,
                inner_size,
            },
        });
    };
    if block_size <= 0 || extent % block_size != 0 {
        return Err(Error::invalid_argument(
            "quantization block size must be positive and divide the axis extent",
        ));
    }

    let mut parameter_dimensions = dimensions.to_vec();
    parameter_dimensions[axis] = extent / block_size;
    Ok(QuantizationProblem {
        parameter_shape: Shape::create(parameter_dimensions)?,
        granularity: QuantizationGranularity::Block {
            axis_size,
            inner_size,
            block_size: to_usize(block_size, "quantization block size")?,
        },
    })
}

/// Returns the shape a dequantization of an `input`-shaped tensor produces: `input` itself, or with its last axis doubled when two 4-bit values pack in each byte.
///
/// # Errors
///
/// Returns an error if a packed input has no axes.
pub fn unpacked_shape(input: &Shape, packed: Option<PackedFormat>) -> Result<Shape> {
    if packed.is_none() {
        return Ok(input.clone());
    }

    let mut dimensions = input.dimensions().to_vec();
    let last = dimensions
        .last_mut()
        .ok_or_else(|| Error::invalid_argument("packed dequantize operand rank"))?;
    *last = last
        .checked_mul(2)
        .ok_or_else(|| Error::out_of_range("packed dequantize extent"))?;
    Shape::create(dimensions)
}

/// Returns the 4-bit value in nibble `nibble`, 0 for the low one, of `byte`, an element of a `container` tensor packed as `format`.
#[must_use]
pub fn unpacked_value(byte: u8, nibble: usize, container: DataType, format: PackedFormat) -> f32 {
    let code = if nibble == 0 { byte & 0xF } else { byte >> 4 };
    match format {
        PackedFormat::Int4 if container == DataType::I8 => {
            f32::from(i8::try_from(code).unwrap_or(0) - if code >= 8 { 16 } else { 0 })
        }
        PackedFormat::Int4 => f32::from(code),
        PackedFormat::Float4E2M1 => {
            let (exponent, mantissa) = ((code >> 1) & 3, code & 1);
            let magnitude = if exponent == 0 {
                0.5 * f32::from(mantissa)
            } else {
                f32::from((2 + mantissa) << (exponent - 1)) * 0.5
            };
            if code & 8 == 0 { magnitude } else { -magnitude }
        }
    }
}

/// Returns the shape of dequantizing `input`, rows of `format`'s blocks along its last axis, into their weights.
///
/// # Errors
///
/// Returns an error if `input` has no axes or its last axis is not whole blocks.
pub fn ggml_dequantized_shape(input: &Shape, format: GgmlFormat) -> Result<Shape> {
    let mut dimensions = input.dimensions().to_vec();
    let last = dimensions
        .last_mut()
        .ok_or_else(|| Error::invalid_argument("dequantize ggml operand rank"))?;
    let bytes = i64::from(format.bytes());
    if *last % bytes != 0 {
        return Err(Error::invalid_argument(format!(
            "rows of {last} bytes are not whole blocks of {bytes}"
        )));
    }

    *last = *last / bytes * i64::from(format.values());
    Shape::create(dimensions)
}

/// Returns weight `index` of `block`, one block of `format`, as llama.cpp's `dequantize_row_*` computes it (`ggml/src/ggml-quants.c`).
#[must_use]
pub fn ggml_weight(format: GgmlFormat, block: &[u8], index: usize) -> f32 {
    let half = |at: usize| f16::from_bits(u16::from_le_bytes([block[at], block[at + 1]])).to_f32();
    let nibble = |byte: u8, high: bool| if high { byte >> 4 } else { byte & 0xF };
    // The low or high nibble of byte `index % 16` after `offset`, the high ones holding the second 16 weights.
    let small = |offset: usize| nibble(block[offset + index % 16], index >= 16);
    // The fifth bit of weight `index`, bit `index` of the 32 bits at `offset`.
    let fifth = |offset: usize| ((block[offset + index / 8] >> (index % 8)) & 1) << 4;
    match format {
        GgmlFormat::Q8_0 => f32::from(block[2 + index].cast_signed()) * half(0),
        GgmlFormat::Q4_0 => (f32::from(small(2)) - 8.0) * half(0),
        GgmlFormat::Q4_1 => f32::from(small(4)).mul_add(half(0), half(2)),
        GgmlFormat::Q5_0 => (f32::from(small(6) | fifth(2)) - 16.0) * half(0),
        GgmlFormat::Q5_1 => f32::from(small(8) | fifth(4)).mul_add(half(0), half(2)),
        GgmlFormat::Q4K | GgmlFormat::Q5K => {
            // Each 64 weights read 32 bytes, the first 32 weights from their low nibbles and the next from their high ones.
            let (chunk, within) = (index / 64, index % 64);
            let (sub, position) = (index / 32, within % 32);
            let (scale, minimum) = scale_min_k4(sub, &block[4..16]);
            let quants = if format == GgmlFormat::Q5K { 48 } else { 16 };
            let mut value = nibble(block[quants + 32 * chunk + position], within >= 32);
            if format == GgmlFormat::Q5K {
                value |= ((block[16 + position] >> sub) & 1) << 4;
            }
            (half(0) * f32::from(scale)).mul_add(f32::from(value), -(half(2) * f32::from(minimum)))
        }
        GgmlFormat::Q6K => {
            // Each 128 weights read 64 low bytes and 32 high ones; the four runs of 32 take the low and high nibbles of the two halves of the low bytes, and the bit pairs of the high bytes in turn.
            let (half_index, within) = (index / 128, index % 128);
            let (run, position) = (within / 32, within % 32);
            let low = nibble(block[64 * half_index + 32 * (run % 2) + position], run >= 2);
            let high = (block[128 + 32 * half_index + position] >> (2 * run)) & 3;
            let value = i16::from(low | high << 4) - 32;
            let scale = block[192 + index / 16].cast_signed();
            half(208) * f32::from(scale) * f32::from(value)
        }
    }
}

/// The 6-bit scale and minimum of sub-block `index` of a K-quant block's 12 packed bytes, after llama.cpp's `get_scale_min_k4`.
const fn scale_min_k4(index: usize, packed: &[u8]) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0xF) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
}
