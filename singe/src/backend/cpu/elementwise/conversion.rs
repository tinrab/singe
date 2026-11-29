use num_traits::ToPrimitive;

use crate::{
    backend::{
        cpu::{
            iteration::{ElementwisePlan, typed_values},
            utility::cpu_device_mismatch,
        },
        registry::{GgmlQuantizationAttributes, PackedFormat, QuantizationAttributes},
        spec::{
            QuantizationProblem, ggml_dequantized_shape, ggml_weight, quantization_problem,
            unpacked_shape, unpacked_value,
        },
    },
    data_type::DataType,
    device::Device,
    error::{Error, Result},
    scalar::Scalar,
    shape::Shape,
    tensor::{Tensor, TensorDataType, tensor_data_type_cases},
};

/// Host copies of quantization scales and zero points with the mapping from input elements to them.
pub struct QuantizationParameters {
    problem: QuantizationProblem,
    scales: Vec<f32>,
    zero_points: Option<Vec<f64>>,
}

impl QuantizationParameters {
    /// Reads the scale and zero point tensors of quantizing a tensor of shape `shape` as `attributes` describe; scales of any floating type read as `F32`, and zero points of any integer or floating type as `F64`.
    pub fn create(
        shape: &Shape,
        scale: &Tensor,
        zero_point: Option<&Tensor>,
        attributes: QuantizationAttributes,
    ) -> Result<Self> {
        for parameter in [Some(scale), zero_point].into_iter().flatten() {
            if parameter.device() != Device::Cpu {
                return Err(cpu_device_mismatch(
                    "cpu quantization parameter",
                    parameter.device(),
                ));
            }
        }
        Ok(Self {
            problem: quantization_problem(shape, attributes.axis, attributes.block_size)?,
            scales: cast(scale, DataType::F32)?.to_vec::<f32>()?,
            zero_points: zero_point
                .map(|zero_point| cast(zero_point, DataType::F64)?.to_vec::<f64>())
                .transpose()?,
        })
    }

    /// Returns the scale and the zero point, 0 when there is none, of the input element at row-major index `linear`.
    pub fn at(&self, linear: usize) -> Result<(f32, f64)> {
        let index = self.problem.parameter_index(linear);
        let scale = *self
            .scales
            .get(index)
            .ok_or_else(|| Error::missing_input("quantization scale"))?;
        let zero_point = match &self.zero_points {
            Some(zero_points) => *zero_points
                .get(index)
                .ok_or_else(|| Error::missing_input("quantization zero point"))?,
            None => 0.0,
        };
        Ok((scale, zero_point))
    }
}

pub fn validate_quantization_scale(scale: f32) -> Result<()> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::invalid_argument("quantization scale"));
    }
    Ok(())
}

pub fn f32_to_i64_saturating(value: f32) -> i64 {
    if value.is_nan() {
        return 0;
    }
    value.to_i64().unwrap_or_else(|| {
        if value.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        }
    })
}

pub fn quantized_value(value: f32, scale: f32, zero_point: i64, min: i64, max: i64) -> i64 {
    if value.is_nan() {
        return zero_point.clamp(min, max);
    }

    let scaled = f32_to_i64_saturating((value / scale).round_ties_even());
    let quantized = scaled.saturating_add(zero_point);
    quantized.clamp(min, max)
}

/// An 8-bit value and an integer zero point subtract exactly in `F64`, as a floating zero point does to the precision the output keeps.
pub fn dequantized_value(value: i64, scale: f32, zero_point: f64) -> Result<f32> {
    let adjusted = (value.to_f64().unwrap_or_default() - zero_point)
        .to_f32()
        .ok_or_else(|| Error::out_of_range("cpu dequantize adjusted value"))?;
    Ok(adjusted * scale)
}

pub fn cast(input: &Tensor, data_type: DataType) -> Result<Tensor> {
    // A cast to the same type returns its input only when that is contiguous, as the cast's graph node promises a contiguous result.
    if input.data_type() == data_type {
        return if input.is_contiguous() {
            Ok(input.clone())
        } else {
            input.contiguous()
        };
    }

    let plan = ElementwisePlan::create(&[input])?;
    macro_rules! read_type {
        ($($ty:ty => $variant:ident = $one:expr),+ $(,)?) => {
            match input.data_type() {
                $(DataType::$variant => {
                    let input = typed_values::<$ty>(input)?;
                    plan.collect(|linear| input[plan.offset(0, linear)].into_scalar())
                },)+
                _ => return Err(Error::unsupported_data_type("cpu cast input")),
            }
        };
    }
    let values: Vec<Scalar> = tensor_data_type_cases!(read_type);
    macro_rules! write_type {
        ($($ty:ty => $variant:ident = $one:expr),+ $(,)?) => {
            match data_type {
                $(DataType::$variant => Tensor::from_vec(Device::Cpu, plan.shape(), values.into_iter().map(<$ty>::from_scalar).collect()),)+
                _ => Err(Error::unsupported_data_type("cpu cast output")),
            }
        };
    }
    tensor_data_type_cases!(write_type)
}

/// Quantizes an `F32` tensor with scales and zero points per tensor, channel, or block.
pub fn quantize(
    input: &Tensor,
    scale: &Tensor,
    zero_point: &Tensor,
    attributes: QuantizationAttributes,
) -> Result<Tensor> {
    if input.device() != Device::Cpu {
        return Err(cpu_device_mismatch("cpu quantize input", input.device()));
    }

    if input.data_type() != DataType::F32 {
        return Err(Error::unsupported_data_type("cpu quantize"));
    }

    let parameters =
        QuantizationParameters::create(input.shape(), scale, Some(zero_point), attributes)?;
    let values = input.to_vec::<f32>()?;
    let (min, max) = match attributes.data_type {
        Some(DataType::I8) => (i64::from(i8::MIN), i64::from(i8::MAX)),
        Some(DataType::U8) => (i64::from(u8::MIN), i64::from(u8::MAX)),
        _ => return Err(Error::unsupported_data_type("cpu quantize")),
    };
    let quantized = values
        .iter()
        .enumerate()
        .map(|(linear, &value)| {
            let (scale, zero_point) = parameters.at(linear)?;
            validate_quantization_scale(scale)?;
            // Quantizing takes integer zero points only, which `F64` holds exactly.
            let zero_point = zero_point.to_i64().unwrap_or_default();
            Ok(quantized_value(value, scale, zero_point, min, max))
        })
        .collect::<Result<Vec<_>>>()?;
    let shape = input.shape().clone();
    if attributes.data_type == Some(DataType::I8) {
        let values = quantized
            .into_iter()
            .map(|value| i8::try_from(value).expect("quantized i8 value is clamped to i8 range"))
            .collect::<Vec<_>>();
        Tensor::from_vec(Device::Cpu, shape, values)
    } else {
        let values = quantized
            .into_iter()
            .map(|value| u8::try_from(value).expect("quantized u8 value is clamped to u8 range"))
            .collect::<Vec<_>>();
        Tensor::from_vec(Device::Cpu, shape, values)
    }
}

/// Dequantizes an `I8`, `U8`, or FP8 tensor with scales and optional zero points per tensor, channel, or block, into the floating type the attributes name, `F32` by default.
pub fn dequantize(
    input: &Tensor,
    scale: &Tensor,
    zero_point: Option<&Tensor>,
    attributes: QuantizationAttributes,
) -> Result<Tensor> {
    if input.device() != Device::Cpu {
        return Err(cpu_device_mismatch("cpu dequantize input", input.device()));
    }

    let output = if let Some(format) = attributes.packed {
        dequantize_packed(input, scale, zero_point, attributes, format)?
    } else {
        let parameters =
            QuantizationParameters::create(input.shape(), scale, zero_point, attributes)?;
        let values = match input.data_type() {
            DataType::I8 | DataType::U8 => cast(input, DataType::I64)?
                .to_vec::<i64>()?
                .into_iter()
                .enumerate()
                .map(|(linear, value)| {
                    let (scale, zero_point) = parameters.at(linear)?;
                    dequantized_value(value, scale, zero_point)
                })
                .collect::<Result<Vec<_>>>()?,
            DataType::F8E4M3 | DataType::F8E5M2 if parameters.zero_points.is_none() => {
                cast(input, DataType::F32)?
                    .to_vec::<f32>()?
                    .into_iter()
                    .enumerate()
                    .map(|(linear, value)| Ok(value * parameters.at(linear)?.0))
                    .collect::<Result<Vec<_>>>()?
            }
            _ => return Err(Error::unsupported_data_type("cpu dequantize")),
        };
        Tensor::from_vec(Device::Cpu, input.shape().clone(), values)?
    };
    cast(&output, attributes.data_type.unwrap_or(DataType::F32))
}

/// Decodes a `U8` tensor of rows of blocks along its last axis into their weights, in the floating type the attributes name, `F32` by default.
pub fn dequantize_ggml(input: &Tensor, attributes: GgmlQuantizationAttributes) -> Result<Tensor> {
    if input.device() != Device::Cpu {
        return Err(cpu_device_mismatch(
            "cpu dequantize ggml input",
            input.device(),
        ));
    }

    let shape = ggml_dequantized_shape(input.shape(), attributes.format)?;
    let (bytes, values) = (
        usize::from(attributes.format.bytes()),
        usize::from(attributes.format.values()),
    );
    let weights = input
        .to_vec::<u8>()?
        .chunks_exact(bytes)
        .flat_map(|block| (0..values).map(|index| ggml_weight(attributes.format, block, index)))
        .collect::<Vec<_>>();
    let output = Tensor::from_vec(Device::Cpu, shape, weights)?;
    cast(&output, attributes.data_type.unwrap_or(DataType::F32))
}

/// Dequantizes an `I8` or `U8` tensor whose bytes each pack two 4-bit values along the last axis, low nibble first, into an `F32` tensor with that axis doubled.
fn dequantize_packed(
    input: &Tensor,
    scale: &Tensor,
    zero_point: Option<&Tensor>,
    attributes: QuantizationAttributes,
    format: PackedFormat,
) -> Result<Tensor> {
    let bytes = match input.data_type() {
        DataType::I8 => input
            .to_vec::<i8>()?
            .into_iter()
            .map(i8::cast_unsigned)
            .collect::<Vec<_>>(),
        DataType::U8 => input.to_vec::<u8>()?,
        _ => return Err(Error::unsupported_data_type("cpu packed dequantize")),
    };
    let shape = unpacked_shape(input.shape(), Some(format))?;
    let parameters = QuantizationParameters::create(&shape, scale, zero_point, attributes)?;
    let output = (0..shape.element_count())
        .map(|linear| {
            let (scale, zero_point) = parameters.at(linear)?;
            let value = unpacked_value(bytes[linear / 2], linear % 2, input.data_type(), format);
            Ok((value - zero_point.to_f32().unwrap_or_default()) * scale)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::from_vec(Device::Cpu, shape, output)
}
