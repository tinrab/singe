//! Quantization and dequantization with per-tensor, per-channel, or per-block scales and zero points.

use singe_codegen::{
    ir::{AxisKind, BinaryOp, ElementType, Expr, Literal, NodeId, UnaryOp},
    schedule::element_schedule,
};

use crate::{
    backend::{
        kernel_lowering::{
            STATUS_INVALID_QUANTIZATION_SCALE,
            domain::{DomainKernel, LoweredKernel},
            element_type,
        },
        registry::{Operation, PackedFormat, QuantizationAttributes},
        spec::{
            QuantizationGranularity, can_dequantize, is_dequantized_type, is_zero_point_type,
            quantization_problem, unpacked_shape,
        },
    },
    data_type::DataType,
    error::{Error, Result},
    layout::Layout,
    shape::normalize_dim_usize,
    utility::to_i64,
    value::ValueSpec,
};

/// Lowers `quantize` or `dequantize` of `input` with its `scale` and `zero_point` tensors, laid out as the attributes' granularity requires.
///
/// Quantizing takes an `F32` input, `F32` scales, and `I64` zero points; it rounds `input / scale` to nearest with ties to even, adds the zero point, and saturates, mapping NaN to the saturated zero point.
/// A quantizing scale that is not finite and positive reports [`STATUS_INVALID_QUANTIZATION_SCALE`].
/// Dequantizing takes `I8`, `U8`, or FP8 values, which `I8` and `U8` may pack two to a byte, scales of a floating type, and an optional zero point of an integer or floating type; it computes `(input - zero_point) × scale` in `F32` and writes the attributes' type.
///
/// # Errors
///
/// Returns an error if the data types are not ones the operation takes or the parameters do not fit the input.
pub fn quantization(
    operation: Operation,
    attributes: QuantizationAttributes,
    input: (DataType, &Layout),
    scale: (DataType, &Layout),
    zero_point: Option<(DataType, &Layout)>,
) -> Result<LoweredKernel> {
    let (data_type, layout) = input;
    let quantizing = match operation {
        Operation::Quantize => true,
        Operation::Dequantize => false,
        _ => return Err(Error::unsupported_operation("cuda quantization kernel")),
    };
    if quantizing
        && (scale.0 != DataType::F32 || zero_point.is_none_or(|(zero, _)| zero != DataType::I64))
    {
        return Err(Error::unsupported_data_type(
            "cuda quantize parameters must be f32 scales and i64 zero points",
        ));
    }

    if !quantizing
        && (!is_dequantized_type(scale.0)
            || zero_point.is_some_and(|(zero, _)| !is_zero_point_type(zero)))
    {
        return Err(Error::unsupported_data_type(
            "cuda dequantize parameters must be floating scales and integer or floating zero points",
        ));
    }

    let packed = attributes.packed.filter(|_| !quantizing);
    let logical = unpacked_shape(layout.shape(), packed)?;
    let shape = &logical;
    let problem = quantization_problem(shape, attributes.axis, attributes.block_size)?;
    for parameter in [Some(scale.1), zero_point.map(|(_, layout)| layout)]
        .into_iter()
        .flatten()
    {
        if parameter.shape() != &problem.parameter_shape {
            return Err(Error::shape_mismatch(
                "cuda quantization parameters",
                problem.parameter_shape.dimensions().to_vec(),
                parameter.dimensions().to_vec(),
            ));
        }
    }

    let output_type = if quantizing {
        if data_type != DataType::F32 {
            return Err(Error::unsupported_data_type("cuda quantize input"));
        }

        let output = attributes.data_type.unwrap_or(DataType::I8);
        if !matches!(output, DataType::I8 | DataType::U8) {
            return Err(Error::unsupported_data_type("cuda quantize output"));
        }
        output
    } else {
        if !can_dequantize(data_type, packed.is_some(), zero_point.is_some()) {
            return Err(Error::unsupported_data_type("cuda dequantize input"));
        }

        let output = attributes.data_type.unwrap_or(DataType::F32);
        if !is_dequantized_type(output) {
            return Err(Error::unsupported_data_type("cuda dequantize output"));
        }
        output
    };
    // The domain is the input, with a blocked axis split into its blocks and the positions inside one, and a packed input's last axis split into its bytes and the two nibbles of each.
    let rank = shape.dimensions().len();
    let axis = attributes
        .axis
        .map(|axis| normalize_dim_usize(axis, shape.rank()))
        .transpose()?
        .unwrap_or(0);
    let mut dimensions = shape.dimensions().to_vec();
    // A packed input's strides count bytes, which hold two positions of its last axis.
    let mut input_strides = layout.strides().to_vec();
    let mut output_strides = Layout::contiguous(shape.dimensions())?.strides().to_vec();
    let parameter_strides = |parameter: &Layout| -> Vec<i64> {
        match problem.granularity {
            QuantizationGranularity::Tensor => vec![0; rank],
            QuantizationGranularity::Channel { .. } => {
                let mut strides = vec![0; rank];
                strides[axis] = parameter.strides()[0];
                strides
            }
            QuantizationGranularity::Block { .. } => parameter.strides().to_vec(),
        }
    };
    let mut scale_strides = parameter_strides(scale.1);
    let mut zero_point_strides = zero_point.map(|(_, layout)| parameter_strides(layout));
    if let QuantizationGranularity::Block { block_size, .. } = problem.granularity {
        let block = to_i64(block_size, "cuda quantization block size")?;
        let packed_axis = packed.is_some() && axis + 1 == rank;
        if packed_axis && block % 2 != 0 {
            return Err(Error::invalid_argument(
                "cuda packed dequantize block size must be even",
            ));
        }

        let input_block = if packed_axis { block / 2 } else { block };
        dimensions[axis] /= block;
        dimensions.insert(axis + 1, block);
        let input_inner = input_strides[axis];
        input_strides[axis] = input_inner * input_block;
        input_strides.insert(axis + 1, input_inner);
        let output_inner = output_strides[axis];
        output_strides[axis] = output_inner * block;
        output_strides.insert(axis + 1, output_inner);
        scale_strides.insert(axis + 1, 0);
        if let Some(strides) = &mut zero_point_strides {
            strides.insert(axis + 1, 0);
        }
    }

    if packed.is_some() {
        // The innermost axis splits into the bytes and the two nibbles of each, which the output and the parameters hold in turn.
        let split = |strides: &mut Vec<i64>| {
            let inner = strides.last().copied().unwrap_or(0);
            if let Some(last) = strides.last_mut() {
                *last = 2 * inner;
            }

            strides.push(inner);
        };
        if let Some(last) = dimensions.last_mut() {
            *last /= 2;
        }

        dimensions.push(2);
        input_strides.push(0);
        split(&mut output_strides);
        split(&mut scale_strides);
        if let Some(strides) = &mut zero_point_strides {
            split(strides);
        }
    }

    let kinds = vec![AxisKind::Parallel; dimensions.len()];
    let mut strides = vec![input_strides, scale_strides];
    strides.extend(zero_point_strides);
    let output_column = strides.len();
    strides.push(output_strides);
    let mut builder = DomainKernel::create(
        &format!("singe_kernel_{}", operation.name()),
        &dimensions,
        &kinds,
        &strides,
    )?;
    let value = builder.input(element_type(data_type)?, 0);
    let value = builder.kernel.load(value);
    let scale_value = builder.input(element_type(scale.0)?, 1);
    let scale_value = builder.kernel.load(scale_value);
    let scale_value = builder.convert(scale_value, ElementType::F32);
    let integer_zero_point = zero_point.is_none_or(|(zero_type, _)| zero_type.is_int());
    let zero_point = zero_point
        .map(|(zero_type, _)| -> Result<NodeId> {
            let access = builder.input(element_type(zero_type)?, 2);
            Ok(builder.kernel.load(access))
        })
        .transpose()?;
    let zero = builder.constant(ElementType::F32, 0.0);
    let result = if quantizing {
        // A scale is valid when it is positive and finite, which NaN is not.
        let infinity = builder.constant(ElementType::F32, f64::INFINITY);
        let positive = builder.kernel.binary(BinaryOp::Greater, scale_value, zero);
        let finite = builder.kernel.binary(BinaryOp::Less, scale_value, infinity);
        let valid = builder.kernel.binary(BinaryOp::And, positive, finite);
        let scale_value =
            builder
                .kernel
                .require(scale_value, valid, STATUS_INVALID_QUANTIZATION_SCALE);
        let zero_point =
            zero_point.ok_or_else(|| Error::missing_input("cuda quantize zero point"))?;
        let quotient = builder.kernel.binary(BinaryOp::Div, value, scale_value);
        let rounded = builder.kernel.unary(UnaryOp::Round, quotient);
        let nan = builder.kernel.unary(UnaryOp::IsNan, value);
        let rounded = builder.kernel.select(nan, zero, rounded);
        let rounded = builder.kernel.cast(ElementType::F64, rounded);
        let zero_point = builder.kernel.cast(ElementType::F64, zero_point);
        let shifted = builder.kernel.binary(BinaryOp::Add, rounded, zero_point);
        let (low, high) = if output_type == DataType::I8 {
            (-128.0, 127.0)
        } else {
            (0.0, 255.0)
        };
        let low = builder
            .kernel
            .literal(ElementType::F64, Literal::Float(low));
        let high = builder
            .kernel
            .literal(ElementType::F64, Literal::Float(high));
        let clamped = builder.kernel.binary(BinaryOp::Max, shifted, low);
        let clamped = builder.kernel.binary(BinaryOp::Min, clamped, high);
        builder.kernel.cast(element_type(output_type)?, clamped)
    } else {
        let value = if let Some(format) = packed {
            unpacked(&mut builder, value, data_type, format)?
        } else if data_type.is_int() && integer_zero_point {
            // Integers subtract their zero point exactly before the product.
            let value = builder.convert(value, ElementType::I32);
            let value = match zero_point {
                Some(zero_point) => {
                    let zero_point = builder.convert(zero_point, ElementType::I32);
                    builder.kernel.binary(BinaryOp::Sub, value, zero_point)
                }
                None => value,
            };
            builder.kernel.cast(ElementType::F32, value)
        } else {
            builder.convert(value, ElementType::F32)
        };
        let centered = match (packed.is_some() || !integer_zero_point, zero_point) {
            (true, Some(zero_point)) => {
                let zero_point = builder.convert(zero_point, ElementType::F32);
                builder.kernel.binary(BinaryOp::Sub, value, zero_point)
            }
            _ => value,
        };
        let product = builder.kernel.binary(BinaryOp::Mul, centered, scale_value);
        builder.convert(product, element_type(output_type)?.compute())
    };
    let output = builder.output(element_type(output_type)?, output_column);
    builder.kernel.store(output, result);
    let schedule = element_schedule(&builder.kernel, 128);
    Ok(builder.finish(ValueSpec::new(output_type, shape.clone()), schedule))
}

/// Returns the `F32` value of the 4-bit code in `byte`, a loaded element of a `container` tensor packed as `format`, at the nibble the domain's innermost axis indexes, 0 for the low one.
///
/// The decoding matches [`unpacked_value`](crate::backend::spec::unpacked_value), with integer division and remainder for the bit fields.
///
/// # Errors
///
/// Returns an error if the domain has no axes.
pub fn unpacked(
    builder: &mut DomainKernel,
    byte: NodeId,
    container: DataType,
    format: PackedFormat,
) -> Result<NodeId> {
    let integer = |builder: &mut DomainKernel, value: i64| {
        builder
            .kernel
            .literal(ElementType::I32, Literal::Int(value))
    };
    let nibble = builder
        .innermost_axis()
        .ok_or_else(|| Error::invalid_argument("packed dequantize domain"))?;
    let nibble = builder
        .kernel
        .add_node(ElementType::I32, Expr::AxisIndex(nibble));
    // The byte's unsigned bits, in 32-bit arithmetic: a negative `I8` wraps to its value plus 256.
    let byte = builder.convert(byte, ElementType::I32);
    let byte = if container == DataType::I8 {
        let wrap = integer(builder, 256);
        let shifted = builder.kernel.binary(BinaryOp::Add, byte, wrap);
        builder.kernel.binary(BinaryOp::Rem, shifted, wrap)
    } else {
        byte
    };
    let sixteen = integer(builder, 16);
    let low = builder.kernel.binary(BinaryOp::Rem, byte, sixteen);
    let high = builder.kernel.binary(BinaryOp::Div, byte, sixteen);
    let zero = integer(builder, 0);
    let first = builder.kernel.binary(BinaryOp::Equal, nibble, zero);
    let code = builder.kernel.select(first, low, high);
    let eight = integer(builder, 8);
    let negative = builder.kernel.binary(BinaryOp::GreaterEqual, code, eight);
    Ok(match format {
        PackedFormat::Int4 if container == DataType::I8 => {
            let wrapped = builder.kernel.binary(BinaryOp::Sub, code, sixteen);
            let signed = builder.kernel.select(negative, wrapped, code);
            builder.kernel.cast(ElementType::F32, signed)
        }
        PackedFormat::Int4 => builder.kernel.cast(ElementType::F32, code),
        PackedFormat::Float4E2M1 => {
            // Bits `s e e m`: zero exponents are subnormal `m / 2`, others `(1 + m / 2) · 2^(e - 1)`.
            let two = integer(builder, 2);
            let magnitude_code = builder.kernel.binary(BinaryOp::Rem, code, eight);
            let exponent = builder.kernel.binary(BinaryOp::Div, magnitude_code, two);
            let mantissa = builder.kernel.binary(BinaryOp::Rem, magnitude_code, two);
            let mantissa = builder.kernel.cast(ElementType::F32, mantissa);
            let half = builder.constant(ElementType::F32, 0.5);
            let one = builder.constant(ElementType::F32, 1.0);
            let fraction = builder.kernel.binary(BinaryOp::Mul, mantissa, half);
            let normal = builder.kernel.binary(BinaryOp::Add, one, fraction);
            let is_two = builder.kernel.binary(BinaryOp::Equal, exponent, two);
            let three = integer(builder, 3);
            let is_three = builder
                .kernel
                .binary(BinaryOp::GreaterEqual, exponent, three);
            let two_float = builder.constant(ElementType::F32, 2.0);
            let four_float = builder.constant(ElementType::F32, 4.0);
            let scale = builder.kernel.select(is_two, two_float, one);
            let scale = builder.kernel.select(is_three, four_float, scale);
            let normal = builder.kernel.binary(BinaryOp::Mul, normal, scale);
            let subnormal = builder.kernel.binary(BinaryOp::Equal, exponent, zero);
            let magnitude = builder.kernel.select(subnormal, fraction, normal);
            let negated = builder.kernel.unary(UnaryOp::Neg, magnitude);
            builder.kernel.select(negative, negated, magnitude)
        }
    })
}
