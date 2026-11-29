//! Dequantization of llama.cpp's blocks, which hold their weights' scales beside them.
//!
//! A kernel splits each block's weights into axes of its own, after the axis of the blocks, so that every byte the decoder reads is a strided load along them.
//! The quantized values walk the innermost axis contiguously, and the scales do not walk it at all, so a vector loop over that axis loads its values at once and decodes their scales once.
//! Where rows align to words, a fused contraction reads the scales through a [`WordView`] of the same blocks, in fewer and wider loads.

use std::{array, iter};

use singe_codegen::{
    ir::{AxisKind, BinaryOp, ElementType, Expr, Literal, NodeId, UnaryOp},
    schedule::element_schedule,
};

use crate::{
    backend::{
        kernel_lowering::{
            domain::{DomainKernel, LoweredKernel},
            element_type,
        },
        registry::{GgmlFormat, GgmlQuantizationAttributes},
        spec::{self, is_dequantized_type},
    },
    data_type::DataType,
    error::{Error, Result},
    layout::Layout,
    value::ValueSpec,
};

/// A byte of a block that the decoder reads: its offset in the block, and its strides along the axes the block's weights split into.
#[derive(Debug, Clone, Copy)]
struct ByteLoad {
    offset: i64,
    strides: &'static [i64],
}

/// A byte at the same offset of the block for each of its weights, over `N` axes.
const fn fixed<const N: usize>(offset: i64) -> ByteLoad {
    ByteLoad {
        offset,
        strides: &[0; N],
    }
}

/// A block of 32 weights splits into the two nibbles of 16 bytes.
const NIBBLE_AXES: &[i64] = &[2, 16];

/// A `Q8_0` block's 32 bytes are its weights.
const BYTE_AXES: &[i64] = &[32];

/// A `Q4_K` or `Q5_K` block's 256 weights split into two halves, whose sub-blocks pack their scales differently, the two runs of 32 bytes of each, their low and high nibbles, and the 32 bytes.
const K_AXES: &[i64] = &[2, 2, 2, 32];

/// A `Q6_K` block's 256 weights split into two halves, the low and high nibbles of their low bytes, the two runs of 32 low bytes, and the two sub-blocks of 16 of each run, each with its own scale.
const Q6_K_AXES: &[i64] = &[2, 2, 2, 2, 16];

const Q4_0_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 2,
        strides: &[0, 1],
    },
    fixed::<2>(0),
    fixed::<2>(1),
];

const Q4_1_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 4,
        strides: &[0, 1],
    },
    fixed::<2>(0),
    fixed::<2>(1),
    fixed::<2>(2),
    fixed::<2>(3),
];

const Q5_0_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 6,
        strides: &[0, 1],
    },
    fixed::<2>(0),
    fixed::<2>(1),
    fixed::<2>(2),
    fixed::<2>(3),
    fixed::<2>(4),
    fixed::<2>(5),
];

const Q5_1_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 8,
        strides: &[0, 1],
    },
    fixed::<2>(0),
    fixed::<2>(1),
    fixed::<2>(2),
    fixed::<2>(3),
    fixed::<2>(4),
    fixed::<2>(5),
    fixed::<2>(6),
    fixed::<2>(7),
];

const Q8_0_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 2,
        strides: &[1],
    },
    fixed::<1>(0),
    fixed::<1>(1),
];

/// Bytes `k`, `k + 4`, and `k + 8` of the 12 packed scales and minimums, for sub-block `k` of a half, from which `get_scale_min_k4` takes each sub-block's 6-bit scale and minimum.
const K_SCALES: [ByteLoad; 3] = [
    ByteLoad {
        offset: 4,
        strides: &[0, 2, 1, 0],
    },
    ByteLoad {
        offset: 8,
        strides: &[0, 2, 1, 0],
    },
    ByteLoad {
        offset: 12,
        strides: &[0, 2, 1, 0],
    },
];

const Q4_K_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 16,
        strides: &[64, 32, 0, 1],
    },
    fixed::<4>(0),
    fixed::<4>(1),
    fixed::<4>(2),
    fixed::<4>(3),
    K_SCALES[0],
    K_SCALES[1],
    K_SCALES[2],
];

const Q5_K_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 48,
        strides: &[64, 32, 0, 1],
    },
    fixed::<4>(0),
    fixed::<4>(1),
    fixed::<4>(2),
    fixed::<4>(3),
    K_SCALES[0],
    K_SCALES[1],
    K_SCALES[2],
    ByteLoad {
        offset: 16,
        strides: &[0, 0, 0, 1],
    },
];

const Q6_K_LOADS: &[ByteLoad] = &[
    ByteLoad {
        offset: 0,
        strides: &[64, 0, 32, 16, 1],
    },
    ByteLoad {
        offset: 128,
        strides: &[32, 0, 0, 16, 1],
    },
    ByteLoad {
        offset: 192,
        strides: &[8, 4, 2, 1, 0],
    },
    fixed::<5>(208),
    fixed::<5>(209),
];

/// Returns the extents of the axes each block of `format` splits into, outermost first.
#[must_use]
pub const fn block_axes(format: GgmlFormat) -> &'static [i64] {
    match format {
        GgmlFormat::Q4_0 | GgmlFormat::Q4_1 | GgmlFormat::Q5_0 | GgmlFormat::Q5_1 => NIBBLE_AXES,
        GgmlFormat::Q8_0 => BYTE_AXES,
        GgmlFormat::Q4K | GgmlFormat::Q5K => K_AXES,
        GgmlFormat::Q6K => Q6_K_AXES,
    }
}

const fn loads(format: GgmlFormat) -> &'static [ByteLoad] {
    match format {
        GgmlFormat::Q4_0 => Q4_0_LOADS,
        GgmlFormat::Q4_1 => Q4_1_LOADS,
        GgmlFormat::Q5_0 => Q5_0_LOADS,
        GgmlFormat::Q5_1 => Q5_1_LOADS,
        GgmlFormat::Q8_0 => Q8_0_LOADS,
        GgmlFormat::Q4K => Q4_K_LOADS,
        GgmlFormat::Q5K => Q5_K_LOADS,
        GgmlFormat::Q6K => Q6_K_LOADS,
    }
}

/// A view of the blocks as wider words, through which a decoder reads its scales in fewer loads: the words' type, and the byte offsets in a block of the words it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordView {
    pub element: ElementType,
    offsets: &'static [i64],
}

impl WordView {
    const fn of(format: GgmlFormat) -> Self {
        let (element, offsets): (_, &[i64]) = match format {
            GgmlFormat::Q4_0 | GgmlFormat::Q8_0 => (ElementType::U16, &[0]),
            GgmlFormat::Q4_1 => (ElementType::U32, &[0]),
            GgmlFormat::Q5_0 => (ElementType::U16, &[0, 2, 4]),
            GgmlFormat::Q5_1 => (ElementType::U64, &[0]),
            GgmlFormat::Q4K | GgmlFormat::Q5K => (ElementType::U64, &[0, 8]),
            GgmlFormat::Q6K => (ElementType::U16, &[208]),
        };
        Self { element, offsets }
    }

    /// Returns the view the decoder of `format` reads `blocks` through, when each row's bytes are contiguous and every block starts at a multiple of the word.
    #[must_use]
    pub fn get(format: GgmlFormat, blocks: &Layout) -> Option<Self> {
        let view = Self::of(format);
        let size = view.size();
        let strides = blocks.strides();
        let aligned = |value: i64| value % size == 0;
        (strides.len() == 2
            && strides[1] == 1
            && aligned(strides[0])
            && i64::try_from(blocks.storage_offset()).is_ok_and(aligned)
            && aligned(i64::from(format.bytes())))
        .then_some(view)
    }

    /// Returns the bytes in a word.
    #[must_use]
    pub fn size(self) -> i64 {
        i64::try_from(self.element.size_bytes()).unwrap_or(1)
    }

    /// Returns the strides of each word the decoder of `format` reads along the axis of the blocks and the axes [`block_axes`] gives, in words.
    #[must_use]
    pub fn load_strides(self, format: GgmlFormat) -> Vec<Vec<i64>> {
        let axes = block_axes(format).len();
        let block = i64::from(format.bytes()) / self.size();
        self.offsets
            .iter()
            .map(|_| iter::once(block).chain(iter::repeat_n(0, axes)).collect())
            .collect()
    }
}

/// Returns the strides of each byte the decoder of `format` reads along the axis of the blocks and the axes [`block_axes`] gives, for rows whose bytes are `byte_stride` elements apart; the quantized values' come first.
#[must_use]
pub fn load_strides(format: GgmlFormat, byte_stride: i64) -> Vec<Vec<i64>> {
    loads(format)
        .iter()
        .map(|load| {
            iter::once(i64::from(format.bytes()))
                .chain(load.strides.iter().copied())
                .map(|stride| stride * byte_stride)
                .collect()
        })
        .collect()
}

/// Returns the strides along the axis of the blocks and the axes [`block_axes`] gives of an operand that walks the weights of a row `stride` elements apart.
#[must_use]
pub fn weight_strides(format: GgmlFormat, stride: i64) -> Vec<i64> {
    let axes = block_axes(format);
    iter::once(i64::from(format.values()))
        .chain((1..=axes.len()).map(|after| axes[after..].iter().product()))
        .map(|points| points * stride)
        .collect()
}

/// Lowers `dequantize_ggml` of `input`, `U8` rows of the attributes' blocks along its last axis, into the attributes' floating type.
///
/// # Errors
///
/// Returns an error if the input is not `U8`, its rows are not whole blocks, or the output type is not floating.
pub fn dequantize_ggml(
    attributes: GgmlQuantizationAttributes,
    input: (DataType, &Layout),
) -> Result<LoweredKernel> {
    let output_type = attributes.data_type.unwrap_or(DataType::F32);
    if input.0 != DataType::U8 || !is_dequantized_type(output_type) {
        return Err(Error::unsupported_data_type("cuda dequantize ggml"));
    }

    let format = attributes.format;
    let shape = spec::ggml_dequantized_shape(input.1.shape(), format)?;
    let rank = shape.dimensions().len();
    let input_strides = input.1.strides();
    let byte_stride = input_strides[rank - 1];
    // The domain is the leading axes, the blocks of a row, and the axes of a block.
    let mut dimensions = shape.dimensions().to_vec();
    dimensions[rank - 1] /= i64::from(format.values());
    dimensions.extend(block_axes(format));
    let output = Layout::contiguous(shape.dimensions())?;
    let loads = load_strides(format, byte_stride);
    let leading = &input_strides[..rank - 1];
    let load_column = |load: &[i64]| [leading, load].concat();
    let mut columns = vec![load_column(&loads[0])];
    columns.push(
        [
            &output.strides()[..rank - 1],
            weight_strides(format, 1).as_slice(),
        ]
        .concat(),
    );
    columns.extend(loads[1..].iter().map(|load| load_column(load)));
    let mut builder = DomainKernel::create(
        &format!("singe_kernel_dequantize_ggml_{}", format.name()),
        &dimensions,
        &vec![AxisKind::Parallel; dimensions.len()],
        &columns,
    )?;
    let weight = ggml_weight(
        &mut builder,
        format,
        GgmlColumns {
            values: 0,
            loads: 2,
            block_axis: rank - 1,
            byte_stride,
            words: None,
        },
    )?;
    let storage = element_type(output_type)?;
    let weight = builder.convert(weight, storage.compute());
    let stored = builder.output(storage, 1);
    builder.kernel.store(stored, weight);
    let schedule = element_schedule(&builder.kernel, 128);
    Ok(builder.finish(ValueSpec::new(output_type, shape), schedule))
}

/// Where a kernel that decodes blocks finds them: the column of the quantized values, whose operand the blocks are; the first column of the decoder's other bytes, in [`load_strides`]' order; the domain dimension of the blocks, which the axes of a block follow; the elements between a row's bytes; and the view of the blocks as words with the first column of its words, in [`WordView::load_strides`]' order, whose operand follows the blocks'.
#[derive(Debug, Clone, Copy)]
pub struct GgmlColumns {
    pub values: usize,
    pub loads: usize,
    pub block_axis: usize,
    pub byte_stride: i64,
    pub words: Option<(WordView, usize)>,
}

/// Returns the `F32` weight at each point of `builder`'s domain, whose blocks of `format` `columns` locates, as [`spec::ggml_weight`] computes it.
///
/// # Errors
///
/// Returns an error if the domain merged an axis of a block with another.
pub fn ggml_weight(
    builder: &mut DomainKernel,
    format: GgmlFormat,
    columns: GgmlColumns,
) -> Result<NodeId> {
    // The view's operand follows the blocks', as the kernel's inputs list them.
    builder.shared_input(ElementType::U8, columns.values);
    if let Some((view, first)) = columns.words {
        builder.shared_input(view.element, first);
    }

    let mut reader = BlockReader {
        builder,
        format,
        columns,
    };
    Ok(match format {
        GgmlFormat::Q8_0 => {
            let byte = reader.byte(0);
            let value = reader.signed(byte);
            let [scale] = reader.halves([1]);
            reader.binary(BinaryOp::Mul, value, scale)
        }
        GgmlFormat::Q4_0 | GgmlFormat::Q5_0 => {
            let high = reader.axis(0)?;
            let byte = reader.byte(0);
            let (nibble, factor) = reader.nibble(byte, high);
            let [scale] = reader.halves([1]);
            let value = if format == GgmlFormat::Q5_0 {
                let bits = match reader.columns.words {
                    Some(_) => {
                        let (low, high) = (reader.word(1), reader.word(2));
                        let (low, high) = (reader.integer_of(low), reader.integer_of(high));
                        let sixteen = reader.integer(16);
                        let high = reader.binary(BinaryOp::ShiftLeft, high, sixteen);
                        reader.binary(BinaryOp::BitOr, low, high)
                    }
                    None => reader.bytes_word(3),
                };
                let center = reader.real(-16.0);
                let low = reader.builder.kernel.mul_add(nibble, factor, center);
                reader.fifth_bit(bits, high, low)?
            } else {
                let center = reader.real(-8.0);
                reader.builder.kernel.mul_add(nibble, factor, center)
            };
            reader.binary(BinaryOp::Mul, value, scale)
        }
        GgmlFormat::Q4_1 | GgmlFormat::Q5_1 => {
            let high = reader.axis(0)?;
            let byte = reader.byte(0);
            let (nibble, factor) = reader.nibble(byte, high);
            let [scale, minimum] = reader.halves([1, 3]);
            if format == GgmlFormat::Q4_1 {
                let scale = reader.binary(BinaryOp::Mul, scale, factor);
                return Ok(reader.builder.kernel.mul_add(nibble, scale, minimum));
            }

            let bits = match reader.columns.words {
                Some(_) => {
                    let word = reader.word(0);
                    let thirty_two = reader.word_integer(32);
                    let bits = reader.binary(BinaryOp::ShiftRight, word, thirty_two);
                    reader.integer_of(bits)
                }
                None => reader.bytes_word(5),
            };
            let low = reader.binary(BinaryOp::Mul, nibble, factor);
            let value = reader.fifth_bit(bits, high, low)?;
            reader.builder.kernel.mul_add(value, scale, minimum)
        }
        GgmlFormat::Q4K | GgmlFormat::Q5K => k_quant_weight(&mut reader)?,
        GgmlFormat::Q6K => q6_k_weight(&mut reader)?,
    })
}

/// A `Q4_K` or `Q5_K` weight: `d · scale · q - dmin · minimum`, with the 6-bit scale and minimum of its sub-block of 32.
fn k_quant_weight(reader: &mut BlockReader<'_>) -> Result<NodeId> {
    let (second, run, high) = (reader.axis(0)?, reader.axis(1)?, reader.axis(2)?);
    let [d, minimum_scale] = reader.halves([1, 3]);
    // Bytes `k`, `k + 4`, and `k + 8` of the packed scales, for sub-block `k = 2 · run + nibble` of the half; bits above the byte's are masked off below.
    let (first, middle, last) = match reader.columns.words {
        Some(_) => {
            let two = reader.integer(2);
            let k = reader.binary(BinaryOp::Mul, run, two);
            let k = reader.binary(BinaryOp::Add, k, high);
            let eight = reader.integer(8);
            let shift = reader.binary(BinaryOp::Mul, k, eight);
            let shift = reader.builder.convert(shift, reader.word_element());
            let thirty_two = reader.word_integer(32);
            let upper = reader.binary(BinaryOp::Add, shift, thirty_two);
            let (head, tail) = (reader.word(0), reader.word(1));
            let first = reader.binary(BinaryOp::ShiftRight, head, upper);
            let middle = reader.binary(BinaryOp::ShiftRight, tail, shift);
            let last = reader.binary(BinaryOp::ShiftRight, tail, upper);
            (
                reader.integer_of(first),
                reader.integer_of(middle),
                reader.integer_of(last),
            )
        }
        None => (reader.byte(5), reader.byte(6), reader.byte(7)),
    };
    // The first half's scale and minimum are the low 6 bits of bytes `k` and `k + 4`; the second half's take 4 bits of byte `k + 8`, and the top 2 bits of bytes `k` and `k + 4`.
    let one = reader.integer(1);
    let is_second = reader.binary(BinaryOp::GreaterEqual, second, one);
    let low_mask = reader.choice(is_second, 15, 63);
    let high_mask = reader.choice(is_second, 48, 0);
    let scale = {
        let low = reader.builder.kernel.select(is_second, last, first);
        let low = reader.binary(BinaryOp::BitAnd, low, low_mask);
        let high = reader.top_bits(first, high_mask);
        reader.binary(BinaryOp::BitOr, low, high)
    };
    let minimum = {
        let four = reader.integer(4);
        let shifted = reader.binary(BinaryOp::ShiftRight, last, four);
        let low = reader.builder.kernel.select(is_second, shifted, middle);
        let low = reader.binary(BinaryOp::BitAnd, low, low_mask);
        let high = reader.top_bits(middle, high_mask);
        reader.binary(BinaryOp::BitOr, low, high)
    };

    let scale = reader.float(scale);
    let scale = reader.binary(BinaryOp::Mul, d, scale);
    let minimum = reader.float(minimum);
    let minimum = reader.binary(BinaryOp::Mul, minimum_scale, minimum);
    let minimum = reader.builder.kernel.unary(UnaryOp::Neg, minimum);

    let byte = reader.byte(0);
    let (nibble, factor) = reader.nibble(byte, high);
    if reader.format == GgmlFormat::Q4K {
        let scale = reader.binary(BinaryOp::Mul, scale, factor);
        return Ok(reader.builder.kernel.mul_add(scale, nibble, minimum));
    }

    // Bit `sub` of the fifth bits, for sub-block `4 · half + 2 · run + nibble`.
    let four = reader.integer(4);
    let two = reader.integer(2);
    let sub = reader.binary(BinaryOp::Mul, second, four);
    let run = reader.binary(BinaryOp::Mul, run, two);
    let sub = reader.binary(BinaryOp::Add, sub, run);
    let sub = reader.binary(BinaryOp::Add, sub, high);
    let bits = reader.byte(8);
    let (bit, worth) = reader.field(bits, sub, 1, 16.0);
    let low = reader.binary(BinaryOp::Mul, nibble, factor);
    let value = reader.builder.kernel.mul_add(bit, worth, low);
    Ok(reader.builder.kernel.mul_add(scale, value, minimum))
}

/// A `Q6_K` weight: `d · scale · (q - 32)`, with the signed scale of its sub-block of 16.
fn q6_k_weight(reader: &mut BlockReader<'_>) -> Result<NodeId> {
    let (high_nibble, odd_run) = (reader.axis(1)?, reader.axis(2)?);
    let byte = reader.byte(0);
    let (low, factor) = reader.nibble(byte, high_nibble);
    // The bit pair of run `2 · nibble + odd run` of the high byte, worth 16 and 32.
    let four = reader.integer(4);
    let two = reader.integer(2);
    let shift = reader.binary(BinaryOp::Mul, high_nibble, four);
    let odd_shift = reader.binary(BinaryOp::Mul, odd_run, two);
    let shift = reader.binary(BinaryOp::Add, shift, odd_shift);
    let high = reader.byte(1);
    let (high, worth) = reader.field(high, shift, 3, 16.0);
    let center = reader.real(-32.0);
    let low = reader.builder.kernel.mul_add(low, factor, center);
    let value = reader.builder.kernel.mul_add(high, worth, low);

    let scale = reader.byte(2);
    let scale = reader.signed(scale);
    let [d] = reader.halves([3]);
    let scale = reader.binary(BinaryOp::Mul, d, scale);
    Ok(reader.binary(BinaryOp::Mul, scale, value))
}

/// Reads the bytes of the block at each point of a domain, as `I32` nodes, and the words of its view.
struct BlockReader<'a> {
    builder: &'a mut DomainKernel,
    format: GgmlFormat,
    columns: GgmlColumns,
}

impl BlockReader<'_> {
    fn integer(&mut self, value: i64) -> NodeId {
        self.builder
            .kernel
            .literal(ElementType::I32, Literal::Int(value))
    }

    fn real(&mut self, value: f64) -> NodeId {
        self.builder
            .kernel
            .literal(ElementType::F32, Literal::Float(value))
    }

    fn binary(&mut self, op: BinaryOp, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.builder.kernel.binary(op, lhs, rhs)
    }

    fn float(&mut self, value: NodeId) -> NodeId {
        self.builder.kernel.cast(ElementType::F32, value)
    }

    /// Returns `when_true` where `condition` holds, and `when_false` elsewhere.
    fn choice(&mut self, condition: NodeId, when_true: i64, when_false: i64) -> NodeId {
        let (when_true, when_false) = (self.integer(when_true), self.integer(when_false));
        self.builder.kernel.select(condition, when_true, when_false)
    }

    /// Returns the index along axis `index` of a block.
    fn axis(&mut self, index: usize) -> Result<NodeId> {
        let axis = self
            .builder
            .dimension_axis(self.columns.block_axis + 1 + index)
            .ok_or_else(|| Error::invalid_argument("ggml block axis merged with another"))?;
        Ok(self
            .builder
            .kernel
            .add_node(ElementType::I32, Expr::AxisIndex(axis)))
    }

    /// Loads byte `index` of the decoder's bytes in [`load_strides`]' order.
    fn byte(&mut self, index: usize) -> NodeId {
        let strides = if index == 0 {
            self.columns.values
        } else {
            self.columns.loads + index - 1
        };
        let offset = loads(self.format)[index].offset * self.columns.byte_stride;
        let access = self.builder.input_with_strides(
            ElementType::U8,
            self.columns.values,
            strides,
            offset.unsigned_abs(),
        );
        let byte = self.builder.kernel.load(access);
        self.builder.convert(byte, ElementType::I32)
    }

    fn word_element(&self) -> ElementType {
        self.columns
            .words
            .map_or(ElementType::I32, |(view, _)| view.element)
    }

    fn word_integer(&mut self, value: i64) -> NodeId {
        let element = self.word_element();
        self.builder.kernel.literal(element, Literal::Int(value))
    }

    /// Returns the low 32 bits of `word`.
    fn integer_of(&mut self, word: NodeId) -> NodeId {
        self.builder.kernel.cast(ElementType::I32, word)
    }

    /// Loads word `index` of the view's words.
    fn word(&mut self, index: usize) -> NodeId {
        let Some((view, first)) = self.columns.words else {
            unreachable!("the decoder reads words only through a view");
        };
        let offset = view.offsets[index] / view.size();
        let access = self.builder.input_with_strides(
            view.element,
            first,
            first + index,
            offset.unsigned_abs(),
        );
        self.builder.kernel.load(access)
    }

    /// Returns the `F32` values of the little-endian `F16`s at bytes `lows`: of the block's first word, through a view, which holds the first two of them, or of the bytes.
    fn halves<const N: usize>(&mut self, lows: [usize; N]) -> [NodeId; N] {
        if self.columns.words.is_some() {
            let word = self.word(0);
            return array::from_fn(|index| {
                let bits = if index == 0 {
                    word
                } else {
                    let sixteen = self.word_integer(16);
                    self.binary(BinaryOp::ShiftRight, word, sixteen)
                };
                self.builder.kernel.unary(UnaryOp::HalfBits, bits)
            });
        }

        lows.map(|low| {
            let (low, high) = (self.byte(low), self.byte(low + 1));
            let eight = self.integer(8);
            let high = self.binary(BinaryOp::ShiftLeft, high, eight);
            let bits = self.binary(BinaryOp::BitOr, low, high);
            self.builder.kernel.unary(UnaryOp::HalfBits, bits)
        })
    }

    /// Returns `low` plus 16 where bit `16 · nibble + byte` of the fifth bits `bits` is set.
    fn fifth_bit(&mut self, bits: NodeId, high: NodeId, low: NodeId) -> Result<NodeId> {
        let position = self.axis(1)?;
        let sixteen = self.integer(16);
        let shift = self.binary(BinaryOp::Mul, high, sixteen);
        let shift = self.binary(BinaryOp::Add, shift, position);
        let shifted = self.binary(BinaryOp::ShiftRight, bits, shift);
        let one = self.integer(1);
        let bit = self.binary(BinaryOp::BitAnd, shifted, one);
        let bit = self.float(bit);
        let sixteen = self.real(16.0);
        Ok(self.builder.kernel.mul_add(bit, sixteen, low))
    }

    /// Returns the little-endian 32 bits of bytes `first` to `first + 3`.
    fn bytes_word(&mut self, first: usize) -> NodeId {
        let mut word = self.byte(first);
        for (index, shift) in [(1, 8), (2, 16), (3, 24)] {
            let byte = self.byte(first + index);
            let shift = self.integer(shift);
            let byte = self.binary(BinaryOp::ShiftLeft, byte, shift);
            word = self.binary(BinaryOp::BitOr, word, byte);
        }
        word
    }

    /// Returns `byte`'s bits read as a signed byte, in `F32`.
    fn signed(&mut self, byte: NodeId) -> NodeId {
        let sign = self.integer(128);
        let wrap = self.integer(256);
        let negative = self.binary(BinaryOp::GreaterEqual, byte, sign);
        let wrapped = self.binary(BinaryOp::Sub, byte, wrap);
        let value = self.builder.kernel.select(negative, wrapped, byte);
        self.float(value)
    }

    /// Returns the top two bits of `byte`, as bits 4 and 5, where `mask` is 48, and zero where it is zero.
    fn top_bits(&mut self, byte: NodeId, mask: NodeId) -> NodeId {
        let two = self.integer(2);
        let shifted = self.binary(BinaryOp::ShiftRight, byte, two);
        self.binary(BinaryOp::BitAnd, shifted, mask)
    }

    /// Returns the bits `width` selects from bit `shift` of `bits` on, as an `F32` value and the factor that scales it to the field's value times `worth`.
    /// The mask and the factor depend on the block's axes alone, so a vector of weights computes them once, and each weight only masks and converts.
    fn field(&mut self, bits: NodeId, shift: NodeId, width: i64, worth: f64) -> (NodeId, NodeId) {
        let width = self.integer(width);
        let mask = self.binary(BinaryOp::ShiftLeft, width, shift);
        let masked = self.binary(BinaryOp::BitAnd, bits, mask);
        let one = self.integer(1);
        let place = self.binary(BinaryOp::ShiftLeft, one, shift);
        let place = self.float(place);
        let worth = self.real(worth);
        let factor = self.binary(BinaryOp::Div, worth, place);
        (self.float(masked), factor)
    }

    /// Returns `byte`'s high nibble where `high` is one, and its low nibble where it is zero, as an `F32` value and the factor that scales it to the nibble.
    /// Masking keeps the high nibble 16 times its value, which the factor, a power of two, takes back exactly.
    fn nibble(&mut self, byte: NodeId, high: NodeId) -> (NodeId, NodeId) {
        let one = self.integer(1);
        let is_high = self.binary(BinaryOp::GreaterEqual, high, one);
        let mask = self.choice(is_high, 0xF0, 0x0F);
        let masked = self.binary(BinaryOp::BitAnd, byte, mask);
        let (sixteenth, whole) = (self.real(1.0 / 16.0), self.real(1.0));
        let factor = self.builder.kernel.select(is_high, sixteenth, whole);
        (self.float(masked), factor)
    }
}
