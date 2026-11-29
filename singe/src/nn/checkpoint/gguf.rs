//! GGUF, the file format of llama.cpp's ggml: the magic `GGUF`, a version, the tensor and key counts, typed key-value metadata, each tensor's name, dimensions (innermost first), ggml type, and offset, then the tensor data from the next multiple of `general.alignment` bytes, 32 by default.
//! After `ggml/src/gguf.cpp` and candle's `candle-core/src/quantized/gguf_file.rs`.
//! A tensor of ggml blocks is read as `U8` rows of whole blocks, `[rows, row bytes]`; its ggml type tells a model how to decode them.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use super::shard::{StoredTensor, read_exact_at};
use crate::{
    data_type::{DataType, f16},
    error::{Error, GgufError, Result},
    shape::Shape,
    utility::checked_mul_u64,
};

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;

/// The most tensors, keys, or array elements a header may count.
/// No real file holds more; a larger count is a corrupt header, which would otherwise allocate without bound.
const MAX_COUNT: u64 = 1 << 24;

/// The most bytes a header's string may take, for the same reason as [`MAX_COUNT`].
const MAX_STRING: u64 = 1 << 26;

/// A row of ggml blocks taken apart: one 8-bit value per weight, and per group of `group` weights a scale and, for the types that store a minimum, a zero point, so that a weight is `(value - zero_point) * scale`.
/// The values are signed for the types that center them and unsigned, below 64, for those with a minimum.
#[derive(Debug, Clone, PartialEq)]
pub struct GgmlBlocks {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    pub zero_points: Option<Vec<f32>>,
    pub group: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

impl GgmlType {
    const ALL: &[Self] = &[
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q8K,
    ];

    fn from_code(code: u32) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|ggml_type| ggml_type.code() == code)
    }

    /// Returns the type llama.cpp names `name`, such as `q4_k`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|ggml_type| ggml_type.name() == name)
    }

    const fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Bf16 => 30,
        }
    }

    /// Returns how many values a block holds and how many bytes it takes.
    const fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
        }
    }

    /// Returns the type of a tensor stored as plain values, or `None` for one stored in blocks.
    #[must_use]
    pub const fn data_type(self) -> Option<DataType> {
        match self {
            Self::F32 => Some(DataType::F32),
            Self::F16 => Some(DataType::F16),
            Self::Bf16 => Some(DataType::Bf16),
            _ => None,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Q8K => "q8_k",
        }
    }

    /// Returns the weights each scale covers when `split` takes this type apart, or `None` for a type it does not.
    const fn group(self) -> Option<usize> {
        match self {
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q4K
            | Self::Q5K => Some(32),
            Self::Q6K => Some(16),
            _ => None,
        }
    }

    /// Returns whether `split` gives this type's groups a zero point: the types that store a minimum.
    const fn has_minimum(self) -> bool {
        matches!(self, Self::Q4_1 | Self::Q5_1 | Self::Q4K | Self::Q5K)
    }

    /// Takes `bytes`, whole blocks of this type, apart as llama.cpp's `dequantize_row_*` reads them (`ggml/src/ggml-quants.c`).
    pub fn split(self, bytes: &[u8]) -> Result<GgmlBlocks> {
        let (count, size) = self.block();
        let group = self.group().ok_or_else(|| {
            Error::unsupported_data_type(format!("ggml type {} as quantized values", self.name()))
        })?;
        if !bytes.len().is_multiple_of(size as usize) {
            return Err(Error::invalid_argument("ggml blocks of a partial block"));
        }

        let blocks = bytes.len() / size as usize;
        let weights = blocks * count as usize;
        let mut values = Vec::with_capacity(weights);
        let mut scales = Vec::with_capacity(weights / group);
        let mut minimums = Vec::with_capacity(if self.has_minimum() {
            weights / group
        } else {
            0
        });
        for block in bytes.chunks_exact(size as usize) {
            match self {
                Self::Q8_0 => {
                    scales.push(half(block, 0));
                    values.extend(block[2..34].iter().map(|&byte| byte.cast_signed()));
                }
                Self::Q4_0 | Self::Q4_1 => {
                    let (offset, center) = if self == Self::Q4_0 { (2, 8) } else { (4, 0) };
                    scales.push(half(block, 0));
                    if self == Self::Q4_1 {
                        minimums.push(half(block, 2));
                    }

                    let quants = &block[offset..offset + 16];
                    values.extend(quants.iter().map(|&byte| low(byte) - center));
                    values.extend(quants.iter().map(|&byte| high(byte) - center));
                }
                Self::Q5_0 | Self::Q5_1 => {
                    let (offset, center) = if self == Self::Q5_0 { (2, 16) } else { (4, 0) };
                    scales.push(half(block, 0));
                    if self == Self::Q5_1 {
                        minimums.push(half(block, 2));
                    }

                    let high_bits = u32::from_le_bytes([
                        block[offset],
                        block[offset + 1],
                        block[offset + 2],
                        block[offset + 3],
                    ]);
                    let quants = &block[offset + 4..offset + 20];
                    for (index, &byte) in quants.iter().enumerate() {
                        let bit = ((high_bits >> index) & 1) as i8;
                        values.push((low(byte) | bit << 4) - center);
                    }
                    for (index, &byte) in quants.iter().enumerate() {
                        let bit = ((high_bits >> (index + 12)) & 0x10) as i8;
                        values.push((high(byte) | bit) - center);
                    }
                }
                Self::Q4K | Self::Q5K => {
                    let (d, minimum) = (half(block, 0), half(block, 2));
                    let packed = &block[4..16];
                    let (high_bits, quants) = if self == Self::Q5K {
                        (Some(&block[16..48]), &block[48..176])
                    } else {
                        (None, &block[16..144])
                    };
                    for chunk in 0..4 {
                        let quants = &quants[32 * chunk..32 * (chunk + 1)];
                        for half_index in 0..2 {
                            let (scale, min) = scale_min_k4(2 * chunk + half_index, packed);
                            scales.push(d * f32::from(scale));
                            minimums.push(minimum * f32::from(min));
                            let mask = 1_u8 << (2 * chunk + half_index);
                            for (index, &byte) in quants.iter().enumerate() {
                                let value = if half_index == 0 {
                                    low(byte)
                                } else {
                                    high(byte)
                                };
                                let bit = high_bits
                                    .map_or(0, |bits| i8::from(bits[index] & mask != 0) << 4);
                                values.push(value | bit);
                            }
                        }
                    }
                }
                Self::Q6K => {
                    let (low_bits, high_bits, sub_scales) =
                        (&block[..128], &block[128..192], &block[192..208]);
                    let d = half(block, 208);
                    scales.extend(
                        sub_scales
                            .iter()
                            .map(|&scale| d * f32::from(scale.cast_signed())),
                    );
                    for half_index in 0..2 {
                        let low_bits = &low_bits[64 * half_index..64 * (half_index + 1)];
                        let high_bits = &high_bits[32 * half_index..32 * (half_index + 1)];
                        let mut part = [[0_i8; 32]; 4];
                        for index in 0..32 {
                            let bits = high_bits[index];
                            let quant = |low_value: i8, shift: u8| {
                                (low_value | (((bits >> shift) & 3).cast_signed() << 4)) - 32
                            };
                            part[0][index] = quant(low(low_bits[index]), 0);
                            part[1][index] = quant(low(low_bits[index + 32]), 2);
                            part[2][index] = quant(high(low_bits[index]), 4);
                            part[3][index] = quant(high(low_bits[index + 32]), 6);
                        }

                        values.extend(part.iter().flatten());
                    }
                }
                _ => unreachable!("types without a group are refused above"),
            }
        }

        let zero_points = self
            .has_minimum()
            .then(|| zero_points(&mut values, &mut scales, &minimums, group));
        Ok(GgmlBlocks {
            values,
            scales,
            zero_points,
            group,
        })
    }
}

fn half(bytes: &[u8], at: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
}

const fn low(byte: u8) -> i8 {
    (byte & 0xF).cast_signed()
}

const fn high(byte: u8) -> i8 {
    (byte >> 4).cast_signed()
}

/// The 6-bit scale and minimum of sub-block `index` of a K-quant block, after `get_scale_min_k4`.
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

/// Turns each group's minimum into a zero point: a weight is `scale * value - minimum`, so the zero point is `minimum / scale`.
/// Every weight of a group of scale zero is `-minimum`, whatever its value, which a scale of `-minimum`, values of one and a zero point of zero give.
fn zero_points(values: &mut [i8], scales: &mut [f32], minimums: &[f32], group: usize) -> Vec<f32> {
    scales
        .iter_mut()
        .zip(minimums)
        .zip(values.chunks_exact_mut(group))
        .map(|((scale, &minimum), values)| {
            if *scale != 0.0 {
                return minimum / *scale;
            }

            values.fill(1);
            *scale = -minimum;
            0.0
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Self>),
}

impl GgufValue {
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(value) => Some(i64::from(value)),
            Self::I8(value) => Some(i64::from(value)),
            Self::U16(value) => Some(i64::from(value)),
            Self::I16(value) => Some(i64::from(value)),
            Self::U32(value) => Some(i64::from(value)),
            Self::I32(value) => Some(i64::from(value)),
            Self::U64(value) => i64::try_from(value).ok(),
            Self::I64(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(value) => Some(f64::from(value)),
            Self::F64(value) => Some(value),
            _ => self.as_i64().map(|value| value as f64),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Shape,
    pub ggml_type: GgmlType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensor>,
}

impl GgufHeader {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        Ok(parse(&file)?.0)
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }
}

pub fn holds(file: &File) -> Result<bool> {
    if file.metadata()?.len() < 8 {
        return Ok(false);
    }

    let mut magic = [0; 4];
    read_exact_at(file, 0, &mut magic)?;
    Ok(&magic == MAGIC)
}

pub fn index(file: &File) -> Result<Vec<(String, StoredTensor)>> {
    let (header, offsets, data) = parse(file)?;
    let length = file.metadata()?.len();
    header
        .tensors
        .into_iter()
        .zip(offsets)
        .map(|(tensor, offset)| {
            let (data_type, shape) = stored_shape(&tensor)?;
            let bytes = checked_mul_u64(
                u64::try_from(shape.element_count())
                    .map_err(|_| GgufError::Tensor(tensor.name.clone()))?,
                data_type.size_bytes() as u64,
                "gguf tensor bytes",
            )?;
            let start = data
                .checked_add(offset)
                .ok_or_else(|| GgufError::Tensor(tensor.name.clone()))?;
            let end = start
                .checked_add(bytes)
                .filter(|&end| end <= length)
                .ok_or_else(|| GgufError::Tensor(tensor.name.clone()))?;
            Ok((
                tensor.name,
                StoredTensor {
                    data_type,
                    shape,
                    bytes: start..end,
                },
            ))
        })
        .collect()
}

/// The type and shape a tensor reads as: a plain one as it is, and blocks as `U8` rows of whole blocks.
fn stored_shape(tensor: &GgufTensor) -> Result<(DataType, Shape)> {
    if let Some(data_type) = tensor.ggml_type.data_type() {
        return Ok((data_type, tensor.shape.clone()));
    }

    let dimensions = tensor.shape.dimensions();
    let (&inner, outer) = dimensions
        .split_last()
        .ok_or_else(|| GgufError::Tensor(tensor.name.clone()))?;
    let (values, bytes) = tensor.ggml_type.block();
    let inner = u64::try_from(inner).map_err(|_| GgufError::Tensor(tensor.name.clone()))?;
    if inner % values != 0 {
        return Err(GgufError::Tensor(tensor.name.clone()).into());
    }

    let row = i64::try_from(inner / values * bytes)
        .map_err(|_| GgufError::Tensor(tensor.name.clone()))?;
    let rows = outer.iter().product::<i64>();
    Ok((DataType::U8, Shape::create([rows, row])?))
}

/// A reader of the header's little-endian fields from a position in the file.
struct Reader<'a> {
    file: &'a File,
    position: u64,
}

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        read_exact_at(self.file, self.position, &mut bytes)?;
        self.position += N as u64;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn count(&mut self) -> Result<u64> {
        let count = self.u64()?;
        if count > MAX_COUNT {
            return Err(GgufError::Count(count).into());
        }
        Ok(count)
    }

    fn string(&mut self) -> Result<String> {
        let length = self.u64()?;
        if length > MAX_STRING {
            return Err(GgufError::Count(length).into());
        }

        let mut bytes = vec![0; usize::try_from(length).map_err(|_| GgufError::Count(length))?];
        read_exact_at(self.file, self.position, &mut bytes)?;
        self.position += length;
        String::from_utf8(bytes).map_err(|_| GgufError::Utf8.into())
    }

    fn value(&mut self, kind: u32) -> Result<GgufValue> {
        Ok(match kind {
            0 => GgufValue::U8(u8::from_le_bytes(self.bytes()?)),
            1 => GgufValue::I8(i8::from_le_bytes(self.bytes()?)),
            2 => GgufValue::U16(u16::from_le_bytes(self.bytes()?)),
            3 => GgufValue::I16(i16::from_le_bytes(self.bytes()?)),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(i32::from_le_bytes(self.bytes()?)),
            6 => GgufValue::F32(f32::from_le_bytes(self.bytes()?)),
            7 => GgufValue::Bool(self.bytes::<1>()?[0] != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                let kind = self.u32()?;
                let count = self.count()?;
                GgufValue::Array(
                    (0..count)
                        .map(|_| self.value(kind))
                        .collect::<Result<Vec<_>>>()?,
                )
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(i64::from_le_bytes(self.bytes()?)),
            12 => GgufValue::F64(f64::from_le_bytes(self.bytes()?)),
            other => return Err(GgufError::ValueType(other).into()),
        })
    }
}

/// The header, each tensor's offset into the data, and where the data starts.
fn parse(file: &File) -> Result<(GgufHeader, Vec<u64>, u64)> {
    let mut reader = Reader { file, position: 0 };
    if &reader.bytes::<4>()? != MAGIC {
        return Err(GgufError::Magic.into());
    }

    let version = reader.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(GgufError::Version(version).into());
    }

    let tensors = reader.count()?;
    let keys = reader.count()?;
    let mut metadata = BTreeMap::new();
    for _ in 0..keys {
        let key = reader.string()?;
        let kind = reader.u32()?;
        metadata.insert(key, reader.value(kind)?);
    }

    let mut infos = Vec::new();
    let mut offsets = Vec::new();
    for _ in 0..tensors {
        let name = reader.string()?;
        let rank = reader.u32()?;
        if rank > 8 {
            return Err(GgufError::Tensor(name).into());
        }

        // ggml lists dimensions innermost first.
        let mut dimensions = (0..rank)
            .map(|_| {
                let extent = reader.u64()?;
                i64::try_from(extent).map_err(|_| GgufError::Tensor(name.clone()).into())
            })
            .collect::<Result<Vec<_>>>()?;
        dimensions.reverse();
        let code = reader.u32()?;
        let ggml_type = GgmlType::from_code(code).ok_or_else(|| GgufError::TensorType {
            name: name.clone(),
            code,
        })?;
        offsets.push(reader.u64()?);
        infos.push(GgufTensor {
            name,
            shape: Shape::create(dimensions)?,
            ggml_type,
        });
    }

    let alignment = match metadata.get("general.alignment") {
        Some(value) => value
            .as_i64()
            .and_then(|alignment| u64::try_from(alignment).ok())
            .filter(|&alignment| alignment > 0)
            .ok_or(GgufError::Alignment)?,
        None => DEFAULT_ALIGNMENT,
    };
    let data = reader.position.div_ceil(alignment) * alignment;
    Ok((
        GgufHeader {
            metadata,
            tensors: infos,
        },
        offsets,
        data,
    ))
}

pub struct GgufEntry {
    pub name: String,
    pub shape: Shape,
    pub ggml_type: GgmlType,
}

impl GgufEntry {
    /// Returns the bytes the tensor takes: whole blocks of its type, or plain values.
    fn length(&self) -> Result<u64> {
        let (values, bytes) = self.ggml_type.block();
        let count = u64::try_from(self.shape.element_count())
            .map_err(|_| GgufError::Tensor(self.name.clone()))?;
        if count % values != 0 {
            return Err(GgufError::Tensor(self.name.clone()).into());
        }
        Ok(count / values * bytes)
    }
}

/// Writes a GGUF file of `metadata` and `tensors`, asking `bytes` for each tensor's bytes, by its index, as it writes them, so no more than one is in memory.
pub fn write(
    path: impl AsRef<Path>,
    metadata: &BTreeMap<String, GgufValue>,
    tensors: &[GgufEntry],
    mut bytes: impl FnMut(usize) -> Result<Vec<u8>>,
) -> Result<()> {
    let mut header = Vec::new();
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        write_string(&mut header, key);
        header.extend_from_slice(&value_kind(value).to_le_bytes());
        write_value(&mut header, value);
    }

    let mut offset = 0_u64;
    let mut lengths = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let length = tensor.length()?;
        write_string(&mut header, &tensor.name);
        let dimensions = tensor.shape.dimensions();
        header.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for &extent in dimensions.iter().rev() {
            header.extend_from_slice(&(extent.cast_unsigned()).to_le_bytes());
        }

        header.extend_from_slice(&tensor.ggml_type.code().to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        lengths.push(length);
        offset = (offset + length).div_ceil(DEFAULT_ALIGNMENT) * DEFAULT_ALIGNMENT;
    }

    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(&header)?;
    let padding = |length: u64| {
        vec![
            0_u8;
            usize::try_from(length.div_ceil(DEFAULT_ALIGNMENT) * DEFAULT_ALIGNMENT - length)
                .unwrap_or(0)
        ]
    };
    file.write_all(&padding(header.len() as u64))?;
    for (index, (tensor, &length)) in tensors.iter().zip(&lengths).enumerate() {
        let data = bytes(index)?;
        if data.len() as u64 != length {
            return Err(GgufError::Tensor(tensor.name.clone()).into());
        }

        file.write_all(&data)?;
        file.write_all(&padding(length))?;
    }

    file.flush()?;
    Ok(())
}

fn write_string(output: &mut Vec<u8>, text: &str) {
    output.extend_from_slice(&(text.len() as u64).to_le_bytes());
    output.extend_from_slice(text.as_bytes());
}

const fn value_kind(value: &GgufValue) -> u32 {
    match value {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value(output: &mut Vec<u8>, value: &GgufValue) {
    match value {
        GgufValue::U8(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::I8(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::U16(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::I16(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::U32(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::I32(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::U64(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::I64(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::F32(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::F64(value) => output.extend_from_slice(&value.to_le_bytes()),
        GgufValue::Bool(value) => output.push(u8::from(*value)),
        GgufValue::String(value) => write_string(output, value),
        GgufValue::Array(values) => {
            // An empty array has no element to name its type, so it is written as strings.
            let kind = values.first().map_or(8, value_kind);
            output.extend_from_slice(&kind.to_le_bytes());
            output.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                write_value(output, value);
            }
        }
    }
}
