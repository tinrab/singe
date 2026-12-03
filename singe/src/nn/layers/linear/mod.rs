//! Affine projections, and flattening what a projection reads.

use crate::{
    backend::registry::{
        FlattenAttributes, GgmlFormat, Operation, OperationAttributes, PackedFormat,
        QuantizationAttributes,
    },
    data_type::DataType,
    dispatch::call_one,
    distributed::GroupId,
    error::{Error, Result},
    graph::capture,
    nn::{Layer, ModelState, RmsNorm, StateKey, joined_rows},
    tensor::Tensor,
    utility::to_i64,
};

/// Affine projection with checkpoint weights in `[out_features, in_features]` order.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: LinearWeight,
    bias: Option<StateKey>,
    parallel: Option<LinearParallel>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearParallel {
    Reduce(GroupId),
    Gather(GroupId),
}

/// How a linear layer stores its `[out_features, in_features]` weight.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    /// The weight itself, in a floating type.
    Dense(StateKey),
    /// Quantized values that a dequantization turns into the weight before the product; eager runs write the dense weight on each call, and compiled graphs read the values in the product for up to eight rows.
    Quantized(QuantizedWeight),
    /// `U8` rows `[out_features, row bytes]` of llama.cpp's blocks, which `dequantize_ggml` turns into the weight before the product, as [`LinearWeight::Quantized`] does.
    Ggml(GgmlWeight),
    /// `BitNet`'s ternary weight, which also quantizes the layer's input.
    BitNet(Box<BitLinear>),
}

impl From<StateKey> for LinearWeight {
    fn from(weight: StateKey) -> Self {
        Self::Dense(weight)
    }
}

/// A weight stored as `(values - zero_point) × scale`, with a scale and an optional zero point per group of consecutive input features of each output feature.
///
/// `values` is `[out_features, in_features]` in `I8`, `U8`, or FP8, or `[out_features, in_features / 2]` with two 4-bit values per byte when `packed` is set.
/// `scale` is `[out_features, groups]` in `F16`, `BF16`, or `F32`, where `groups` divides `in_features`, and `zero_point`, when present, has the scale's shape and an integer type, or `F16`, `BF16`, or `F32` for the formats that store a minimum per group.
/// Each part may have leading axes before those two, as a mixture of experts stacks its experts along one.
#[derive(Debug, Clone)]
pub struct QuantizedWeight {
    pub values: StateKey,
    pub scale: StateKey,
    pub zero_point: Option<StateKey>,
    pub packed: Option<PackedFormat>,
}

impl QuantizedWeight {
    pub(crate) fn keys(&self) -> Vec<&StateKey> {
        let mut keys = vec![&self.values, &self.scale];
        keys.extend(&self.zero_point);
        keys
    }

    /// Returns the dense weight of `data_type` that `values`, `scale`, and `zero_point` describe.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensors' shapes do not describe one weight or the dequantization fails.
    pub fn dequantized(
        values: &Tensor,
        scale: &Tensor,
        zero_point: Option<&Tensor>,
        packed: Option<PackedFormat>,
        data_type: DataType,
    ) -> Result<Tensor> {
        let (values_dimensions, scale_dimensions) =
            (values.shape().dimensions(), scale.shape().dimensions());
        let (stored, groups) = match (values_dimensions, scale_dimensions) {
            (&[_, .., stored], &[.., groups])
                if values_dimensions.len() == scale_dimensions.len() =>
            {
                (stored, groups)
            }
            _ => {
                return Err(Error::invalid_argument(
                    "a quantized weight needs values and scales of one rank, two or more",
                ));
            }
        };
        let features = if packed.is_some() { 2 * stored } else { stored };
        if groups <= 0 || features % groups != 0 {
            return Err(Error::invalid_argument(format!(
                "{groups} quantization groups do not divide {features} input features"
            )));
        }

        values.dequantize_with(
            scale,
            zero_point,
            QuantizationAttributes {
                axis: Some(to_i64(values_dimensions.len() - 1, "quantization axis")?),
                block_size: Some(features / groups),
                data_type: Some(data_type),
                packed,
            },
        )
    }

    pub(crate) fn tensor(&self, state: &ModelState, data_type: DataType) -> Result<Tensor> {
        let zero_point = self
            .zero_point
            .as_ref()
            .map(|key| state.tensor(key))
            .transpose()?;
        Self::dequantized(
            state.tensor(&self.values)?,
            state.tensor(&self.scale)?,
            zero_point,
            self.packed,
            data_type,
        )
    }
}

/// A weight stored as rows of `format`'s blocks, `U8` `[out_features, in_features / weights per block × bytes per block]`.
#[derive(Debug, Clone)]
pub struct GgmlWeight {
    pub blocks: StateKey,
    pub format: GgmlFormat,
}

#[derive(Debug, Clone)]
pub struct BitLinear {
    pub weight: StateKey,
    pub norm: Option<RmsNorm>,
    pub scale: StateKey,
    /// Whether the weight is `U8` `[R, C]` packing four ternary rows per byte, as `BitNet`'s offline checkpoints store it: bit pair `i` of row `r` holds row `i · R + r`'s value plus one.
    pub packed: bool,
}

impl BitLinear {
    /// Multiplies `input` by the packed `weight`'s four row blocks in turn, each unpacked to the input's type just before its product, and joins the products.
    fn packed_product(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let mask = capture::scalar(weight.device(), 3_u8)?;
        let products = (0..4_u8)
            .map(|pair| {
                let rows = weight
                    .bitwise_right_shift(&capture::scalar(weight.device(), 2 * pair)?)?
                    .bitwise_and(&mask)?
                    .cast(input.data_type())?
                    .sub_scalar(1.0)?;
                input.matmul(&rows.transpose(0, 1)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::concat(&products, -1)
    }

    fn quantized(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        let input = match &self.norm {
            Some(norm) => input.apply(norm, state)?,
            None => input.clone(),
        };
        let data_type = input.data_type();
        let input = input.cast(DataType::F32)?;
        let largest = input
            .abs()?
            .max_reduce(&[-1], true)?
            .clamp(1e-5, f32::MAX)?;
        let scale = largest.rdiv_scalar(127.0)?;
        input
            .mul(&scale)?
            .round()?
            .clamp(-128.0, 127.0)?
            .div(&scale)?
            .cast(data_type)
    }

    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        let input = self.quantized(input, state)?;
        let weight = state.tensor(&self.weight)?;
        let output = if self.packed {
            Self::packed_product(&input, weight)?
        } else {
            input.matmul(&weight.transpose(0, 1)?)?
        };
        output.mul(state.tensor(&self.scale)?)
    }
}

impl Linear {
    /// Stores the weight's and the optional bias's keys without resolving their tensors.
    ///
    /// Weights are interpreted in `[out_features, in_features]` order when the layer runs.
    #[must_use]
    pub fn new(weight: impl Into<LinearWeight>, bias: Option<StateKey>) -> Self {
        Self {
            weight: weight.into(),
            bias,
            parallel: None,
        }
    }

    #[must_use]
    pub const fn with_parallel(mut self, parallel: LinearParallel) -> Self {
        self.parallel = Some(parallel);
        self
    }

    #[must_use]
    pub const fn into_partial(mut self) -> Self {
        if matches!(self.parallel, Some(LinearParallel::Reduce(_))) {
            self.parallel = None;
        }
        self
    }

    #[must_use]
    pub const fn weight(&self) -> &LinearWeight {
        &self.weight
    }

    /// Returns the key of the weight when the layer stores it dense.
    #[must_use]
    pub const fn dense_weight(&self) -> Option<&StateKey> {
        match &self.weight {
            LinearWeight::Dense(weight) => Some(weight),
            _ => None,
        }
    }

    #[must_use]
    pub const fn bias(&self) -> Option<&StateKey> {
        self.bias.as_ref()
    }

    /// Returns each of `linears`' stored parts, whose rows a joined projection joins part by part: the weight, the values, scale, and zero point, or the blocks.
    /// `None` when a weight does not join, as `BitNet`'s does not, or when the linears store their weights differently.
    pub(crate) fn joined_keys<'a>(linears: &[&'a Self]) -> Option<Vec<Vec<&'a StateKey>>> {
        let first = &linears.first()?.weight;
        let joins = |weight: &LinearWeight| match (first, weight) {
            (LinearWeight::Dense(_), LinearWeight::Dense(_)) => true,
            (LinearWeight::Quantized(first), LinearWeight::Quantized(weight)) => {
                first.packed == weight.packed
                    && first.zero_point.is_some() == weight.zero_point.is_some()
            }
            (LinearWeight::Ggml(first), LinearWeight::Ggml(weight)) => {
                first.format == weight.format
            }
            _ => false,
        };
        linears
            .iter()
            .map(|linear| match &linear.weight {
                weight if !joins(weight) => None,
                LinearWeight::Dense(weight) => Some(vec![weight]),
                LinearWeight::Quantized(weight) => Some(weight.keys()),
                LinearWeight::Ggml(weight) => Some(vec![&weight.blocks]),
                LinearWeight::BitNet(_) => None,
            })
            .collect()
    }

    /// Multiplies `input` by the dense `weight` in place of the stored one, then adds the bias.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes do not multiply or the bias is missing.
    pub fn forward_with(
        &self,
        input: &Tensor,
        weight: &Tensor,
        state: &ModelState,
    ) -> Result<Tensor> {
        self.finished(input.matmul(&weight.transpose(0, 1)?)?, state)
    }

    fn finished(&self, output: Tensor, state: &ModelState) -> Result<Tensor> {
        let output = match self.parallel {
            Some(LinearParallel::Reduce(group)) => output.all_reduce(group)?,
            Some(LinearParallel::Gather(_)) | None => output,
        };
        let output = match &self.bias {
            Some(bias) => output.add(state.tensor(bias)?)?,
            None => output,
        };
        match self.parallel {
            Some(LinearParallel::Gather(group)) => output.all_gather(group, -1),
            Some(LinearParallel::Reduce(_)) | None => Ok(output),
        }
    }
}

impl Layer for Linear {
    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        match &self.weight {
            LinearWeight::Dense(weight) => self.forward_with(input, state.tensor(weight)?, state),
            LinearWeight::Quantized(weight) => {
                self.forward_with(input, &weight.tensor(state, input.data_type())?, state)
            }
            LinearWeight::Ggml(weight) => {
                let blocks = state
                    .tensor(&weight.blocks)?
                    .dequantize_ggml(weight.format, input.data_type())?;
                self.forward_with(input, &blocks, state)
            }
            LinearWeight::BitNet(bit) => self.finished(bit.forward(input, state)?, state),
        }
    }
}

/// Runs `linears`, which read one `input`, as one matmul when their stored parts, and biases if they all have one, are adjacent rows of one tensor each, as `ModelState::join_projection_rows` binds them, and returns each one's output as a view of the joined product.
/// A capture records the linears apart, `None` then, as when the weights are not joined; compiling merges them again (`merge_sibling_projections`) after it has seen the whole graph.
pub(crate) fn joined_forward<const N: usize>(
    linears: &[&Linear; N],
    input: &Tensor,
    state: &ModelState,
) -> Result<Option<[Tensor; N]>> {
    if capture::is_active() || linears.iter().any(|linear| linear.parallel.is_some()) {
        return Ok(None);
    }

    let Some(keys) = Linear::joined_keys(linears) else {
        return Ok(None);
    };
    let parts = keys.first().map_or(0, Vec::len);
    let mut joined = Vec::with_capacity(parts);
    for part in 0..parts {
        let tensors = keys
            .iter()
            .map(|keys| state.tensor(keys[part]))
            .collect::<Result<Vec<_>>>()?;
        let Some(tensor) = joined_rows(&tensors) else {
            return Ok(None);
        };
        joined.push(tensor);
    }

    let weight = match (&linears[0].weight, joined.as_slice()) {
        (LinearWeight::Dense(_), [weight]) => weight.clone(),
        (LinearWeight::Quantized(quantized), [values, scale, zero_point @ ..]) => {
            QuantizedWeight::dequantized(
                values,
                scale,
                zero_point.first(),
                quantized.packed,
                input.data_type(),
            )?
        }
        (LinearWeight::Ggml(weight), [blocks]) => {
            blocks.dequantize_ggml(weight.format, input.data_type())?
        }
        _ => return Ok(None),
    };
    let bias = if linears.iter().all(|linear| linear.bias.is_none()) {
        None
    } else {
        let Some(biases) = linears
            .iter()
            .map(|linear| linear.bias.as_ref().map(|bias| state.tensor(bias)))
            .collect::<Option<Result<Vec<_>>>>()
            .transpose()?
        else {
            return Ok(None);
        };
        let Some(bias) = joined_rows(&biases) else {
            return Ok(None);
        };
        Some(bias)
    };

    let mut product = input.matmul(&weight.transpose(0, 1)?)?;
    if let Some(bias) = bias {
        product = product.add(&bias)?;
    }

    let mut start = 0;
    let mut outputs = Vec::with_capacity(N);
    for keys in &keys {
        let &[rows, ..] = state.tensor(keys[0])?.shape().dimensions() else {
            return Err(Error::invalid_argument("joined projection weight"));
        };
        outputs.push(product.narrow(-1, start, rows)?);
        start += rows;
    }

    let outputs = <[Tensor; N]>::try_from(outputs)
        .map_err(|_| Error::missing_output("joined projections"))?;
    Ok(Some(outputs))
}

/// A stateless layer combining an inclusive consecutive range of tensor axes.
#[derive(Debug, Clone, Copy)]
pub struct Flatten {
    start_dim: i64,
    end_dim: i64,
}

impl Flatten {
    /// Stores inclusive start and end dimensions for flattening.
    ///
    /// Negative axes count from the end.
    /// Validation occurs when the layer runs.
    #[must_use]
    pub fn new(start_dim: i64, end_dim: i64) -> Self {
        Self { start_dim, end_dim }
    }
}

impl Layer for Flatten {
    fn forward(&self, input: &Tensor, _state: &ModelState) -> Result<Tensor> {
        call_one(
            Operation::Flatten,
            OperationAttributes::Flatten(FlattenAttributes {
                start_dim: self.start_dim,
                end_dim: self.end_dim,
            }),
            &[input],
        )
    }
}
