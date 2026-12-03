use std::{ops::Range, result::Result as StdResult};

use singe::{
    DataType, Device, Error as SingeError, Result, Shape, Tensor,
    backend::registry::{GgmlFormat, PackedFormat},
    distributed::Rank,
    nn::{
        Activation, BatchNorm, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig,
        ConvTranspose1d, ConvTranspose1dConfig, ConvTranspose2d, ConvTranspose2dConfig,
        ExpertWeight, GatedMlp, GgmlWeight, GroupNorm, LayerNorm, Linear, LinearParallel,
        LinearWeight, Mlp, Model, OffsetRmsNorm, QuantizedWeight, Recurrent, RecurrentConfig,
        RecurrentDirection, RecurrentLayer, RelativeAttention, RelativeAttentionLayers, RmsNorm,
        StageLink, StateBuilder, StateKey, StateScope, StateSlice,
    },
};

use crate::{
    quantization::{LayerQuantization, QuantizationScheme, ZeroPoint},
    source::Split,
    utility::to_i64,
};

/// A norm a model can register by name, so an assembly can pick one by type.
pub trait SchemaNorm: Sized {
    fn register(schema: &mut Schema<'_>, name: &str, width: i64, eps: f32) -> Result<Self>;
}

impl SchemaNorm for RmsNorm {
    fn register(schema: &mut Schema<'_>, name: &str, width: i64, eps: f32) -> Result<Self> {
        schema.rms_norm(name, width, eps)
    }
}

impl SchemaNorm for OffsetRmsNorm {
    fn register(schema: &mut Schema<'_>, name: &str, width: i64, eps: f32) -> Result<Self> {
        schema.offset_rms_norm(name, width, eps)
    }
}

impl SchemaNorm for LayerNorm {
    fn register(schema: &mut Schema<'_>, name: &str, width: i64, eps: f32) -> Result<Self> {
        schema.layer_norm(name, width, eps)
    }
}

/// A registry of a model's checkpoint tensors by name and shape, as tensors on [`Device::Meta`] in the type the model will hold them in.
#[derive(Debug)]
pub struct Schema<'a> {
    scope: StateScope<'a>,
    data_type: DataType,
    quantization: LayerQuantization,
    rank: Option<Rank>,
    stage: Option<Rank>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    pub start: i64,
    pub length: i64,
    pub total: i64,
}

impl Part {
    #[must_use]
    pub const fn whole(total: i64) -> Self {
        Self {
            start: 0,
            length: total,
            total,
        }
    }

    #[must_use]
    pub const fn scaled(self, by: i64) -> Self {
        Self {
            start: self.start * by,
            length: self.length * by,
            total: self.total * by,
        }
    }

    #[must_use]
    pub const fn is_whole(self) -> bool {
        self.length == self.total
    }

    const fn grouped(self, group: i64) -> Option<Self> {
        if group <= 0
            || self.start % group != 0
            || self.length % group != 0
            || self.total % group != 0
        {
            return None;
        }

        Some(Self {
            start: self.start / group,
            length: self.length / group,
            total: self.total / group,
        })
    }
}

fn segmented_slice(segments: &[Part], axis: usize) -> StateSlice {
    let mut total = 0;
    let ranges = segments
        .iter()
        .map(|part| {
            let start = total + part.start;
            total += part.total;
            start..start + part.length
        })
        .collect();
    StateSlice {
        axis,
        ranges,
        total,
    }
}

impl Schema<'_> {
    pub fn model<L, E: From<SingeError>>(
        data_type: DataType,
        build: impl FnOnce(&mut Schema<'_>) -> StdResult<L, E>,
    ) -> StdResult<Model<L>, E> {
        Self::parallel_model(data_type, None, Split::Model, build)
    }

    pub fn parallel_model<L, E: From<SingeError>>(
        data_type: DataType,
        rank: Option<Rank>,
        split: Split,
        build: impl FnOnce(&mut Schema<'_>) -> StdResult<L, E>,
    ) -> StdResult<Model<L>, E> {
        let (rank, stage) = match split {
            Split::Model => (rank, None),
            Split::Layers => (None, rank),
            Split::Context => (None, None),
        };
        let mut builder = StateBuilder::new();
        let layer = build(&mut Schema {
            scope: builder.unscoped(),
            data_type,
            quantization: LayerQuantization::Dense,
            rank,
            stage,
        })?;
        Ok(Model::new(layer, builder.finish()?))
    }

    pub fn staged_model<L, E: From<SingeError>>(
        data_type: DataType,
        stage: Option<Rank>,
        build: impl FnOnce(&mut Schema<'_>) -> StdResult<L, E>,
    ) -> StdResult<Model<L>, E> {
        Self::parallel_model(data_type, stage, Split::Layers, build)
    }

    /// Returns a narrower schema, whose names also start with `name`.
    pub fn scope(&mut self, name: impl AsRef<str>) -> Schema<'_> {
        Schema {
            scope: self.scope.scope(name),
            data_type: self.data_type,
            quantization: self.quantization.clone(),
            rank: self.rank,
            stage: self.stage,
        }
    }

    pub fn split_when(&mut self, split: bool) -> Schema<'_> {
        Schema {
            scope: self.scope.reborrow(),
            data_type: self.data_type,
            quantization: self.quantization.clone(),
            rank: self.rank.filter(|_| split),
            stage: self.stage,
        }
    }

    #[must_use]
    pub const fn rank(&self) -> Option<Rank> {
        self.rank
    }

    pub fn ranks(&self) -> Result<i64> {
        self.rank.map_or(Ok(1), |rank| Ok(rank_position(rank)?.1))
    }

    pub fn stage_layers(&mut self, name: &str, layers: i64) -> Result<Range<i64>> {
        let Some(stage) = self.stage else {
            return Ok(0..layers);
        };
        let (index, count) = rank_position(stage)?;
        if layers < count {
            return Err(SingeError::invalid_argument(format!(
                "{layers} layers, too few for {count} pipeline stages"
            )));
        }

        // As vLLM's `get_pp_indices` divides them, each stage holds `layers / count`, and the stages before the last, from the second-to-last back, one more each of the rest, so the first and last, which also hold the embeddings and the head, hold fewer.
        let (share, rest) = (layers / count, layers % count);
        let length = |stage: i64| share + i64::from((count - 1 - rest..count - 1).contains(&stage));
        let start = (0..index).map(length).sum::<i64>();
        let end = start + length(index);
        for layer in (0..start).chain(end..layers) {
            self.scope.elsewhere(format!("{name}.{layer}"));
        }
        Ok(start..end)
    }

    #[must_use]
    pub fn received(&self, width: i64) -> Option<StageLink> {
        let stage = self.stage.filter(|stage| stage.index > 0)?;
        Some(self.stage_link(stage, stage.index - 1, width))
    }

    #[must_use]
    pub fn sent(&self, width: i64) -> Option<StageLink> {
        let stage = self.stage.filter(|stage| stage.index + 1 < stage.count)?;
        Some(self.stage_link(stage, stage.index + 1, width))
    }

    const fn stage_link(&self, stage: Rank, peer: usize, width: i64) -> StageLink {
        StageLink {
            group: stage.group,
            peer,
            width,
            data_type: self.data_type,
        }
    }

    pub fn elsewhere(&mut self, name: &str) {
        self.scope.elsewhere(name);
    }

    pub fn part(&self, total: i64, what: &str) -> Result<Part> {
        let Some(rank) = self.rank else {
            return Ok(Part::whole(total));
        };
        let (index, count) = rank_position(rank)?;
        if total % count != 0 {
            return Err(SingeError::invalid_argument(format!(
                "{total} {what}, which {count} ranks do not split evenly"
            )));
        }

        let length = total / count;
        Ok(Part {
            start: index * length,
            length,
            total,
        })
    }

    pub fn kv_part(&self, kv_heads: i64) -> Result<Part> {
        let Some(rank) = self.rank else {
            return Ok(Part::whole(kv_heads));
        };
        let (index, count) = rank_position(rank)?;
        if count <= kv_heads {
            return self.part(kv_heads, "key and value heads");
        }

        if count % kv_heads != 0 {
            return Err(SingeError::invalid_argument(format!(
                "{kv_heads} key and value heads, which {count} ranks do not share evenly"
            )));
        }

        Ok(Part {
            start: index / (count / kv_heads),
            length: 1,
            total: kv_heads,
        })
    }

    pub fn split_parameter<const N: usize>(
        &mut self,
        name: &str,
        shape: [i64; N],
        axis: usize,
        part: Part,
    ) -> Result<StateKey> {
        self.segmented_parameter(name, shape, axis, &[part])
    }

    pub fn segmented_parameter<const N: usize>(
        &mut self,
        name: &str,
        shape: [i64; N],
        axis: usize,
        segments: &[Part],
    ) -> Result<StateKey> {
        self.split_parameter_typed(name, shape, self.data_type, axis, segments)
    }

    fn split_parameter_typed<const N: usize>(
        &mut self,
        name: &str,
        mut shape: [i64; N],
        data_type: DataType,
        axis: usize,
        segments: &[Part],
    ) -> Result<StateKey> {
        let slice = segmented_slice(segments, axis);
        let dimension = shape
            .get_mut(axis)
            .ok_or_else(|| SingeError::invalid_argument("split parameter axis"))?;
        if *dimension != slice.total {
            return Err(SingeError::invalid_argument(format!(
                "{} split into segments of {} along an axis of {dimension}",
                self.full_name(name),
                slice.total
            )));
        }

        if segments.iter().all(|part| part.is_whole()) {
            return self.parameter_typed(name, shape, data_type);
        }

        *dimension = segments.iter().map(|part| part.length).sum();
        let tensor = Tensor::zeroed_on(Device::Meta, data_type, Shape::create(shape)?)?;
        self.scope.sliced_parameter(name, tensor, slice)
    }

    pub fn column_linear(
        &mut self,
        name: &str,
        input: i64,
        out: Part,
        bias: bool,
    ) -> Result<Linear> {
        self.segmented_linear(name, input, &[out], bias)
    }

    pub fn segmented_linear(
        &mut self,
        name: &str,
        input: i64,
        segments: &[Part],
        bias: bool,
    ) -> Result<Linear> {
        let out = segments.iter().map(|part| part.total).sum();
        let weight = self.linear_weight(name, [out, input], 0, segments)?;
        let bias = bias
            .then(|| self.segmented_parameter(&format!("{name}.bias"), [out], 0, segments))
            .transpose()?;
        Ok(Linear::new(weight, bias))
    }

    pub fn row_linear(&mut self, name: &str, input: Part, out: i64, bias: bool) -> Result<Linear> {
        let Some(rank) = self.rank.filter(|_| !input.is_whole()) else {
            return self.linear(name, input.total, out, bias);
        };

        let weight = self.linear_weight(name, [out, input.total], 1, &[input])?;
        let bias = self.bias(name, out, bias)?;
        Ok(Linear::new(weight, bias).with_parallel(LinearParallel::Reduce(rank.group)))
    }

    fn aligned(&self, name: &str, part: Part, group: i64, what: &str) -> Result<Part> {
        part.grouped(group).ok_or_else(|| {
            SingeError::invalid_argument(format!(
                "{} split at {} to {} of {} input features, which are not whole {what} of {group} features",
                self.full_name(name),
                part.start,
                part.start + part.length,
                part.total
            ))
        })
    }

    fn full_name(&self, name: &str) -> String {
        if self.scope.prefix().is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.scope.prefix())
        }
    }

    /// Returns a narrower schema as [`Schema::scope`] does, whose linear layers store their weights as `quantization` says.
    pub fn quantized_scope(
        &mut self,
        name: impl AsRef<str>,
        quantization: LayerQuantization,
    ) -> Schema<'_> {
        Schema {
            quantization,
            ..self.scope(name)
        }
    }

    pub fn parameter<const N: usize>(&mut self, name: &str, shape: [i64; N]) -> Result<StateKey> {
        self.parameter_typed(name, shape, self.data_type)
    }

    /// Registers state of a type of its own, such as a lookup table of integers beside the weights.
    pub fn parameter_typed<const N: usize>(
        &mut self,
        name: &str,
        shape: [i64; N],
        data_type: DataType,
    ) -> Result<StateKey> {
        let tensor = Tensor::zeroed_on(Device::Meta, data_type, Shape::create(shape)?)?;
        self.scope.parameter(name, tensor)
    }

    /// Registers `name` as a second name for the state of `target`, such as an output tied to the token embeddings.
    pub fn tie(&mut self, name: &str, target: &StateKey) -> Result<StateKey> {
        self.scope.tie(name, target)
    }

    /// Registers a linear layer: `{name}.weight`, stored `[out, in]`, and with `bias`, `{name}.bias`.
    /// In a quantized scope, the weight is stored as [`crate::quantization`] describes.
    pub fn linear(&mut self, name: &str, input: i64, out: i64, bias: bool) -> Result<Linear> {
        let weight = self.linear_weight(name, [out, input], 0, &[Part::whole(out)])?;
        let bias = self.bias(name, out, bias)?;
        Ok(Linear::new(weight, bias))
    }

    fn linear_weight(
        &mut self,
        name: &str,
        shape: [i64; 2],
        axis: usize,
        segments: &[Part],
    ) -> Result<LinearWeight> {
        let weight = format!("{name}.weight");
        Ok(match self.quantization.scheme(&self.full_name(name)) {
            None => LinearWeight::Dense(self.segmented_parameter(&weight, shape, axis, segments)?),
            Some(QuantizationScheme::Ggml { format }) => LinearWeight::Ggml(GgmlWeight {
                blocks: self.split_blocks(
                    &weight,
                    shape,
                    format,
                    axis,
                    self.single_segment(&weight, segments)?,
                )?,
                format,
            }),
            Some(scheme) => {
                LinearWeight::Quantized(self.quantized_weight(name, scheme, shape, axis, segments)?)
            }
        })
    }

    fn single_segment(&self, name: &str, segments: &[Part]) -> Result<Part> {
        match segments {
            &[part] => Ok(part),
            _ => Err(SingeError::unsupported_operation(format!(
                "{} split into several segments in this format or along its inputs",
                self.full_name(name)
            ))),
        }
    }

    pub fn expert_weight(
        &mut self,
        name: &str,
        shape: [i64; 3],
        experts: Part,
    ) -> Result<ExpertWeight> {
        match self.quantization.scheme(&self.full_name(name)) {
            None => Ok(ExpertWeight::Dense(self.split_parameter(
                &format!("{name}.weight"),
                shape,
                0,
                experts,
            )?)),
            Some(QuantizationScheme::Ggml { .. }) => Err(SingeError::unsupported_operation(
                format!("experts `{}` in ggml blocks", self.full_name(name)),
            )),
            Some(scheme) => Ok(ExpertWeight::Quantized(Box::new(self.quantized_weight(
                name,
                scheme,
                shape,
                0,
                &[experts],
            )?))),
        }
    }

    /// Registers `name` as `rows` rows of `columns` weights stored in `format`'s blocks, `U8` `[rows, row bytes]`, keeping `part` of the rows on axis 0 or of the columns on axis 1.
    pub fn split_blocks(
        &mut self,
        name: &str,
        [rows, columns]: [i64; 2],
        format: GgmlFormat,
        axis: usize,
        part: Part,
    ) -> Result<StateKey> {
        let values = i64::from(format.values());
        if columns % values != 0 {
            return Err(SingeError::invalid_argument(format!(
                "rows of {columns} weights are not whole {} blocks of {values}",
                format.name()
            )));
        }

        let bytes = i64::from(format.bytes());
        let part = if axis == 1 {
            self.aligned(name, part, values, &format!("{} blocks", format.name()))?
                .scaled(bytes)
        } else {
            part
        };
        self.split_parameter_typed(
            name,
            [rows, columns / values * bytes],
            DataType::U8,
            axis,
            &[part],
        )
    }

    /// Returns the type the schema registers floating parameters in.
    #[must_use]
    pub const fn data_type(&self) -> DataType {
        self.data_type
    }

    fn quantized_weight<const N: usize>(
        &mut self,
        name: &str,
        scheme: QuantizationScheme,
        shape: [i64; N],
        axis: usize,
        segments: &[Part],
    ) -> Result<QuantizedWeight> {
        let weight = format!("{name}.weight");
        let input_axis = N - 1;
        let input = shape[input_axis];
        // Only a split of the outputs keeps several segments; one of the inputs aligns its one part with the packed bytes and the groups.
        let input_part = if axis == input_axis {
            Some(self.single_segment(&weight, segments)?)
        } else {
            None
        };
        let (values, packed) = match scheme {
            QuantizationScheme::Fp8 { .. } => (
                self.split_parameter_typed(&weight, shape, DataType::F8E4M3, axis, segments)?,
                None,
            ),
            QuantizationScheme::Int8 { .. } => (
                self.split_parameter_typed(&weight, shape, DataType::I8, axis, segments)?,
                None,
            ),
            QuantizationScheme::Int4 { .. } => {
                if input % 2 != 0 {
                    return Err(SingeError::invalid_argument(format!(
                        "4-bit weights of {input} input features, which do not pack two to a byte"
                    )));
                }

                let packed = match input_part {
                    Some(part) => vec![self.aligned(&weight, part, 2, "packed bytes")?],
                    None => segments.to_vec(),
                };
                let mut bytes = shape;
                bytes[input_axis] = input / 2;
                (
                    self.split_parameter_typed(&weight, bytes, DataType::I8, axis, &packed)?,
                    Some(PackedFormat::Int4),
                )
            }
            QuantizationScheme::Ggml { .. } => {
                return Err(SingeError::invalid_argument(
                    "ggml blocks stored as values and scales",
                ));
            }
        };
        let groups = scheme.groups(input)?;
        let scale_segments = match input_part {
            None => segments.to_vec(),
            // A scale per output feature scales each rank's partial sum of its row alike, so a split of the inputs keeps it whole, as vLLM's `marlin_repeat_scales_on_all_ranks` does.
            Some(_) if groups == 1 => vec![Part::whole(1)],
            Some(part) => {
                vec![self.aligned(&weight, part, input / groups, "quantization groups")?]
            }
        };
        let mut scales = shape;
        scales[input_axis] = groups;
        let scale = self.split_parameter_typed(
            &format!("{name}.weight_scale"),
            scales,
            DataType::F32,
            axis,
            &scale_segments,
        )?;
        let zero_point = match scheme.zero_point() {
            ZeroPoint::None => None,
            ZeroPoint::Integer => Some(DataType::I8),
        }
        .map(|data_type| {
            self.split_parameter_typed(
                &format!("{name}.weight_zero_point"),
                scales,
                data_type,
                axis,
                &scale_segments,
            )
        })
        .transpose()?;
        Ok(QuantizedWeight {
            values,
            scale,
            zero_point,
            packed,
        })
    }

    pub fn join_rows(&mut self, linears: &[&Linear]) -> Result<()> {
        self.scope.join_rows(linears)
    }

    pub fn attention_projections(&mut self, width: i64, biases: [bool; 4]) -> Result<[Linear; 4]> {
        let [query, key, value, output] = biases;
        let projections = [
            self.linear("query", width, width, query)?,
            self.linear("key", width, width, key)?,
            self.linear("value", width, width, value)?,
            self.linear("output", width, width, output)?,
        ];
        self.join_rows(&[&projections[0], &projections[1], &projections[2]])?;
        Ok(projections)
    }

    pub fn mlp(
        &mut self,
        name: &str,
        [input, inner, output]: [i64; 3],
        activation: Activation,
        bias: bool,
    ) -> Result<Mlp> {
        Ok(Mlp::new(
            self.linear(&format!("{name}.up"), input, inner, bias)?,
            self.linear(&format!("{name}.down"), inner, output, bias)?,
            activation,
        ))
    }

    pub fn gated_mlp(
        &mut self,
        name: &str,
        [input, inner, output]: [i64; 3],
        activation: Activation,
        bias: bool,
    ) -> Result<GatedMlp> {
        let inner = self.part(inner, "feed-forward features")?;
        let mlp = GatedMlp::new(
            self.column_linear(&format!("{name}.gate"), input, inner, bias)?,
            self.column_linear(&format!("{name}.up"), input, inner, bias)?,
            self.row_linear(&format!("{name}.down"), inner, output, bias)?,
            activation,
        );
        self.join_rows(&mlp.siblings())?;
        Ok(mlp)
    }

    /// Registers a square convolution: `{name}.weight`, stored `[out, in / groups, kernel, kernel]`, and with `bias`, `{name}.bias`.
    pub fn conv2d(
        &mut self,
        name: &str,
        input: i64,
        out: i64,
        kernel: i64,
        config: Conv2dConfig,
        bias: bool,
    ) -> Result<Conv2d> {
        let weight = self.parameter(
            &format!("{name}.weight"),
            [out, input / config.groups, kernel, kernel],
        )?;
        let bias = self.bias(name, out, bias)?;
        Ok(Conv2d::new(weight, bias, config))
    }

    /// Registers a convolution over clips: `{name}.weight`, stored `[out, in / groups, kernel[0], kernel[1], kernel[2]]`, and with `bias`, `{name}.bias`.
    pub fn conv3d(
        &mut self,
        name: &str,
        input: i64,
        out: i64,
        kernel: [i64; 3],
        config: Conv3dConfig,
        bias: bool,
    ) -> Result<Conv3d> {
        let weight = self.parameter(
            &format!("{name}.weight"),
            [out, input / config.groups, kernel[0], kernel[1], kernel[2]],
        )?;
        let bias = self.bias(name, out, bias)?;
        Ok(Conv3d::new(weight, bias, config))
    }

    /// Registers a convolution over sequences: `{name}.weight`, stored `[out, in / groups, kernel]`, and with `bias`, `{name}.bias`.
    pub fn conv1d(
        &mut self,
        name: &str,
        input: i64,
        out: i64,
        kernel: i64,
        config: Conv1dConfig,
        bias: bool,
    ) -> Result<Conv1d> {
        let weight = self.parameter(
            &format!("{name}.weight"),
            [out, input / config.groups, kernel],
        )?;
        let bias = self.bias(name, out, bias)?;
        Ok(Conv1d::new(weight, bias, config))
    }

    /// Registers a group norm over `width` channels in `groups` groups: `{name}.weight` and `{name}.bias`.
    pub fn group_norm(
        &mut self,
        name: &str,
        width: i64,
        groups: i64,
        eps: f32,
    ) -> Result<GroupNorm> {
        Ok(GroupNorm::new(
            Some(self.parameter(&format!("{name}.weight"), [width])?),
            Some(self.parameter(&format!("{name}.bias"), [width])?),
            groups,
            eps,
        ))
    }

    /// Registers a transposed convolution over sequences: `{name}.weight`, stored `[in, out / groups, kernel]`, and with `bias`, `{name}.bias`.
    pub fn conv_transpose1d(
        &mut self,
        name: &str,
        input: i64,
        out: i64,
        kernel: i64,
        config: ConvTranspose1dConfig,
        bias: bool,
    ) -> Result<ConvTranspose1d> {
        let weight = self.parameter(
            &format!("{name}.weight"),
            [input, out / config.groups, kernel],
        )?;
        let bias = self.bias(name, out, bias)?;
        Ok(ConvTranspose1d::new(weight, bias, config))
    }

    /// Registers a square transposed convolution: `{name}.weight`, stored `[in, out / groups, kernel, kernel]`, and with `bias`, `{name}.bias`.
    pub fn conv_transpose2d(
        &mut self,
        name: &str,
        input: i64,
        out: i64,
        kernel: i64,
        config: ConvTranspose2dConfig,
        bias: bool,
    ) -> Result<ConvTranspose2d> {
        let weight = self.parameter(
            &format!("{name}.weight"),
            [input, out / config.groups, kernel, kernel],
        )?;
        let bias = self.bias(name, out, bias)?;
        Ok(ConvTranspose2d::new(weight, bias, config))
    }

    /// Registers a batch norm over `width` channels in evaluation: `{name}.weight`, `{name}.bias`, `{name}.running_mean`, and `{name}.running_var`.
    pub fn batch_norm(&mut self, name: &str, width: i64, eps: f32) -> Result<BatchNorm> {
        Ok(BatchNorm::new(
            Some(self.parameter(&format!("{name}.weight"), [width])?),
            Some(self.parameter(&format!("{name}.bias"), [width])?),
            self.parameter(&format!("{name}.running_mean"), [width])?,
            self.parameter(&format!("{name}.running_var"), [width])?,
            eps,
        ))
    }

    /// Registers a recurrent stack under `name`: each layer's linear layers `{name}.N.input`, `[G · H, I]`, `{name}.N.hidden`, `[G · H, O]`, and with a projection, `{name}.N.projection`, `[O, H]`.
    /// `G` is the cell's gate count, `H` the hidden width, `I` the layer's input width, and `O` its output width.
    /// A bidirectional stack's reverse directions are under `{name}.N.reverse`.
    pub fn recurrent(&mut self, name: &str, config: &RecurrentConfig) -> Result<Recurrent> {
        let gates = config.cell.gates() * config.hidden;
        let layers = (0..config.layers)
            .map(|layer| {
                let input = config.layer_input(layer);
                let mut direction = |prefix: String| -> Result<RecurrentDirection> {
                    Ok(RecurrentDirection {
                        input: self.linear(
                            &format!("{prefix}.input"),
                            input,
                            gates,
                            config.biases,
                        )?,
                        hidden: self.linear(
                            &format!("{prefix}.hidden"),
                            config.output(),
                            gates,
                            config.biases,
                        )?,
                        projection: config
                            .projection
                            .map(|projection| {
                                self.linear(
                                    &format!("{prefix}.projection"),
                                    config.hidden,
                                    projection,
                                    false,
                                )
                            })
                            .transpose()?,
                    })
                };
                let forward = direction(format!("{name}.{layer}"))?;
                let reverse = config
                    .bidirectional
                    .then(|| direction(format!("{name}.{layer}.reverse")))
                    .transpose()?;
                Ok(RecurrentLayer { forward, reverse })
            })
            .collect::<Result<Vec<_>>>()?;
        Recurrent::create(*config, layers)
    }

    /// Registers self-attention over relative positions: `query`, `key`, `value`, and `output`, with the biases `biases` asks for, `positions` without one, and `content_bias` and `position_bias`, `[heads, width / heads]`.
    pub fn relative_attention(
        &mut self,
        width: i64,
        heads: i64,
        biases: [bool; 4],
    ) -> Result<RelativeAttention> {
        let [query, key, value, output] = self.attention_projections(width, biases)?;
        let head_dim = width / heads.max(1);
        let layers = RelativeAttentionLayers {
            query,
            key,
            value,
            output,
            positions: self.linear("positions", width, width, false)?,
            content_bias: self.parameter("content_bias", [heads, head_dim])?,
            position_bias: self.parameter("position_bias", [heads, head_dim])?,
        };
        RelativeAttention::create(layers, heads, width)
    }

    /// Registers an `RMSNorm` over its last `width` features: `{name}.weight`.
    pub fn rms_norm(&mut self, name: &str, width: i64, eps: f32) -> Result<RmsNorm> {
        let weight = self.parameter(&format!("{name}.weight"), [width])?;
        Ok(RmsNorm::new(vec![width], Some(weight), eps))
    }

    /// Registers Gemma's `RMSNorm` over its last `width` features: `{name}.weight`.
    pub fn offset_rms_norm(&mut self, name: &str, width: i64, eps: f32) -> Result<OffsetRmsNorm> {
        let weight = self.parameter(&format!("{name}.weight"), [width])?;
        Ok(OffsetRmsNorm::new(vec![width], weight, eps))
    }

    /// Registers a `LayerNorm` over its last `width` features: `{name}.weight` and `{name}.bias`.
    pub fn layer_norm(&mut self, name: &str, width: i64, eps: f32) -> Result<LayerNorm> {
        let weight = self.parameter(&format!("{name}.weight"), [width])?;
        let bias = self.parameter(&format!("{name}.bias"), [width])?;
        Ok(LayerNorm::new(vec![width], Some(weight), Some(bias), eps))
    }

    /// Registers a `LayerNorm` without a bias, as `ModernBERT`'s are: `{name}.weight`.
    pub fn unbiased_layer_norm(&mut self, name: &str, width: i64, eps: f32) -> Result<LayerNorm> {
        let weight = self.parameter(&format!("{name}.weight"), [width])?;
        Ok(LayerNorm::new(vec![width], Some(weight), None, eps))
    }

    fn bias(&mut self, name: &str, width: i64, bias: bool) -> Result<Option<StateKey>> {
        bias.then(|| self.parameter(&format!("{name}.bias"), [width]))
            .transpose()
    }
}

fn rank_position(rank: Rank) -> Result<(i64, i64)> {
    Ok((
        to_i64(rank.index, "rank")?,
        to_i64(rank.count, "rank count")?,
    ))
}
