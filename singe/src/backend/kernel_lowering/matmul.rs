//! A general matrix product as a reduction over the contraction dimension, for the cases no library covers.

use singe_codegen::{
    gpu::{Gpu, PerMultiprocessor, STATIC_SHARED_BYTES},
    ir::{AxisId, AxisKind, BinaryOp, Combiner, ElementType, NodeId},
    schedule::{
        Schedule,
        contraction::{FusedContraction, MMA_SPLIT_TILES},
        reduction_vector, size_values,
    },
};

use crate::{
    backend::{
        kernel_lowering::{
            domain::{DomainKernel, LoweredKernel},
            element_type,
            expression::{ElementValue, ExpressionBuilder},
            ggml::{self, GgmlColumns, WordView},
            group::FusedStep,
            quantization::unpacked,
            row::row_schedule,
        },
        registry::{GgmlFormat, PackedFormat},
        spec,
    },
    data_type::DataType,
    error::{Error, Result},
    layout::Layout,
    shape::Shape,
    value::ValueSpec,
};

/// Lowers `lhs × rhs`, both of `data_type`, with batch broadcasting and vector promotion, as a row kernel per output element that splits the contraction dimension across lanes or threads.
///
/// # Errors
///
/// Returns an error if the operands are not floating-point or their shapes do not multiply.
pub fn matmul(data_type: DataType, lhs: &Layout, rhs: &Layout, gpu: Gpu) -> Result<LoweredKernel> {
    contraction(
        data_type,
        &Lhs::plain(data_type, lhs),
        &Weight::Plain(rhs),
        None,
        gpu,
    )
}

/// The left operand of a contraction: element-wise `steps` of `inputs`, which broadcast to `shape`, computed as the kernel reads them, or the one input when there are no steps.
#[derive(Debug, Clone)]
pub struct Lhs<'a> {
    pub shape: Shape,
    pub inputs: Vec<(DataType, &'a Layout)>,
    pub steps: &'a [FusedStep<'a>],
}

impl<'a> Lhs<'a> {
    /// Returns the left operand that is the tensor of `data_type` laid out by `layout`.
    #[must_use]
    pub fn plain(data_type: DataType, layout: &'a Layout) -> Self {
        Self {
            shape: layout.shape().clone(),
            inputs: vec![(data_type, layout)],
            steps: &[],
        }
    }
}

/// The right operand of a contraction: a tensor, or one a dequantization computes as the kernel reads it.
#[derive(Debug, Clone, Copy)]
pub enum Weight<'a> {
    Plain(&'a Layout),
    /// `(quantized - zero_point) × scale` rounded to `output`, then to `rounded` when the graph converts it before the product, with `I8`, `U8`, or FP8 values, a floating scale, and an optional integer or floating zero point.
    /// The values are laid out over the operand's shape, and the parameters too, or with `block`, over the operand with its contraction axis divided by `block`, one per block of that many positions.
    /// With `packed`, each byte of `quantized` holds two 4-bit values along the contraction axis, which it spans half of.
    Dequantized {
        quantized: (DataType, &'a Layout),
        scale: (DataType, &'a Layout),
        zero_point: Option<(DataType, &'a Layout)>,
        block: Option<i64>,
        output: DataType,
        rounded: Option<DataType>,
        packed: Option<PackedFormat>,
    },
    /// `format`'s blocks, `U8` rows `[columns, row bytes]` that each hold one column's weights along the contraction, decoded as the kernel reads them, rounded to `output` and then to `rounded` when the graph converts them before the product; with `words`, the kernel takes the blocks a second time, through that view.
    Ggml {
        blocks: &'a Layout,
        format: GgmlFormat,
        words: Option<WordView>,
        output: DataType,
        rounded: Option<DataType>,
    },
}

/// Element-wise work on a contraction's product before it is stored: `steps`, whose operand `FusedOperand::Input(0)` is the product rounded to its type and `Input(k)` is `inputs[k - 1]`, which broadcast to the product's shape; the last step's value is stored.
#[derive(Debug, Clone)]
pub struct Epilogue<'a> {
    pub inputs: Vec<(DataType, &'a Layout)>,
    pub steps: &'a [FusedStep<'a>],
}

/// Lowers `lhs × weight` of `data_type`, with the left operand's steps and the weight's dequantization computed as the kernel reads them, and `epilogue` applied to the product, as [`matmul`] does.
///
/// The kernel rounds as the unfused operations would: the left operand and the product to `data_type`, and the dequantized weight to `rounded`.
/// Its inputs are the left operand's, the weight's, and the epilogue's, in that order.
///
/// # Errors
///
/// Returns an error if the operands are Boolean, a dequantized weight's product is not floating-point, their shapes do not multiply, or an epilogue operand or operation does not fit the product.
pub fn contraction(
    data_type: DataType,
    lhs: &Lhs<'_>,
    weight: &Weight<'_>,
    epilogue: Option<&Epilogue<'_>>,
    gpu: Gpu,
) -> Result<LoweredKernel> {
    // Integer products wrap, as PyTorch's CPU computes them, and Boolean ones have no meaning.
    let dequantized = !matches!(weight, Weight::Plain(_));
    if matches!(data_type, DataType::Bool | DataType::F4E2M1)
        || (dequantized && !data_type.is_float())
    {
        return Err(Error::unsupported_data_type("cuda generated matmul"));
    }

    let (rhs, packed) = match *weight {
        Weight::Plain(layout) => (layout.shape().clone(), None),
        Weight::Dequantized {
            quantized, packed, ..
        } => (quantized.1.shape().clone(), packed),
        Weight::Ggml { blocks, format, .. } => {
            let &[columns, _] = blocks.dimensions() else {
                return Err(Error::unsupported_operation(
                    "cuda generated matmul of blocks of rank other than two",
                ));
            };
            let weights = spec::ggml_dequantized_shape(blocks.shape(), format)?;
            (Shape::create([weights.dimensions()[1], columns])?, None)
        }
    };
    // A packed weight's bytes span half its contraction axis.
    let rhs = if packed.is_some() {
        let mut dimensions = rhs.dimensions().to_vec();
        let inner = dimensions.len().checked_sub(2).ok_or_else(|| {
            Error::unsupported_operation("cuda generated matmul of a packed vector weight")
        })?;
        dimensions[inner] *= 2;
        Shape::create(dimensions)?
    } else {
        rhs
    };
    let problem = spec::matmul_problem(&lhs.shape, &rhs, "cuda matmul")?;
    if (epilogue.is_some() || !lhs.steps.is_empty()) && (lhs.shape.rank() < 2 || rhs.rank() < 2) {
        return Err(Error::unsupported_operation(
            "cuda generated matmul prologue or epilogue of a vector product",
        ));
    }

    let lhs_layouts = lhs
        .inputs
        .iter()
        .map(|(_, layout)| {
            let layout = layout.expand(&lhs.shape)?;
            if layout.rank() == 1 {
                layout.unsqueeze(0)
            } else {
                Ok(layout)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let column = |layout: &Layout| -> Result<Layout> {
        if layout.rank() == 1 {
            layout.unsqueeze(1)
        } else {
            Ok(layout.clone())
        }
    };
    let batch = &problem.batch_dimensions;
    let expanded = |layout: &Layout, rows: i64, columns: i64| -> Result<Layout> {
        let mut dimensions = batch.clone();
        dimensions.extend([rows, columns]);
        layout.expand(&Shape::create(dimensions)?)
    };
    let lhs_layouts = lhs_layouts
        .iter()
        .map(|layout| expanded(layout, problem.lhs_rows, problem.inner))
        .collect::<Result<Vec<_>>>()?;
    // A row of blocks walks the columns, and each weight finds its bytes along its row itself.
    let rows_layout;
    let (weight_layouts, block) = match *weight {
        Weight::Plain(layout) => (vec![layout], None),
        Weight::Ggml { blocks, .. } => {
            rows_layout = Layout::with_strides(rhs.dimensions(), [0, blocks.strides()[0]])?
                .with_offset(blocks.storage_offset());
            (vec![&rows_layout], None)
        }
        Weight::Dequantized {
            quantized,
            scale,
            zero_point,
            block,
            ..
        } => {
            let mut layouts = vec![quantized.1, scale.1];
            layouts.extend(zero_point.map(|(_, layout)| layout));
            (layouts, block)
        }
    };
    if let Some(block) = block
        && (block <= 0 || problem.inner % block != 0 || packed.is_some() && block % 2 != 0)
    {
        return Err(Error::invalid_argument(
            "cuda generated matmul quantization block must divide the contraction",
        ));
    }

    let weight_layouts = weight_layouts
        .into_iter()
        .enumerate()
        .map(|(index, layout)| {
            let inner = match (index, packed, block) {
                (0, Some(_), _) => problem.inner / 2,
                (0, None, _) | (_, _, None) => problem.inner,
                (_, _, Some(block)) => problem.inner / block,
            };
            expanded(&column(layout)?, inner, problem.rhs_cols)
        })
        .collect::<Result<Vec<_>>>()?;
    // The domain is the batch, the rows, the columns, and the contraction.
    let mut dimensions = batch.clone();
    dimensions.extend([problem.lhs_rows, problem.rhs_cols, problem.inner]);
    let mut kinds = vec![AxisKind::Parallel; dimensions.len() - 1];
    kinds.push(AxisKind::Reduction);
    let rank = batch.len();
    let mut columns = lhs_layouts
        .iter()
        .map(|layout| {
            let lhs_strides = layout.strides();
            let mut strides = lhs_strides[..rank].to_vec();
            strides.extend([lhs_strides[rank], 0, lhs_strides[rank + 1]]);
            strides
        })
        .collect::<Vec<_>>();
    let weight_column = columns.len();
    for layout in &weight_layouts {
        let strides = layout.strides();
        let mut column = strides[..rank].to_vec();
        column.extend([0, strides[rank + 1], strides[rank]]);
        columns.push(column);
    }

    // The epilogue operand and the output walk the product's axes and not the contraction.
    let product_columns = |layout: &Layout| -> Vec<i64> {
        let mut strides = layout.strides().to_vec();
        strides.push(0);
        strides
    };
    for (_, layout) in epilogue.iter().flat_map(|epilogue| &epilogue.inputs) {
        columns.push(product_columns(&layout.expand(&problem.output_shape)?));
    }

    columns.push(product_columns(&Layout::contiguous(
        &dimensions[..=rank + 1],
    )?));
    if let Some(block) = block {
        // The contraction splits into its blocks and the positions inside one; the parameters move only between blocks.
        let last = dimensions.len() - 1;
        dimensions[last] /= block;
        dimensions.push(block);
        kinds.push(AxisKind::Reduction);
        for (index, column) in columns.iter_mut().enumerate() {
            let stride = column.pop().unwrap_or(0);
            if index == weight_column && packed.is_some() {
                column.extend([stride * (block / 2), stride]);
            } else if index > weight_column && index < weight_column + weight_layouts.len() {
                column.extend([stride, 0]);
            } else {
                column.extend([stride * block, stride]);
            }
        }
    }

    // The contraction splits into the blocks and the axes of a block, and each byte the decoder reads has a column of its own after the output's.
    let ggml_columns = if let Weight::Ggml {
        blocks,
        format,
        words,
        ..
    } = *weight
    {
        let byte_stride = blocks.strides()[1];
        let last = dimensions.len() - 1;
        dimensions[last] /= i64::from(format.values());
        dimensions.extend(ggml::block_axes(format));
        kinds.resize(dimensions.len(), AxisKind::Reduction);
        let loads = ggml::load_strides(format, byte_stride);
        for (index, column) in columns.iter_mut().enumerate() {
            let stride = column.pop().unwrap_or(0);
            if index == weight_column {
                column.extend(&loads[0]);
            } else {
                column.extend(ggml::weight_strides(format, stride));
            }
        }

        // The weight column's strides along the dimensions before the contraction, in bytes.
        let row = &columns[weight_column];
        let leading = row[..row.len() - loads[0].len()].to_vec();
        let first_byte = columns.len();
        for load in &loads[1..] {
            columns.push([leading.as_slice(), load.as_slice()].concat());
        }

        let words = words.map(|view| {
            let first_word = columns.len();
            let leading = leading
                .iter()
                .map(|stride| stride / view.size())
                .collect::<Vec<_>>();
            for load in view.load_strides(format) {
                columns.push([leading.as_slice(), load.as_slice()].concat());
            }
            (view, first_word)
        });
        Some(GgmlColumns {
            values: weight_column,
            loads: first_byte,
            block_axis: rank + 2,
            byte_stride,
            words,
        })
    } else {
        None
    };

    if packed.is_some() {
        // The contraction splits into the packed bytes and the two nibbles of each; the bytes do not move along the nibble.
        let last = dimensions.len() - 1;
        dimensions[last] /= 2;
        dimensions.push(2);
        kinds.push(AxisKind::Reduction);
        for (index, column) in columns.iter_mut().enumerate() {
            let stride = column.pop().unwrap_or(0);
            if index == weight_column {
                column.extend([stride, 0]);
            } else {
                column.extend([2 * stride, stride]);
            }
        }
    }

    let name = contraction_name(lhs, weight, epilogue);
    let mut builder = DomainKernel::create(&name, &dimensions, &kinds, &columns)?;
    let element = element_type(data_type)?;
    let left = left_value(&mut builder, lhs, element)?;
    let right = weight_value(&mut builder, weight, element, weight_column, ggml_columns)?;
    let product = builder.kernel.binary(BinaryOp::Mul, left, right);
    let reduced = builder.reduction_axes();
    let mut value = builder.kernel.reduce(Combiner::Sum, reduced, product);
    let mut output_column = weight_column + weight_layouts.len();
    if let Some(epilogue) = epilogue {
        value = product_epilogue(
            &mut builder,
            epilogue,
            data_type,
            value,
            &problem.output_shape,
            output_column,
        )?;
        output_column += epilogue.inputs.len();
    }

    let output = builder.output(element, output_column);
    builder.kernel.store(output, value);
    let schedule = matmul_schedule(&builder, dequantized, gpu);
    Ok(builder.finish(ValueSpec::new(data_type, problem.output_shape), schedule))
}

/// Names a contraction by what it fuses.
fn contraction_name(lhs: &Lhs<'_>, weight: &Weight<'_>, epilogue: Option<&Epilogue<'_>>) -> String {
    let names = |steps: &[FusedStep<'_>]| {
        steps.iter().fold(String::new(), |name, step| {
            name + "_" + step.operation.name()
        })
    };
    format!(
        "singe{}{}{}{}",
        if lhs.steps.is_empty() {
            String::new()
        } else {
            format!("_fused{}", names(lhs.steps))
        },
        match weight {
            Weight::Plain(_) => "",
            Weight::Dequantized { .. } => "_dequantize",
            Weight::Ggml { .. } => "_dequantize_ggml",
        },
        "_matmul",
        epilogue.map_or_else(String::new, |epilogue| names(epilogue.steps)),
    )
}

/// Loads the left operand, computing its steps, and returns its value in `element`'s compute type.
fn left_value(builder: &mut DomainKernel, lhs: &Lhs<'_>, element: ElementType) -> Result<NodeId> {
    if lhs.steps.is_empty() {
        let access = builder.input(element, 0);
        return Ok(builder.kernel.load(access));
    }

    // The unfused graph stores the left operand in its type before the product reads it.
    let mut loaded = Vec::with_capacity(lhs.inputs.len());
    for (column, &(input_type, _)) in lhs.inputs.iter().enumerate() {
        let access = builder.input(element_type(input_type)?, column);
        loaded.push(ElementValue {
            node: builder.kernel.load(access),
            data_type: input_type,
        });
    }

    let mut expressions = ExpressionBuilder {
        kernel: &mut builder.kernel,
        bindings: &mut builder.bindings,
        labels: &mut builder.labels,
        shape: &lhs.shape,
    };
    let value = expressions.steps(&loaded, lhs.steps)?;
    let value = value
        .last()
        .ok_or_else(|| Error::missing_node("value of a fused left operand"))?
        .node;
    let rounded = builder.kernel.cast(element, value);
    Ok(builder.convert(rounded, element.compute()))
}

/// Computes `epilogue` of `product`, whose operands are the columns from `first` on.
fn product_epilogue(
    builder: &mut DomainKernel,
    epilogue: &Epilogue<'_>,
    data_type: DataType,
    product: NodeId,
    shape: &Shape,
    first: usize,
) -> Result<NodeId> {
    let element = element_type(data_type)?;
    // The unfused graph stores the product in its type before the epilogue reads it.
    let rounded = builder.kernel.cast(element, product);
    let mut loaded = vec![ElementValue {
        node: builder.convert(rounded, element.compute()),
        data_type,
    }];
    for (offset, &(input_type, _)) in epilogue.inputs.iter().enumerate() {
        let access = builder.input(element_type(input_type)?, first + offset);
        loaded.push(ElementValue {
            node: builder.kernel.load(access),
            data_type: input_type,
        });
    }

    let mut expressions = ExpressionBuilder {
        kernel: &mut builder.kernel,
        bindings: &mut builder.bindings,
        labels: &mut builder.labels,
        shape,
    };
    let computed = expressions.steps(&loaded, epilogue.steps)?;
    let last = computed
        .last()
        .ok_or_else(|| Error::missing_node("value of a contraction's epilogue"))?
        .node;
    Ok(builder.convert(last, element.compute()))
}

/// Loads the weight's operands, whose strides are the columns from `first` on, or for blocks the columns `ggml_columns` locates, and returns its value in `element`'s compute type.
fn weight_value(
    builder: &mut DomainKernel,
    weight: &Weight<'_>,
    element: ElementType,
    first: usize,
    ggml_columns: Option<GgmlColumns>,
) -> Result<NodeId> {
    match *weight {
        Weight::Plain(_) => {
            let access = builder.input(element, first);
            Ok(builder.kernel.load(access))
        }
        Weight::Dequantized {
            quantized,
            scale,
            zero_point,
            output,
            rounded,
            packed,
            ..
        } => {
            if !spec::can_dequantize(quantized.0, packed.is_some(), zero_point.is_some()) {
                return Err(Error::unsupported_data_type("cuda dequantize input"));
            }

            let access = builder.input(element_type(quantized.0)?, first);
            let value = builder.kernel.load(access);
            // `I8` and `U8` values and their zero points subtract exactly in `F32`, which saves the 64-bit arithmetic per element.
            let value = match packed {
                Some(format) => unpacked(builder, value, quantized.0, format)?,
                None => builder.convert(value, ElementType::F32),
            };
            let access = builder.input(element_type(scale.0)?, first + 1);
            let scale = builder.kernel.load(access);
            let scale = builder.convert(scale, ElementType::F32);
            let centered = match zero_point {
                Some((zero_type, _)) => {
                    let access = builder.input(element_type(zero_type)?, first + 2);
                    let zero_point = builder.kernel.load(access);
                    let zero_point = builder.convert(zero_point, ElementType::F32);
                    builder.kernel.binary(BinaryOp::Sub, value, zero_point)
                }
                None => value,
            };
            let mut weight = builder.kernel.binary(BinaryOp::Mul, centered, scale);
            for rounded in [Some(output), rounded].into_iter().flatten() {
                let storage = element_type(rounded)?;
                let narrowed = builder.kernel.cast(storage, weight);
                weight = builder.convert(narrowed, storage.compute());
            }
            Ok(builder.convert(weight, element.compute()))
        }
        Weight::Ggml {
            format,
            output,
            rounded,
            ..
        } => {
            let columns =
                ggml_columns.ok_or_else(|| Error::missing_input("cuda matmul ggml columns"))?;
            let mut weight = ggml::ggml_weight(builder, format, columns)?;
            for rounded in [Some(output), rounded].into_iter().flatten() {
                let storage = element_type(rounded)?;
                let narrowed = builder.kernel.cast(storage, weight);
                weight = builder.convert(narrowed, storage.compute());
            }
            Ok(builder.convert(weight, element.compute()))
        }
    }
}

/// The fewest blocks a default tensor-core tile gives the GPU: smaller tiles read the weight more often, so they are worth it only below about one block per multiprocessor.
/// No reference gives this count; it was measured on one GPU.
const MMA_BLOCKS: PerMultiprocessor = PerMultiprocessor::new(8, 5);

/// The most shared memory the default tensor-core tile of a matmul takes; larger tiles leave fewer blocks on each multiprocessor, so only tuning chooses them.
const MMA_DEFAULT_SHARED_BYTES: u64 = STATIC_SHARED_BYTES;

/// The fewest rows a product of a dequantized weight runs on tensor cores for; fewer rows read the weight as dot products, decoding each weight once a row.
pub const DEQUANTIZED_MMA_ROWS: u64 = 9;

/// The most blocks a tensor-core product of a dequantized weight splits its contraction to reach: a few blocks leave each multiprocessor waiting on one fill at a time, and splits give it several, at the cost of adding their sums.
/// No reference gives this count; it was measured on one GPU.
const MMA_SPLIT_BLOCKS: PerMultiprocessor = PerMultiprocessor::new(32, 5);

/// Returns the default schedule of a matmul: tensor cores for products of half-precision factors that fill their tiles, and otherwise, for contractions of at least 256 points, a warp per output with the widest vectors and parallel tiles that share the weight across rows and the inputs across columns, which the decoder benchmark's linears ran fastest under, and otherwise the row default.
fn matmul_schedule(builder: &DomainKernel, dequantized: bool, gpu: Gpu) -> Schedule {
    let (mma_blocks, split_blocks) = (gpu.count(MMA_BLOCKS), gpu.count(MMA_SPLIT_BLOCKS));
    // Products of half-precision factors with at least 16 rows and columns run on tensor cores, in the largest tiles that still give the GPU `MMA_BLOCKS` blocks, or the smallest tiles.
    // A dequantized weight costs its decoding more than the product, so its tile spans every row, up to 128, and each block decodes its columns once.
    if gpu.tensor_cores
        && let Some(contraction) = FusedContraction::of(&builder.kernel)
        && let Ok(sizes) = size_values(&builder.kernel, &builder.bindings.sizes)
    {
        let extent = |axis: AxisId| sizes[builder.kernel.axes[axis.0].extent.0];
        let (rows, columns) = (extent(contraction.rows), extent(contraction.columns));
        let batch = contraction
            .batch
            .iter()
            .map(|&axis| extent(axis))
            .product::<u64>();
        let blocks = |(m, n): (u32, u32)| {
            batch * rows.div_ceil(u64::from(m)) * columns.div_ceil(u64::from(n))
        };
        let depth_tiles = contraction
            .reduced
            .iter()
            .map(|&axis| extent(axis))
            .product::<u64>()
            .div_ceil(64);
        let fits = |(m, n): (u32, u32)| {
            let schedule = Schedule::Mma {
                m,
                n,
                k: 64,
                splits: 1,
            };
            schedule
                .launch(&builder.kernel, &builder.bindings.sizes)
                .is_ok()
                && schedule.shared_bytes(&builder.kernel) <= MMA_DEFAULT_SHARED_BYTES
        };
        let tile = if dequantized && rows >= DEQUANTIZED_MMA_ROWS && columns >= 32 {
            // The tallest tiles up to every row, and of those the widest that still give `MMA_BLOCKS` blocks, or the narrowest; shorter tiles when none fits in shared memory.
            let tallest = [16, 32, 64, 128]
                .into_iter()
                .find(|&m| u64::from(m) >= rows)
                .unwrap_or(128);
            [128, 64, 32, 16]
                .into_iter()
                .filter(|&m| m <= tallest)
                .find_map(|m| {
                    let fitting = [128, 64, 32]
                        .into_iter()
                        .filter(|&n| fits((m, n)))
                        .collect::<Vec<_>>();
                    fitting
                        .iter()
                        .copied()
                        .find(|&n| blocks((m, n)) >= mma_blocks)
                        .or_else(|| fitting.last().copied())
                        .map(|n| (m, n))
                })
        } else if dequantized {
            None
        } else if rows >= 16 && columns >= 16 {
            let tiles = [
                (128, 128),
                (64, 128),
                (128, 64),
                (64, 64),
                (32, 64),
                (64, 32),
                (32, 32),
            ];
            let fitting = tiles
                .into_iter()
                .filter(|&tile| fits(tile))
                .collect::<Vec<_>>();
            fitting
                .iter()
                .copied()
                .find(|&tile| blocks(tile) >= mma_blocks)
                .or_else(|| fitting.last().copied())
        } else {
            None
        };
        if let Some((m, n)) = tile {
            let splits = if dequantized {
                [8, 4, 2]
                    .into_iter()
                    .find(|&splits| {
                        blocks((m, n)) * u64::from(splits) <= split_blocks
                            && depth_tiles >= MMA_SPLIT_TILES * u64::from(splits)
                    })
                    .unwrap_or(1)
            } else {
                1
            };
            return Schedule::Mma {
                m,
                n,
                k: 64,
                splits,
            };
        }
    }

    if builder.count(AxisKind::Reduction) < 256.0 {
        return row_schedule(builder);
    }

    let vector = reduction_vector(&builder.kernel, 16);
    [[4, 4], [4, 2], [2, 4], [4, 1], [2, 2], [2, 1], [1, 1]]
        .into_iter()
        .map(|tiles| Schedule::Warps {
            threads: 128,
            vector,
            lanes: 32,
            tiles,
        })
        .find(|schedule| {
            schedule
                .launch(&builder.kernel, &builder.bindings.sizes)
                .is_ok()
        })
        .unwrap_or_else(|| row_schedule(builder))
}
