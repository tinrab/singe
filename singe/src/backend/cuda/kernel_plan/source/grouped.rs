// Grouped matmuls, as mixture-of-experts layers run them: rows sorted by group, whose group `g` is rows `offsets[g]..offsets[g + 1]`, each times its group's weight.
// Half-precision rows run on tensor cores: a block of a three-dimensional grid of row tiles, column tiles, and groups takes a 64 by 64 tile of one group's rows and the columns, after a first kernel zeroes the output, so rows outside every group stay zero.
// Other floating types, and targets before `sm_80`, take one thread per output element, which finds its row's group by bisecting the offsets.
// Quantized weights, `[groups, columns, contraction]` values with their scales and zero points, decode as either kernel loads them, as `dequantize` computes them and a cast after it rounds them.

use singe_codegen::emit::cuda_c::spelling::{load_expression, store_expression};

use crate::{
    backend::{
        cuda::{
            codegen::CompileRequirements,
            kernel_plan::source::{
                KernelInput, KernelPlan, KernelPlanner,
                parameters::{GroupedParameters, KernelParameters},
                tensor_core::tensor_core_helpers,
                writer::KernelWriter,
            },
            tuning::parameter_key,
        },
        kernel_lowering::element_type,
        registry::{Operation, PackedFormat},
        spec,
    },
    data_type::DataType,
    error::{Error, Result},
    shape::Shape,
    utility::to_usize,
    value::ValueSpec,
};

const TILE: usize = 64;
const PAD: usize = 8;
const THREADS: u32 = 128;

#[derive(Debug, Clone, Copy)]
pub enum GroupedWeights<'a> {
    Plain(&'a KernelInput),
    Decoded(DecodedWeights<'a>),
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedWeights<'a> {
    pub values: &'a KernelInput,
    pub scale: &'a KernelInput,
    pub zero_point: Option<&'a KernelInput>,
    pub block: usize,
    pub packed: Option<PackedFormat>,
    pub output: DataType,
    pub rounded: Option<DataType>,
}

impl GroupedWeights<'_> {
    fn kernel_inputs(&self, input: &KernelInput, offsets: &KernelInput) -> Vec<KernelInput> {
        let mut inputs = vec![input.clone()];
        match self {
            Self::Plain(weights) => inputs.push((*weights).clone()),
            Self::Decoded(decoded) => inputs.extend(
                [decoded.values, decoded.scale]
                    .into_iter()
                    .chain(decoded.zero_point)
                    .cloned(),
            ),
        }

        inputs.push(offsets.clone());
        inputs
    }

    fn key(&self, inputs: &[KernelInput]) -> String {
        match self {
            Self::Plain(_) => parameter_key("grouped_matmul", inputs, ""),
            Self::Decoded(decoded) => parameter_key(
                "dequantize_grouped_matmul",
                inputs,
                &format!(
                    "{} {:?} {:?} {:?}",
                    decoded.block, decoded.packed, decoded.output, decoded.rounded
                ),
            ),
        }
    }

    fn data_type(&self) -> DataType {
        match self {
            Self::Plain(weights) => weights.data_type,
            Self::Decoded(decoded) => decoded.rounded.unwrap_or(decoded.output),
        }
    }

    fn shape(&self) -> Result<Shape> {
        let decoded = match self {
            Self::Plain(weights) => return Ok(weights.layout.shape().clone()),
            Self::Decoded(decoded) => decoded,
        };
        let &[groups, columns, stored] = decoded.values.layout.dimensions() else {
            return Err(Error::invalid_argument(
                "cuda grouped matmul quantized values of rank other than three",
            ));
        };
        let inner = if decoded.packed.is_some() {
            2 * stored
        } else {
            stored
        };
        let block = i64::try_from(decoded.block)
            .ok()
            .filter(|&block| block > 0 && inner % block == 0)
            .ok_or_else(|| {
                Error::invalid_argument(
                    "cuda grouped matmul quantization block must divide the contraction",
                )
            })?;
        let parameters = [groups, columns, inner / block];
        if decoded.scale.layout.dimensions() != parameters
            || decoded
                .zero_point
                .is_some_and(|zero_point| zero_point.layout.dimensions() != parameters)
        {
            return Err(Error::invalid_argument(
                "cuda grouped matmul quantization parameters must hold one per block of each column's contraction",
            ));
        }
        Shape::create([groups, inner, columns])
    }

    const fn name(&self) -> &'static str {
        match self {
            Self::Plain(_) => "grouped_matmul",
            Self::Decoded(_) => "dequantize_grouped_matmul",
        }
    }

    const fn operations(&self) -> &'static [Operation] {
        match self {
            Self::Plain(_) => &[Operation::GroupedMatMul],
            Self::Decoded(_) => &[Operation::Dequantize, Operation::GroupedMatMul],
        }
    }

    fn declare(&self, writer: &mut KernelWriter) -> Result<Vec<String>> {
        match self {
            Self::Plain(weights) => Ok(vec![writer.input(weights.data_type, "weights")?]),
            Self::Decoded(decoded) => {
                let mut names = vec![
                    writer.input(decoded.values.data_type, "values")?,
                    writer.input(decoded.scale.data_type, "scales")?,
                ];
                if let Some(zero_point) = decoded.zero_point {
                    names.push(writer.input(zero_point.data_type, "zero_points")?);
                }
                Ok(names)
            }
        }
    }

    fn value(&self, names: &[String], group: &str, k: &str, column: &str) -> Result<String> {
        let decoded = match self {
            Self::Plain(weights) => {
                let [group_stride, k_stride, column_stride] = strides(weights)?;
                return Ok(load_expression(
                    element_type(weights.data_type)?,
                    &format!(
                        "{}[{}]",
                        names[0],
                        offset(&[
                            (group, group_stride),
                            (k, k_stride),
                            (column, column_stride)
                        ])
                    ),
                ));
            }
            Self::Decoded(decoded) => decoded,
        };
        let at = |input: &KernelInput, name: &str, k: &str| -> Result<String> {
            let [group_stride, column_stride, k_stride] = strides(input)?;
            Ok(format!(
                "{name}[{}]",
                offset(&[
                    (group, group_stride),
                    (column, column_stride),
                    (k, k_stride)
                ])
            ))
        };
        let values = decoded.values.data_type;
        let raw = if decoded.packed.is_some() {
            at(decoded.values, &names[0], &format!("({k}) / 2U"))?
        } else {
            at(decoded.values, &names[0], k)?
        };
        let parameter = format!("({k}) / {}U", decoded.block);
        let scale = load_expression(
            element_type(decoded.scale.data_type)?,
            &at(decoded.scale, &names[1], &parameter)?,
        );
        let zero_point = decoded
            .zero_point
            .map(|zero_point| -> Result<_> {
                Ok((zero_point.data_type, at(zero_point, &names[2], &parameter)?))
            })
            .transpose()?;
        // Unpacked integers subtract an integer zero point exactly before the product; the rest subtract theirs in `F32`.
        let integer = decoded.packed.is_none()
            && values.is_int()
            && zero_point
                .as_ref()
                .is_none_or(|(data_type, _)| data_type.is_int());
        let value = if decoded.packed.is_some() {
            let byte = format!("static_cast<int>(static_cast<unsigned char>({raw}))");
            let code = format!("((({k}) % 2U == 0U) ? ({byte} & 15) : ({byte} >> 4))");
            if values == DataType::I8 {
                format!("static_cast<float>({code} >= 8 ? {code} - 16 : {code})")
            } else {
                format!("static_cast<float>({code})")
            }
        } else if integer {
            let zero = zero_point.as_ref().map_or_else(String::new, |(_, zero)| {
                format!(" - static_cast<int>({zero})")
            });
            format!("static_cast<float>(static_cast<int>({raw}){zero})")
        } else {
            format!(
                "static_cast<float>({})",
                load_expression(element_type(values)?, &raw)
            )
        };
        let centered = match &zero_point {
            Some((data_type, zero)) if !integer => format!(
                "({value} - static_cast<float>({}))",
                load_expression(element_type(*data_type)?, zero)
            ),
            _ => value,
        };
        let mut value = format!("({centered} * static_cast<float>({scale}))");
        for data_type in [Some(decoded.output), decoded.rounded]
            .into_iter()
            .flatten()
        {
            let element = element_type(data_type)?;
            value = load_expression(element, &store_expression(element, &value));
        }
        Ok(value)
    }

    fn bits(&self, names: &[String], group: &str, k: &str, column: &str) -> Result<String> {
        match self {
            Self::Plain(weights) => {
                let [group_stride, k_stride, column_stride] = strides(weights)?;
                Ok(format!(
                    "{}[{}]",
                    names[0],
                    offset(&[
                        (group, group_stride),
                        (k, k_stride),
                        (column, column_stride)
                    ])
                ))
            }
            Self::Decoded(_) => Ok(store_expression(
                element_type(self.data_type())?,
                &self.value(names, group, k, column)?,
            )),
        }
    }
}

fn strides(input: &KernelInput) -> Result<[i64; 3]> {
    input.layout.strides().try_into().map_err(|_| {
        Error::invalid_argument("cuda grouped matmul weights of rank other than three")
    })
}

fn offset(terms: &[(&str, i64)]) -> String {
    terms
        .iter()
        .map(|(index, stride)| format!("static_cast<long long>({index}) * {stride}LL"))
        .collect::<Vec<_>>()
        .join(" + ")
}

impl KernelPlanner {
    // The parameters grouped matmul may run with, the default first.
    pub(crate) fn grouped_candidates(&self) -> Vec<GroupedParameters> {
        let default = GroupedParameters::default();
        let mut candidates = vec![default];
        candidates.extend([16, 64].map(|depth| GroupedParameters {
            depth,
            min_blocks: None,
        }));
        candidates.extend(
            self.launch_bound_candidates(THREADS as usize)
                .into_iter()
                .flatten()
                .map(|bound| GroupedParameters {
                    min_blocks: Some(bound),
                    ..default
                }),
        );
        candidates
    }

    pub(crate) fn grouped_parameters(
        &self,
        input: &KernelInput,
        weights: &GroupedWeights<'_>,
        offsets: &KernelInput,
    ) -> (String, Vec<KernelParameters>) {
        let candidates = if self.is_grouped_on_tensor_cores(input.data_type) {
            self.grouped_candidates()
                .into_iter()
                .map(KernelParameters::Grouped)
                .collect()
        } else {
            Vec::new()
        };
        (
            weights.key(&weights.kernel_inputs(input, offsets)),
            candidates,
        )
    }

    fn is_grouped_on_tensor_cores(&self, data_type: DataType) -> bool {
        matches!(data_type, DataType::F16 | DataType::Bf16) && self.has_tensor_cores()
    }

    pub(crate) fn grouped_matmul(
        &self,
        input: &KernelInput,
        weights: &GroupedWeights<'_>,
        offsets: &KernelInput,
    ) -> Result<KernelPlan> {
        let logical = weights.shape()?;
        let shape = spec::grouped_matmul_shape(
            input.layout.shape(),
            &logical,
            (offsets.layout.shape(), offsets.data_type),
            "cuda grouped matmul",
        )?;
        let data_type = input.data_type;
        if !data_type.is_float()
            || data_type == DataType::F4E2M1
            || weights.data_type() != data_type
            || matches!(weights, GroupedWeights::Decoded(_))
                && !matches!(data_type, DataType::F32 | DataType::F16 | DataType::Bf16)
        {
            return Err(Error::unsupported_data_type("cuda grouped matmul"));
        }

        let extent = |value: i64| to_usize(value, "cuda grouped matmul extent");
        let (&[rows, ..], &[groups, inner, columns, ..]) =
            (input.layout.shape().dimensions(), logical.dimensions())
        else {
            return Err(Error::invalid_argument(
                "cuda grouped matmul input and weight dimensions",
            ));
        };
        let (rows, inner, groups, columns) = (
            extent(rows)?,
            extent(inner)?,
            extent(groups)?,
            extent(columns)?,
        );
        let input_strides = input.layout.strides();
        let geometry = Geometry {
            rows,
            inner,
            groups,
            columns,
            input_strides: [input_strides[0], input_strides[1]],
            weights: *weights,
        };
        let output = ValueSpec::new(data_type, shape);
        let inputs = weights.kernel_inputs(input, offsets);
        if self.is_grouped_on_tensor_cores(data_type) {
            let key = weights.key(&inputs);
            let parameters = match self.tuned_parameters(&key) {
                Some(KernelParameters::Grouped(parameters))
                    if self.grouped_candidates().contains(&parameters) =>
                {
                    parameters
                }
                Some(_) => return Err(Self::stale_parameters(&key)),
                None => GroupedParameters::default(),
            };
            grouped_on_tensor_cores(
                &geometry,
                data_type,
                offsets.data_type,
                output,
                &inputs,
                parameters,
            )
        } else {
            grouped_on_cuda_cores(&geometry, data_type, offsets.data_type, output, &inputs)
        }
    }
}

struct Geometry<'a> {
    rows: usize,
    inner: usize,
    groups: usize,
    columns: usize,
    input_strides: [i64; 2],
    weights: GroupedWeights<'a>,
}

impl Geometry<'_> {
    // The element offset of the rows' value at `row`, `k`, as a C++ expression.
    fn input_at(&self, row: &str, k: &str) -> String {
        let [row_stride, k_stride] = self.input_strides;
        offset(&[(row, row_stride), (k, k_stride)])
    }
}

fn grouped_on_cuda_cores(
    geometry: &Geometry<'_>,
    data_type: DataType,
    offsets_type: DataType,
    output: ValueSpec,
    inputs: &[KernelInput],
) -> Result<KernelPlan> {
    let Geometry {
        rows,
        inner,
        groups,
        columns,
        ..
    } = *geometry;
    let element = element_type(data_type)?;
    let accumulator = if data_type == DataType::F64 {
        "double"
    } else {
        "float"
    };
    let mut writer = KernelWriter::new();
    let values = writer.input(data_type, "rows")?;
    let weights = geometry.weights.declare(&mut writer)?;
    let offsets = writer.input(offsets_type, "offsets")?;
    let result = writer.output(data_type, "output")?;
    let launch = writer.elements(rows * columns);
    let lhs = format!(
        "static_cast<{accumulator}>({})",
        load_expression(
            element,
            &format!("{values}[{}]", geometry.input_at("row", "k"))
        )
    );
    let rhs = format!(
        "static_cast<{accumulator}>({})",
        geometry.weights.value(&weights, "group", "k", "column")?
    );
    let stored = store_expression(element, "sum");
    writer.lines(&format!(
        "
const unsigned long long row = index / {columns}ULL, column = index % {columns}ULL;
// `low` counts the groups that start at or before this row, so the row is in the last of them unless that one ends before it.
unsigned long long low = 0ULL, high = {groups}ULL;
while (low < high) {{
    const unsigned long long middle = (low + high) / 2ULL;
    if (static_cast<long long>({offsets}[middle]) <= static_cast<long long>(row)) low = middle + 1ULL; else high = middle;
}}
const unsigned long long group = low - 1ULL;
{accumulator} sum = 0;
if (low > 0ULL && static_cast<long long>(row) < static_cast<long long>({offsets}[low]))
    for (unsigned long long k = 0; k < {inner}ULL; ++k) sum += {lhs} * {rhs};
{result}[index] = {stored};"
    ));
    Ok(writer.finish(
        geometry.weights.name(),
        launch,
        vec![output],
        inputs,
        geometry.weights.operations(),
    ))
}

fn grouped_on_tensor_cores(
    geometry: &Geometry<'_>,
    data_type: DataType,
    offsets_type: DataType,
    output: ValueSpec,
    inputs: &[KernelInput],
    GroupedParameters { depth, min_blocks }: GroupedParameters,
) -> Result<KernelPlan> {
    let Geometry {
        rows,
        inner,
        groups,
        columns,
        ..
    } = *geometry;
    let kind = if data_type == DataType::F16 {
        "f16"
    } else {
        "bf16"
    };
    let element = element_type(data_type)?;

    // The output starts zeroed, for rows outside every group.
    let mut zero = KernelWriter::new();
    let zeroed = zero.output(data_type, "output")?;
    let launch = zero.elements(rows * columns);
    zero.lines(&format!("{zeroed}[index] = 0;"));
    let zero = zero.finish(
        "grouped_matmul_zero",
        launch,
        vec![output.clone()],
        inputs,
        geometry.weights.operations(),
    );

    let row_tiles = rows.div_ceil(TILE).max(1);
    let column_tiles = columns.div_ceil(TILE).max(1);
    let mut writer = KernelWriter::new();
    writer.require(CompileRequirements::TENSOR_CORES);
    writer.min_blocks(min_blocks);
    let values = writer.input(data_type, "rows")?;
    let weights = geometry.weights.declare(&mut writer)?;
    let offsets = writer.input(offsets_type, "offsets")?;
    let result = writer.output(data_type, "output")?;
    let launch = writer.grid([row_tiles, column_tiles, groups], THREADS)?;
    writer.declare(&tensor_core_helpers(kind));
    let stored = store_expression(element, "accumulated[i][j][r]");
    let lhs = geometry.input_at("row", "k");
    let rhs = geometry.weights.bits(&weights, "group", "k", "column")?;
    let (lhs_row, rhs_row) = (depth + PAD, TILE + PAD);
    writer.lines(&format!(
        "
__shared__ __align__(16) unsigned short lhs_tile[{TILE}][{lhs_row}];
__shared__ __align__(16) unsigned short rhs_tile[{depth}][{rhs_row}];
const unsigned int warp = lane / 32U, warp_lane = lane % 32U;
const unsigned int warp_row = warp / 2U, warp_column = warp % 2U;
const unsigned int row_tile = blockIdx.x, column_tile = blockIdx.y, group = blockIdx.z;
const long long end = static_cast<long long>({offsets}[group + 1U]);
const long long first_row = static_cast<long long>({offsets}[group]) + static_cast<long long>(row_tile) * {TILE}LL;
if (first_row >= end) return;
float accumulated[2][4][4] = {{}};
for (unsigned int first = 0; first < {inner}U; first += {depth}U) {{
    for (unsigned int point = threadIdx.x; point < {TILE}U * {depth}U; point += blockDim.x) {{
        const unsigned int r = point / {depth}U, c = point % {depth}U;
        const long long row = first_row + r;
        const unsigned int k = first + c;
        lhs_tile[r][c] = row < end && k < {inner}U ? {values}[{lhs}] : static_cast<unsigned short>(0);
    }}
    for (unsigned int point = threadIdx.x; point < {depth}U * {TILE}U; point += blockDim.x) {{
        const unsigned int r = point / {TILE}U, c = point % {TILE}U;
        const unsigned int k = first + r, column = column_tile * {TILE}U + c;
        rhs_tile[r][c] = k < {inner}U && column < {columns}U ? {rhs} : static_cast<unsigned short>(0);
    }}
    __syncthreads();
#pragma unroll
    for (unsigned int step = 0; step < {depth}U / 16U; ++step) {{
        unsigned int a[2][4];
#pragma unroll
        for (unsigned int i = 0; i < 2U; ++i) {{
            const unsigned int address = singe_shared_address(&lhs_tile[warp_row * 32U + i * 16U + warp_lane % 16U][step * 16U + (warp_lane / 16U) * 8U]);
            asm volatile(\"ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n\" : \"=r\"(a[i][0]), \"=r\"(a[i][1]), \"=r\"(a[i][2]), \"=r\"(a[i][3]) : \"r\"(address));
        }}
#pragma unroll
        for (unsigned int j = 0; j < 4U; ++j) {{
            unsigned int b[2];
            const unsigned int address = singe_shared_address(&rhs_tile[step * 16U + warp_lane % 16U][warp_column * 32U + j * 8U]);
            asm volatile(\"ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {{%0, %1}}, [%2];\\n\" : \"=r\"(b[0]), \"=r\"(b[1]) : \"r\"(address));
#pragma unroll
            for (unsigned int i = 0; i < 2U; ++i) singe_mma(accumulated[i][j], a[i], b);
        }}
    }}
    __syncthreads();
}}
// Each lane holds rows `warp_lane / 4` and `warp_lane / 4 + 8` of each fragment, at two adjacent columns.
#pragma unroll
for (unsigned int i = 0; i < 2U; ++i)
#pragma unroll
for (unsigned int j = 0; j < 4U; ++j)
#pragma unroll
for (unsigned int r = 0; r < 4U; ++r) {{
    const long long row = first_row + warp_row * 32U + i * 16U + warp_lane / 4U + (r / 2U) * 8U;
    const unsigned int column = column_tile * {TILE}U + warp_column * 32U + j * 8U + (warp_lane % 4U) * 2U + r % 2U;
    if (row < end && column < {columns}U) {result}[static_cast<unsigned long long>(row) * {columns}ULL + column] = {stored};
}}"
    ));
    let mut plan = writer.finish(
        geometry.weights.name(),
        launch,
        vec![output],
        inputs,
        geometry.weights.operations(),
    );
    plan.before = vec![zero.kernel];
    Ok(plan)
}
