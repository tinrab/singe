// A matmul of a few rows against a linear layer's weight as dot products, `[m, k] × [n, k]ᵀ`, after vLLM's `_ll_bf16_dotprod.py` and `_skinny_gemm.py`, FlashInfer's `dense_bf16_gemm_direct.py`, and `csrc/fp32_router_gemm.cu`: the weight is read once, a few lanes per output column walking its row a vector per lane, and every row reuses each value it loaded.

use singe_codegen::emit::cuda_c::spelling::{load_expression, store_expression};

use crate::{
    backend::{
        cuda::kernel_plan::source::{
            KernelInput, KernelPlan, KernelPlanner,
            parameters::{DotProductParameters, has_wide_loads},
            writer::KernelWriter,
        },
        kernel_lowering::element_type,
        registry::Operation,
    },
    data_type::DataType,
    error::{Error, Result},
    shape::Shape,
    utility::to_usize,
    value::ValueSpec,
};

// The most rows this kernel takes unless a record chooses it for more.
const DEFAULT_MAX_ROWS: usize = 4;

// The most rows a lane's registers hold running sums for.
const MAX_ROWS: usize = 16;

// Rows times depth in shared memory, at most 48 KiB of `F32`.
const MAX_STAGED: usize = 12 * 1024;

// What this kernel reads, when it can run on these operands.
struct Problem {
    data_type: DataType,
    rows: usize,
    depth: usize,
    columns: usize,
}

impl Problem {
    fn create(lhs: &KernelInput, rhs: &KernelInput) -> Result<Option<Self>> {
        let data_type = lhs.data_type;
        let (left, right) = (
            lhs.layout.shape().dimensions(),
            rhs.layout.shape().dimensions(),
        );
        let (&[ref batch @ .., rows, depth], &[weight_depth, columns]) = (left, right) else {
            return Ok(None);
        };
        let depths_match = weight_depth == depth;
        let leading = batch.iter().product::<i64>();
        let extent = |value: i64| to_usize(value, "cuda dot product extent");
        let (rows, depth, columns) = (extent(leading * rows)?, extent(depth)?, extent(columns)?);
        if !matches!(data_type, DataType::F16 | DataType::Bf16 | DataType::F32)
            || rhs.data_type != data_type
            || !lhs.layout.is_contiguous()
            || rhs.layout.is_contiguous()
            || !rhs.layout.transpose(0, 1)?.is_contiguous()
            || !lhs.layout.storage_offset().is_multiple_of(8)
            || !rhs.layout.storage_offset().is_multiple_of(8)
            || !depths_match
            || rows == 0
            || rows > MAX_ROWS
            || columns == 0
            || depth == 0
            || !depth.is_multiple_of(8)
            || rows * depth > MAX_STAGED
        {
            return Ok(None);
        }
        Ok(Some(Self {
            data_type,
            rows,
            depth,
            columns,
        }))
    }
}

fn vector(data_type: DataType, wide: bool) -> usize {
    let bytes = if wide { 32 } else { 16 };
    bytes / data_type.size_bytes()
}

fn lanes_per_column(vectors: usize) -> usize {
    // llama.cpp's `mmvf.cu` picks the block size that leaves the fewest threads idle in a row's last pass; of 32, 16 and 8 lanes to a column, this takes the one that leaves the fewest lanes idle, the most lanes on a tie.
    // SmolLM2's depth of 576 is 72 vectors, which 32 lanes take in three passes with a quarter of the last one busy, and 8 lanes in nine full ones.
    [32, 16, 8]
        .into_iter()
        .min_by_key(|&lanes| vectors.div_ceil(lanes) * lanes - vectors)
        .unwrap_or(32)
}

impl KernelPlanner {
    // The parameters this kernel may run `lhs × rhs` with, the default first, or none when it cannot run them.
    pub(crate) fn dot_product_candidates(
        &self,
        lhs: &KernelInput,
        rhs: &KernelInput,
    ) -> Result<Vec<DotProductParameters>> {
        let Some(problem) = Problem::create(lhs, rhs)? else {
            return Ok(Vec::new());
        };
        let wide_loads = has_wide_loads(self.context.target)
            && (problem.depth * problem.data_type.size_bytes()).is_multiple_of(32);
        let mut candidates = Vec::new();
        for columns in [8, 4, 16, 2] {
            for wide in [false, true] {
                let lanes = lanes_per_column(problem.depth / vector(problem.data_type, wide));
                if (wide && !wide_loads) || !(columns * lanes).is_multiple_of(32) {
                    continue;
                }

                candidates.push(DotProductParameters {
                    columns,
                    wide_loads: wide,
                    min_blocks: None,
                });
            }
        }

        let default = DotProductParameters::default();
        let lanes = lanes_per_column(problem.depth / vector(problem.data_type, false));
        candidates.extend(
            self.launch_bound_candidates(default.columns * lanes)
                .into_iter()
                .flatten()
                .map(|bound| DotProductParameters {
                    min_blocks: Some(bound),
                    ..default
                }),
        );
        Ok(candidates)
    }

    // Plans `lhs × rhs` as untuned matmuls run it, up to the rows dot products take by default.
    pub(crate) fn default_dot_product(
        &self,
        lhs: &KernelInput,
        rhs: &KernelInput,
    ) -> Result<Option<KernelPlan>> {
        let Some(problem) = Problem::create(lhs, rhs)? else {
            return Ok(None);
        };
        if problem.rows > DEFAULT_MAX_ROWS {
            return Ok(None);
        }
        self.dot_product(lhs, rhs, DotProductParameters::default())
    }

    // Plans `lhs × rhs` as dot products, or returns `None` for operands it does not take: up to `MAX_ROWS` contiguous floating rows of depth `k`, a multiple of eight, against a weight of contiguous `[n, k]` rows.
    pub(crate) fn dot_product(
        &self,
        lhs: &KernelInput,
        rhs: &KernelInput,
        DotProductParameters {
            columns: block_columns,
            wide_loads,
            min_blocks,
        }: DotProductParameters,
    ) -> Result<Option<KernelPlan>> {
        let Some(Problem {
            data_type,
            rows,
            depth,
            columns,
        }) = Problem::create(lhs, rhs)?
        else {
            return Ok(None);
        };
        let wide = wide_loads
            && has_wide_loads(self.context.target)
            && (depth * data_type.size_bytes()).is_multiple_of(32);
        let element = element_type(data_type)?;
        let ty = if data_type == DataType::F32 {
            "float"
        } else {
            "unsigned short"
        };
        let vector = vector(data_type, wide);
        let bytes = vector * data_type.size_bytes();
        let lanes = lanes_per_column(depth / vector);
        let load = |source: &str| load_expression(element, source);
        let (load_row, load_weight) = (load("staged[r * DEPTH + d + e]"), load("raw[e]"));
        let stored = store_expression(element, "sum");
        let threads = u32::try_from(block_columns * lanes)
            .map_err(|_| Error::invalid_argument("cuda dot product threads"))?;
        // A 256-bit load needs its 32-byte alignment, which a weight's own alignment gives or does not, so a lane checks once per column.
        let read = if wide {
            format!(
                "    if (aligned) {{
        unsigned int* words = reinterpret_cast<unsigned int*>(raw);
        const void* address = weight_row + d;
        asm volatile(\"ld.global.v8.u32 {{%0, %1, %2, %3, %4, %5, %6, %7}}, [%8];\\n\" : \"=r\"(words[0]), \"=r\"(words[1]), \"=r\"(words[2]), \"=r\"(words[3]), \"=r\"(words[4]), \"=r\"(words[5]), \"=r\"(words[6]), \"=r\"(words[7]) : \"l\"(address));
    }} else {{
#pragma unroll
        for (int half = 0; half < 2; ++half)
            reinterpret_cast<uint4*>(raw)[half] = *reinterpret_cast<const uint4*>(weight_row + d + half * {half_vector});
    }}",
                half_vector = vector / 2,
            )
        } else {
            "    *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(weight_row + d);"
                .to_owned()
        };
        let aligned = if wide {
            "const bool aligned = (reinterpret_cast<unsigned long long>(weight_row) & 31ULL) == 0ULL;"
        } else {
            ""
        };

        let mut writer = KernelWriter::new();
        writer.min_blocks(min_blocks);
        let a = writer.input(data_type, "rows")?;
        let w = writer.input(data_type, "weight")?;
        let out = writer.output(data_type, "output")?;
        let launch = writer.blocks(columns.div_ceil(block_columns), threads);
        writer.lines(&format!(
            "
constexpr unsigned int DEPTH = {depth}U;
__shared__ __align__(16) {ty} staged[{staged}];
for (unsigned int i = lane; i < {staged}U; i += blockDim.x) staged[i] = {a}[i];
__syncthreads();
// A warp can span several columns, so a lane past the last column reads the first one instead of returning, to take part in the shuffles.
const unsigned int part = lane % {lanes}U;
const unsigned long long column = static_cast<unsigned long long>(blockIdx.x) * {block_columns}ULL + lane / {lanes}U;
const bool valid = column < {columns}ULL;
float sums[{rows}];
#pragma unroll
for (int r = 0; r < {rows}; ++r) sums[r] = 0.0f;
const {ty}* weight_row = {w} + (valid ? column : 0ULL) * DEPTH;
{aligned}
// The depth is a constant, so unrolled, a lane issues all its loads of a column before it waits on the first.
#pragma unroll
for (unsigned int d = part * {vector}U; d < DEPTH; d += {lanes}U * {vector}U) {{
    alignas({bytes}) {ty} raw[{vector}];
{read}
#pragma unroll
    for (int e = 0; e < {vector}; ++e) {{
        const float weight = {load_weight};
#pragma unroll
        for (int r = 0; r < {rows}; ++r) sums[r] += {load_row} * weight;
    }}
}}
#pragma unroll
for (int r = 0; r < {rows}; ++r) {{
    float sum = sums[r];
    for (int offset = {half_lanes}; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (valid && part == 0) {out}[r * {columns}ULL + column] = {stored};
}}",
            staged = rows * depth,
            half_lanes = lanes / 2,
        ));
        let (&[ref leading @ .., _], &[_, output_columns]) = (
            lhs.layout.shape().dimensions(),
            rhs.layout.shape().dimensions(),
        ) else {
            return Err(Error::invalid_argument(
                "cuda dot product operand dimensions",
            ));
        };
        let mut output = leading.to_vec();
        output.push(output_columns);
        let output = ValueSpec::new(data_type, Shape::create(output)?);
        Ok(Some(writer.finish(
            "dot_product",
            launch,
            vec![output],
            &[lhs.clone(), rhs.clone()],
            &[Operation::MatMul],
        )))
    }
}
