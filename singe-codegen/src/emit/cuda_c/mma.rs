// Contractions on tensor cores: an `mma.sync` m16n8k16 main loop for a fused contraction, whose epilogue runs on each accumulated sum.
// The left factor is computed into shared memory as the half-precision values it holds; the right factor is too, or each warp decodes its fragments of it from bytes staged in shared memory.
// A block of four or eight warps covers an `m` by `n` tile of the rows and columns at one point of the other parallel axes, and walks its share of the flat contraction `k` points at a time.

use crate::{
    emit::{
        EmitError,
        cuda_c::{
            Writer,
            spelling::{load_expression, storage_type, store_expression},
        },
    },
    ir::{AxisId, AxisKind, ElementType, Expr, NodeId},
    schedule::{
        contraction::{
            FusedContraction, MMA_STAGES, PAD, STAGED_SLOTS, StagedLoad, TileAxes, cone,
            static_extent, walks_flat,
        },
        mma_warps,
    },
};

// An axis of a tile: a parallel axis, or the flat contraction over the reduction axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileAxis {
    Parallel(AxisId),
    Flat,
}

// The tile one factor fills: its rows and their order in shared memory, each an axis, the tile's points along it, and the index of its first point.
#[derive(Debug, Clone, Copy)]
struct TileFill<'a> {
    factor: NodeId,
    threads: u32,
    tile: &'static str,
    outer: (TileAxis, u32, &'a str),
    inner: (TileAxis, u32, &'a str),
}

impl Writer<'_> {
    pub fn mma_body(&mut self, m: u32, n: u32, k: u32, splits: u32) -> Result<(), EmitError> {
        let contraction = FusedContraction::of(self.kernel).ok_or(EmitError::Unsupported {
            reason: "an mma.sync schedule of a kernel that is not a contraction of half-precision factors",
        })?;
        let FusedContraction {
            sum,
            lhs,
            rhs,
            element,
            ref reduced,
            rows,
            columns,
            ref batch,
        } = contraction;
        let [store] = self.kernel.stores.as_slice() else {
            unreachable!("a fused contraction stores once");
        };
        let ix = self.index;
        let kind = if element == ElementType::F16 {
            "f16"
        } else {
            "bf16"
        };
        let staged = contraction.staged_loads(self.kernel, k);
        let fragments = contraction.decodes_fragments(self.kernel, k);
        // A tile of 16 rows, or one whose warps decode their own fragments, lays its warps along the columns, and others two along each.
        let warps = mma_warps(m, n);
        let warps_across = if m == 16 || fragments { warps } else { 2 };
        let (warp_rows, warp_columns) = (m * warps_across / warps, n / warps_across);
        let threads = 32 * warps;
        let (row_fragments, column_fragments) = (warp_rows / 16, warp_columns / 8);
        let (row_extent, column_extent) = (self.axis_extent(rows), self.axis_extent(columns));
        let depth = format!("({})", self.product(reduced));
        self.source.declare(&format!(
            "
__device__ __forceinline__ unsigned int singe_shared_address(const void* pointer) {{
    return static_cast<unsigned int>(__cvta_generic_to_shared(pointer));
}}
// Copies 16 bytes from global to shared memory without waiting for them.
__device__ __forceinline__ void singe_copy_async(unsigned int destination, const void* source) {{
    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(destination), \"l\"(source));
}}
// Rounds two values to the factors' half-precision type to nearest even, `low` in the low half.
__device__ __forceinline__ unsigned int singe_pack(float low, float high) {{
    unsigned int bits;
    asm(\"cvt.rn.{kind}x2.f32 %0, %1, %2;\" : \"=r\"(bits) : \"f\"(high), \"f\"(low));
    return bits;
}}
__device__ __forceinline__ void singe_mma(float* accumulator, const unsigned int* a, const unsigned int* b) {{
    asm volatile(
        \"mma.sync.aligned.m16n8k16.row.col.f32.{kind}.{kind}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"
        : \"+f\"(accumulator[0]), \"+f\"(accumulator[1]), \"+f\"(accumulator[2]), \"+f\"(accumulator[3])
        : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b[0]), \"r\"(b[1]));
}}"
        ));
        let rhs_by_column = contraction.rhs_by_column(self.kernel);
        let lhs_row = k + PAD;
        let (rhs_rows, rhs_row) = if rhs_by_column {
            (n, k + PAD)
        } else {
            (k, n + PAD)
        };
        // The tiles take dynamic shared memory, of the size `FusedContraction::shared_bytes` gives, in this order; each array's bytes are a multiple of 16.
        // A block that decodes fragments keeps no tile of the right factor, and a slot of the left factor's tile beside each slot of staged bytes.
        let (lhs_stages, rhs_bytes) = if fragments {
            (STAGED_SLOTS, 0)
        } else {
            (MMA_STAGES, MMA_STAGES * rhs_rows * rhs_row * 2)
        };
        let lhs_bytes = lhs_stages * m * lhs_row * 2;
        self.source.lines(&format!(
            "
extern __shared__ __align__(16) unsigned char mma_shared[];
unsigned short (*const lhs_stages)[{m}][{lhs_row}] = reinterpret_cast<unsigned short (*)[{m}][{lhs_row}]>(mma_shared);"
        ));
        if !fragments {
            self.source.lines(&format!(
                "unsigned short (*const rhs_stages)[{rhs_rows}][{rhs_row}] = reinterpret_cast<unsigned short (*)[{rhs_rows}][{rhs_row}]>(mma_shared + {lhs_bytes}U);"
            ));
        }

        let mut offset = lhs_bytes + rhs_bytes;
        for (index, load) in staged.iter().enumerate() {
            let bytes = 16 * load.chunks;
            self.source.lines(&format!(
                "unsigned char (*const staged{index})[{n}][{bytes}] = reinterpret_cast<unsigned char (*)[{n}][{bytes}]>(mma_shared + {offset}U);"
            ));
            offset += STAGED_SLOTS * n * bytes;
        }

        self.source.lines(&format!(
            "
const unsigned int warp = threadIdx.x / 32U, lane = threadIdx.x % 32U;
const unsigned int warp_row = warp / {warps_across}U, warp_column = warp % {warps_across}U;
const {ix} column_tiles = ({column_extent} + {n}U - 1U) / {n}U;
const {ix} row_tiles = ({row_extent} + {m}U - 1U) / {m}U;
const {ix} tile = static_cast<{ix}>(blockIdx.x) / {splits}U;
const unsigned int split = blockIdx.x % {splits}U;
const {ix} column_tile = tile % column_tiles;
const {ix} row_tile = tile / column_tiles % row_tiles;
const {ix} batch_point = tile / column_tiles / row_tiles;
// Each split takes a run of whole tiles of the contraction.
const {ix} depth_tiles = ({depth} + {k}U - 1U) / {k}U;
const {ix} begin = depth_tiles * split / {splits}U * {k}U;
const {ix} end = min(depth_tiles * (split + 1U) / {splits}U * {k}U, {depth});"
        ));
        if !batch.is_empty() {
            self.decompose("batch_point", batch);
        }

        self.source.lines(&format!(
            "
float accumulated[{row_fragments}][{column_fragments}][4] = {{}};"
        ));
        let row_base = format!("row_tile * {m}U");
        let column_base = format!("column_tile * {n}U");
        let lhs_tile = TileFill {
            factor: lhs,
            threads,
            tile: "lhs_tile",
            outer: (TileAxis::Parallel(rows), m, row_base.as_str()),
            inner: (TileAxis::Flat, k, "first"),
        };
        if fragments {
            self.fragment_loop(
                &contraction,
                &lhs_tile,
                &staged,
                (n, k, threads),
                (row_fragments, warp_columns),
                &depth,
            );
        } else {
            // Two stages of tiles: while tensor cores multiply one, the next one fills, its plain contiguous loads copied asynchronously.
            // Staged loads copy their bytes two tiles ahead into slots of their own, so a fill decodes bytes already in shared memory.
            if !staged.is_empty() {
                self.source.lines(&format!(
                    "
const auto stage_bytes = [&](const {ix} first) {{
if (first < end) {{
const unsigned int slot = (first / {k}U) % {STAGED_SLOTS}U;"
                ));
                self.decompose_named("first", &self.tile_names(reduced, "t"));
                for (index, load) in staged.iter().enumerate() {
                    self.stage_copy(index, *load, columns, (n, threads), &column_base);
                }

                self.source.lines(
                    "
}
asm volatile(\"cp.async.commit_group;\\n\" ::);
};",
                );
            }

            self.source.lines(&format!(
                "
const auto fill = [&](const {ix} first, const unsigned int stage) {{
unsigned short (*lhs_tile)[{lhs_row}] = lhs_stages[stage];
unsigned short (*rhs_tile)[{rhs_row}] = rhs_stages[stage];"
            ));
            if !staged.is_empty() {
                self.source.lines(&format!(
                    "
asm volatile(\"cp.async.wait_group 2;\\n\" ::);
__syncthreads();
const unsigned int slot = (first / {k}U) % {STAGED_SLOTS}U;"
                ));
                self.decompose_named("first", &self.tile_names(reduced, "t"));
            }

            let rhs_tile = if rhs_by_column {
                TileFill {
                    factor: rhs,
                    threads,
                    tile: "rhs_tile",
                    outer: (TileAxis::Parallel(columns), n, column_base.as_str()),
                    inner: (TileAxis::Flat, k, "first"),
                }
            } else {
                TileFill {
                    factor: rhs,
                    threads,
                    tile: "rhs_tile",
                    outer: (TileAxis::Flat, k, "first"),
                    inner: (TileAxis::Parallel(columns), n, column_base.as_str()),
                }
            };
            self.fill_tile(&lhs_tile, element, reduced, &depth, &[]);
            // With staged loads, the left tile's copies commit in a group of their own, so that waiting for them leaves the bytes staged for later tiles in flight.
            // A fill then finds its staged bytes behind two later groups, and the loop its left tile behind three; the prologue's empty group keeps those counts for the first fill.
            if !staged.is_empty() {
                self.source
                    .line("asm volatile(\"cp.async.commit_group;\\n\" ::);");
            }

            self.fill_tile(&rhs_tile, element, reduced, &depth, &staged);
            let (prefetch, prologue, pending) = if staged.is_empty() {
                (
                    "asm volatile(\"cp.async.commit_group;\\n\" ::);".to_owned(),
                    String::new(),
                    1,
                )
            } else {
                (
                    format!("stage_bytes(first + {}U);", 2 * k),
                    format!(
                        "stage_bytes(begin);\nstage_bytes(begin + {k}U);\nasm volatile(\"cp.async.commit_group;\\n\" ::);\n"
                    ),
                    3,
                )
            };
            self.source.lines(&format!(
                "
{prefetch}
}};
{prologue}fill(begin, 0U);
unsigned int stage = 0U;
for ({ix} first = begin; first < end; first += {k}U, stage ^= 1U) {{
if (first + {k}U < end) {{
    fill(first + {k}U, stage ^ 1U);
    asm volatile(\"cp.async.wait_group {pending};\\n\" ::);
}} else {{
    asm volatile(\"cp.async.wait_group 0;\\n\" ::);
}}
__syncthreads();
unsigned short (*lhs_tile)[{lhs_row}] = lhs_stages[stage];
unsigned short (*rhs_tile)[{rhs_row}] = rhs_stages[stage];"
            ));
            let rhs_fragment = if rhs_by_column {
                format!(
                "        const unsigned int address = singe_shared_address(&rhs_tile[warp_column * {warp_columns}U + j * 8U + lane % 8U][step * 16U + ((lane / 8U) % 2U) * 8U]);
        asm volatile(\"ldmatrix.sync.aligned.x2.m8n8.shared.b16 {{%0, %1}}, [%2];\\n\" : \"=r\"(b[0]), \"=r\"(b[1]) : \"r\"(address));"
            )
            } else {
                format!(
                "        const unsigned int address = singe_shared_address(&rhs_tile[step * 16U + lane % 16U][warp_column * {warp_columns}U + j * 8U]);
        asm volatile(\"ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {{%0, %1}}, [%2];\\n\" : \"=r\"(b[0]), \"=r\"(b[1]) : \"r\"(address));"
            )
            };
            self.source.lines(&format!(
            "
#pragma unroll
for (unsigned int step = 0; step < {steps}U; ++step) {{
    unsigned int a[{row_fragments}][4];
#pragma unroll
    for (unsigned int i = 0; i < {row_fragments}U; ++i) {{
        const unsigned int address = singe_shared_address(&lhs_tile[warp_row * {warp_rows}U + i * 16U + lane % 16U][step * 16U + (lane / 16U) * 8U]);
        asm volatile(\"ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n\" : \"=r\"(a[i][0]), \"=r\"(a[i][1]), \"=r\"(a[i][2]), \"=r\"(a[i][3]) : \"r\"(address));
    }}
#pragma unroll
    for (unsigned int j = 0; j < {column_fragments}U; ++j) {{
        unsigned int b[2];
{rhs_fragment}
#pragma unroll
        for (unsigned int i = 0; i < {row_fragments}U; ++i) singe_mma(accumulated[i][j], a[i], b);
    }}
}}
__syncthreads();
}}",
            steps = k / 16,
        ));
        }

        self.source.lines(&format!(
            "{gather}
// Each lane holds rows `lane / 4` and `lane / 4 + 8` of each fragment, at two adjacent columns.
#pragma unroll
for (unsigned int i = 0; i < {row_fragments}U; ++i)
#pragma unroll
for (unsigned int j = 0; j < {column_fragments}U; ++j)
#pragma unroll
for (unsigned int r = 0; r < 4U; ++r) {{
    const {ix} a{rows} = row_tile * {m}U + warp_row * {warp_rows}U + i * 16U + lane / 4U + (r / 2U) * 8U;
    const {ix} a{columns} = column_tile * {n}U + warp_column * {warp_columns}U + j * 8U + (lane % 4U) * 2U + r % 2U;
    if (a{rows} < {row_extent} && a{columns} < {column_extent}) {{
        const float v{sum} = accumulated[i][j][r];",
            gather = Self::gather_splits(m, n, splits, row_fragments * column_fragments * 4, threads),
            rows = rows.0,
            columns = columns.0,
            sum = sum.0,
        ));
        for node in cone(self.kernel, store.value, Some(sum)) {
            let expression = self.expression(node);
            self.define(node, &expression);
        }

        let write = self.write(store);
        self.source.lines(&format!(
            "
        {write}
    }}
}}"
        ));
        Ok(())
    }

    // Emits the loop of a block that decodes the right factor into fragments, which `FusedContraction::decodes_fragments` allows.
    // Each tile's staged bytes and left tile copy two tiles ahead, into the slot the tile before last left, so one barrier a tile both publishes a tile and frees a slot.
    // Each lane decodes the four values of its fragment of each step, two consecutive pairs along the contraction eight apart, in its fragment's column, and multiplies them with every row fragment of the tile.
    // What depends on none of the reduction axes the tile moves through is computed once a tile, and the rest once a value.
    fn fragment_loop(
        &mut self,
        contraction: &FusedContraction,
        lhs_tile: &TileFill<'_>,
        staged: &[StagedLoad],
        (n, k, threads): (u32, u32, u32),
        (row_fragments, warp_columns): (u32, u32),
        depth: &str,
    ) {
        let ix = self.index;
        let FusedContraction {
            rhs,
            element,
            ref reduced,
            columns,
            ..
        } = *contraction;
        let lhs_row = k + PAD;
        let column_base = format!("column_tile * {n}U");
        let column_extent = self.axis_extent(columns);
        let tile_names = self.tile_names(reduced, "t");
        self.source.lines(&format!(
            "
const auto prefetch = [&](const {ix} first) {{
if (first < end) {{
const unsigned int slot = (first / {k}U) % {STAGED_SLOTS}U;"
        ));
        self.decompose_named("first", &tile_names);
        for (index, load) in staged.iter().enumerate() {
            self.stage_copy(index, *load, columns, (n, threads), &column_base);
        }

        self.line(&format!(
            "unsigned short (*lhs_tile)[{lhs_row}] = lhs_stages[slot];"
        ));
        self.fill_tile(lhs_tile, element, reduced, depth, &[]);
        self.source.lines(&format!(
            "
}}
asm volatile(\"cp.async.commit_group;\\n\" ::);
}};
prefetch(begin);
prefetch(begin + {k}U);
for ({ix} first = begin; first < end; first += {k}U) {{
asm volatile(\"cp.async.wait_group 1;\\n\" ::);
__syncthreads();
prefetch(first + {ahead}U);
const unsigned int slot = (first / {k}U) % {STAGED_SLOTS}U;",
            ahead = 2 * k,
        ));
        self.decompose_named("first", &tile_names);
        let Some(TileAxes {
            whole,
            spanned,
            points,
        }) = contraction.tile_axes(self.kernel, k)
        else {
            unreachable!("a block decodes fragments only where the tiles cover the contraction");
        };
        let moves = |axis: AxisId| whole.contains(&axis) || Some(axis) == spanned;
        self.source.lines(&format!(
            "
unsigned short (*lhs_tile)[{lhs_row}] = lhs_stages[slot];
unsigned int b[{column_fragments}][{steps}][2] = {{}};
#pragma unroll
for (unsigned int j = 0; j < {column_fragments}U; ++j) {{
    const unsigned int outer = warp_column * {warp_columns}U + j * 8U + lane / 4U;
    const {ix} a{column} = {column_base} + outer;
    if (a{column} < {column_extent}) {{",
            steps = k / 16,
            column_fragments = warp_columns / 8,
            column = columns.0,
        ));
        for axis in reduced.iter().filter(|&&axis| !moves(axis)) {
            self.line(&format!("const {ix} a{0} = t{0};", axis.0));
        }

        self.stage_skews(staged);
        let (fixed, moving): (Vec<NodeId>, Vec<NodeId>) = cone(self.kernel, rhs, None)
            .into_iter()
            .partition(|node| !self.domains[node.0].iter().any(|&axis| moves(axis)));
        for node in fixed {
            self.define_filled(node, staged);
        }

        // A value's point within the tile is exact arithmetic on constants and the lane, so values sharing a block share what the compiler derives from it.
        self.source.lines(&format!(
            "
    float values[{values}];
#pragma unroll
    for (unsigned int item = 0; item < {values}U; ++item) {{
    const unsigned int inner = (lane % 4U) * 2U + (item / 4U) * 16U + (item / 2U % 2U) * 8U + item % 2U;",
            values = k / 4,
        ));
        if let Some(axis) = spanned {
            self.line(&format!(
                "const {ix} a{0} = t{0} + inner / {points}U;",
                axis.0
            ));
        }

        let names = whole
            .iter()
            .map(|axis| (format!("a{}", axis.0), self.axis_extent(*axis)))
            .collect::<Vec<_>>();
        if !names.is_empty() {
            self.line(&format!("const unsigned int within = inner % {points}U;"));
            self.decompose_named("within", &names);
        }

        for node in moving {
            self.define_filled(node, staged);
        }

        self.source.lines(&format!(
            "
    values[item] = v{rhs};
    }}
#pragma unroll
    for (unsigned int step = 0; step < {steps}U; ++step) {{
        b[j][step][0] = singe_pack(values[step * 4U], values[step * 4U + 1U]);
        b[j][step][1] = singe_pack(values[step * 4U + 2U], values[step * 4U + 3U]);
    }}
    }}
}}
#pragma unroll
for (unsigned int step = 0; step < {steps}U; ++step) {{
#pragma unroll
    for (unsigned int i = 0; i < {row_fragments}U; ++i) {{
        unsigned int a[4];
        const unsigned int address = singe_shared_address(&lhs_tile[i * 16U + lane % 16U][step * 16U + (lane / 16U) * 8U]);
        asm volatile(\"ldmatrix.sync.aligned.x4.m8n8.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n\" : \"=r\"(a[0]), \"=r\"(a[1]), \"=r\"(a[2]), \"=r\"(a[3]) : \"r\"(address));
#pragma unroll
        for (unsigned int j = 0; j < {column_fragments}U; ++j) singe_mma(accumulated[i][j], a, b[j][step]);
    }}
}}
}}",
            column_fragments = warp_columns / 8,
            rhs = rhs.0,
            steps = k / 16,
        ));
    }

    // Returns the code by which each block of several splits stores its sums in the scratch buffer, and the last block of its tile to arrive adds every split's sums in split order, whichever block it is, and goes on to write the tile while the rest return.
    // The last block sets the tile's arrival count back to zero, so the next launch finds the buffer as it started.
    fn gather_splits(m: u32, n: u32, splits: u32, sums: u32, threads: u32) -> String {
        if splits == 1 {
            return String::new();
        }

        format!(
            "
float* const partials = reinterpret_cast<float*>(scratch);
unsigned int* const arrivals = reinterpret_cast<unsigned int*>(scratch + static_cast<unsigned long long>(gridDim.x) * {bytes}ULL);
#pragma unroll
for (unsigned int index = 0; index < {sums}U; ++index)
    __stcg(&partials[(static_cast<unsigned long long>(blockIdx.x) * {sums}U + index) * {threads}U + threadIdx.x], (&accumulated[0][0][0])[index]);
__threadfence();
__syncthreads();
// The tiles are done with, so their first word holds the arrival.
unsigned int& arrived = *reinterpret_cast<unsigned int*>(&lhs_stages[0][0][0]);
if (threadIdx.x == 0U) arrived = atomicAdd(&arrivals[tile], 1U);
__syncthreads();
if (arrived != {splits}U - 1U) return;
__threadfence();
#pragma unroll
for (unsigned int index = 0; index < {sums}U; ++index) {{
    float sum = 0.0f;
    for (unsigned int other = 0; other < {splits}U; ++other)
        sum += __ldcg(&partials[((static_cast<unsigned long long>(tile) * {splits}U + other) * {sums}U + index) * {threads}U + threadIdx.x]);
    (&accumulated[0][0][0])[index] = sum;
}}
if (threadIdx.x == 0U) arrivals[tile] = 0U;",
            bytes = m * n * 4,
        )
    }

    // Emits the loop that fills one stage of a factor's tile with the half-precision values of the factor at each of its points.
    fn fill_tile(
        &mut self,
        fill: &TileFill<'_>,
        element: ElementType,
        reduced: &[AxisId],
        depth: &str,
        staged: &[StagedLoad],
    ) {
        let TileFill {
            factor,
            threads,
            tile,
            outer: (outer_axis, outer, outer_base),
            inner: (inner_axis, inner, inner_base),
        } = *fill;
        let nodes = cone(self.kernel, factor, None);
        // A factor that is one load of the half-precision operand, contiguous along the tile's rows, copies runs of eight values, 16 bytes, as they are.
        let copied = match nodes.as_slice() {
            &[node] => match &self.kernel.nodes[node.0].expr {
                Expr::Load(access)
                    if access.indirect.is_empty()
                        && self.kernel.operands[access.operand.0].element == element
                        && match inner_axis {
                            TileAxis::Flat => walks_flat(self.kernel, access, reduced),
                            TileAxis::Parallel(axis) => self.walks_contiguously(access, axis),
                        }
                        && !match outer_axis {
                            TileAxis::Flat => false,
                            TileAxis::Parallel(axis) => self.walks_contiguously(access, axis),
                        } =>
                {
                    Some(access.clone())
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(access) = copied {
            self.source.lines(&format!(
                "
for (unsigned int run = threadIdx.x; run < {runs}U; run += {threads}U) {{
    const unsigned int outer = run / {run_width}U, inner = (run % {run_width}U) * 8U;",
                runs = outer * inner / 8,
                run_width = inner / 8,
            ));
            let (outer_index, outer_extent) =
                self.tile_index(outer_axis, outer_base, "outer", reduced, depth);
            let (inner_index, inner_extent) =
                self.tile_index(inner_axis, inner_base, "inner", reduced, depth);
            let operand = access.operand.0;
            let offset = self.offset(&access);
            self.source.lines(&format!(
                "
    const unsigned short* source = o{operand} + ({offset});
    if ({outer_index} < {outer_extent} && {inner_index} + 7U < {inner_extent} && (reinterpret_cast<unsigned long long>(source) & 15ULL) == 0ULL) {{
        singe_copy_async(singe_shared_address(&{tile}[outer][inner]), source);
    }} else {{
        for (unsigned int item = 0; item < 8U; ++item)
            {tile}[outer][inner + item] = {outer_index} < {outer_extent} && {inner_index} + item < {inner_extent} ? source[item] : static_cast<unsigned short>(0);
    }}
}}"
            ));
            return;
        }

        if inner_axis == TileAxis::Flat
            && let Some(varying) = self.run_axes(reduced)
        {
            self.fill_runs(fill, &nodes, element, reduced, depth, &varying, staged);
            return;
        }

        // Other factors are computed, consecutive threads on consecutive points along the axis their loads walk contiguously, so they coalesce.
        let outer_fastest = match outer_axis {
            TileAxis::Parallel(axis) => self.loads_contiguously(&nodes, axis),
            TileAxis::Flat => reduced
                .last()
                .is_some_and(|&axis| self.loads_contiguously(&nodes, axis)),
        } && !match inner_axis {
            TileAxis::Parallel(axis) => self.loads_contiguously(&nodes, axis),
            TileAxis::Flat => reduced
                .last()
                .is_some_and(|&axis| self.loads_contiguously(&nodes, axis)),
        };
        let (outer_position, inner_position) = if outer_fastest {
            (format!("point % {outer}U"), format!("point / {outer}U"))
        } else {
            (format!("point / {inner}U"), format!("point % {inner}U"))
        };
        self.source.lines(&format!(
            "
#pragma unroll 4
for (unsigned int point = threadIdx.x; point < {count}U; point += {threads}U) {{
    const unsigned int outer = {outer_position}, inner = {inner_position};",
            count = outer * inner,
        ));
        let (outer_index, outer_extent) =
            self.tile_index(outer_axis, outer_base, "outer", reduced, depth);
        let (inner_index, inner_extent) =
            self.tile_index(inner_axis, inner_base, "inner", reduced, depth);
        self.source.lines(&format!(
            "
    unsigned short bits = 0;
    if ({outer_index} < {outer_extent} && {inner_index} < {inner_extent}) {{"
        ));
        self.stage_skews(staged);
        for &node in &nodes {
            self.define_filled(node, staged);
        }

        self.source.lines(&format!(
            "
        bits = {};
    }}
    {tile}[outer][inner] = bits;
}}",
            store_expression(element, &format!("v{}", factor.0))
        ));
    }

    // Emits a fill whose threads each compute a run of eight points along the contraction and store them in one 16-byte write.
    // Only the `varying` reduction axes move inside a run, so what depends on none of them, such as a quantized block's scale, is computed once a run.
    fn fill_runs(
        &mut self,
        fill: &TileFill<'_>,
        nodes: &[NodeId],
        element: ElementType,
        reduced: &[AxisId],
        depth: &str,
        varying: &[AxisId],
        staged: &[StagedLoad],
    ) {
        let ix = self.index;
        let TileFill {
            factor,
            threads,
            tile,
            outer: (outer_axis, outer, outer_base),
            inner: (_, inner, inner_base),
        } = *fill;
        self.source.lines(&format!(
            "
for (unsigned int run = threadIdx.x; run < {runs}U; run += {threads}U) {{
    const unsigned int outer = run / {run_width}U, inner = (run % {run_width}U) * 8U;",
            runs = outer * inner / 8,
            run_width = inner / 8,
        ));
        let (outer_index, outer_extent) =
            self.tile_index(outer_axis, outer_base, "outer", reduced, depth);
        let (inner_index, inner_extent) =
            self.tile_index(TileAxis::Flat, inner_base, "inner", reduced, depth);
        self.source.lines(&format!(
            "
    __align__(16) unsigned short bits[8] = {{}};
    if ({outer_index} < {outer_extent} && {inner_index} < {inner_extent}) {{"
        ));
        let (fixed, moving): (Vec<NodeId>, Vec<NodeId>) = nodes.iter().partition(|node| {
            !self.domains[node.0]
                .iter()
                .any(|axis| varying.contains(axis))
        });
        self.stage_skews(staged);
        for node in fixed {
            self.define_filled(node, staged);
        }

        self.source.lines(&format!(
            "
#pragma unroll
        for (unsigned int item = 0; item < 8U; ++item) {{
        const {ix} within = {inner_index} % ({}) + item;",
            self.product(varying)
        ));
        self.decompose("within", varying);
        for node in moving {
            self.define_filled(node, staged);
        }

        self.source.lines(&format!(
            "
        bits[item] = {};
        }}
    }}
    *reinterpret_cast<uint4*>(&{tile}[outer][inner]) = *reinterpret_cast<const uint4*>(bits);
}}",
            store_expression(element, &format!("v{}", factor.0))
        ));
    }

    // Defines the indices of point `position` of a tile along `axis`, counted from `base`, and returns the index to check and its bound.
    fn tile_index(
        &mut self,
        axis: TileAxis,
        base: &str,
        position: &str,
        reduced: &[AxisId],
        depth: &str,
    ) -> (String, String) {
        let ix = self.index;
        match axis {
            TileAxis::Parallel(axis) => {
                self.line(&format!("const {ix} a{} = {base} + {position};", axis.0));
                (format!("a{}", axis.0), self.axis_extent(axis))
            }
            TileAxis::Flat => {
                self.line(&format!("const {ix} flat = {base} + {position};"));
                self.decompose("flat", reduced);
                ("flat".to_owned(), depth.to_owned())
            }
        }
    }

    // The innermost reduction axes a run of eight points along the flat contraction moves through, when their static extents multiply to a multiple of eight, so that no run crosses into the next of their blocks.
    fn run_axes(&self, reduced: &[AxisId]) -> Option<Vec<AxisId>> {
        let mut points = 1;
        for (position, &axis) in reduced.iter().enumerate().rev() {
            points *= static_extent(self.kernel, axis)?;
            if points >= 8 {
                return (points % 8 == 0).then(|| reduced[position..].to_vec());
            }
        }
        None
    }

    // Returns the names a tile's first point gives each reduction axis, beside its extent.
    fn tile_names(&self, reduced: &[AxisId], prefix: &str) -> Vec<(String, String)> {
        reduced
            .iter()
            .map(|axis| (format!("{prefix}{}", axis.0), self.axis_extent(*axis)))
            .collect()
    }

    // The offset of a staged load at the first point of the tile, whose reduction indices are `t` followed by the axis.
    fn staged_start(&self, node: NodeId) -> String {
        let Expr::Load(access) = &self.kernel.nodes[node.0].expr else {
            unreachable!("only loads stage");
        };
        let names = access
            .strides
            .iter()
            .map(|&(axis, _)| (axis, format!("t{}", axis.0)))
            .filter(|(axis, _)| self.kernel.axes[axis.0].kind == AxisKind::Reduction)
            .collect::<Vec<_>>();
        let renamed = names
            .iter()
            .map(|(axis, name)| (*axis, name.as_str()))
            .collect::<Vec<_>>();
        self.offset_at(access, &renamed)
    }

    // Emits the copies of staged load `index`'s window of each column of the tile at `first` into its slot, in 16-byte chunks from the one holding the window's first byte; a chunk holding no byte of the window is skipped, so no copy reaches past the granule of a byte the load reads.
    fn stage_copy(
        &mut self,
        index: usize,
        load: StagedLoad,
        columns: AxisId,
        (n, threads): (u32, u32),
        column_base: &str,
    ) {
        let ix = self.index;
        let Expr::Load(access) = &self.kernel.nodes[load.node.0].expr else {
            unreachable!("only loads stage");
        };
        let operand = access.operand.0;
        let start = self.staged_start(load.node);
        let StagedLoad { chunks, bytes, .. } = load;
        let column_extent = self.axis_extent(columns);
        self.source.lines(&format!(
            "
for (unsigned int part = threadIdx.x; part < {parts}U; part += {threads}U) {{
    const unsigned int outer = part / {chunks}U, chunk = part % {chunks}U;
    const {ix} a{column} = {column_base} + outer;
    const unsigned long long address = reinterpret_cast<unsigned long long>(o{operand} + ({start}));
    if (a{column} < {column_extent} && chunk * 16U < (address & 15ULL) + {bytes}U) {{
        singe_copy_async(singe_shared_address(&staged{index}[slot][outer][chunk * 16U]), reinterpret_cast<const void*>((address & ~15ULL) + chunk * 16ULL));
    }}
}}",
            parts = n * chunks,
            column = columns.0,
        ));
    }

    // Defines, for each staged load, how far into its first chunk the window of this point's column starts.
    fn stage_skews(&mut self, staged: &[StagedLoad]) {
        for (index, load) in staged.iter().enumerate() {
            let Expr::Load(access) = &self.kernel.nodes[load.node.0].expr else {
                unreachable!("only loads stage");
            };
            let start = self.staged_start(load.node);
            self.line(&format!(
                "const unsigned int skew{index} = static_cast<unsigned int>(reinterpret_cast<unsigned long long>(o{} + ({start})) & 15ULL);",
                access.operand.0
            ));
        }
    }

    // Defines `node` in a fill, reading a staged load's value from its slot rather than from global memory.
    fn define_filled(&mut self, node: NodeId, staged: &[StagedLoad]) {
        let Some(index) = staged.iter().position(|load| load.node == node) else {
            let expression = self.expression(node);
            self.define(node, &expression);
            return;
        };
        let Expr::Load(access) = &self.kernel.nodes[node.0].expr else {
            unreachable!("only loads stage");
        };
        let element = self.kernel.operands[access.operand.0].element;
        let size = element.size_bytes();
        let offset = self.offset(access);
        let start = self.staged_start(node);
        let expression = load_expression(
            element,
            &format!(
                "(*reinterpret_cast<const {}*>(&staged{index}[slot][outer][(({offset}) - ({start})) * {size}U + skew{index}]))",
                storage_type(element)
            ),
        );
        self.define(node, &expression);
    }

    // Whether a load among `nodes` steps through memory one element at a time along `axis`.
    fn loads_contiguously(&self, nodes: &[NodeId], axis: AxisId) -> bool {
        nodes
            .iter()
            .any(|node| match &self.kernel.nodes[node.0].expr {
                Expr::Load(access) => self.walks_contiguously(access, axis),
                _ => false,
            })
    }
}

impl Writer<'_> {
    fn axis_extent(&self, axis: AxisId) -> String {
        self.size(self.kernel.axes[axis.0].extent)
    }
}
