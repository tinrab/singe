//! The structure of a plain contraction, `out[batch, i, j] = Σ_k lhs[batch, i, k] · rhs[batch, k, j]`, which [`Schedule::TileMatmul`](crate::schedule::Schedule::TileMatmul) runs on tensor cores.

use crate::ir::{
    Access, AxisId, AxisKind, BinaryOp, Combiner, ElementType, Expr, Kernel, NodeId, Size,
};

/// The loads and axes of a plain contraction kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contraction {
    /// The load of the left operand, which walks the rows and the contraction.
    pub lhs: NodeId,
    /// The load of the right operand, which walks the contraction and the columns.
    pub rhs: NodeId,
    /// The reduction axis the product sums over.
    pub reduced: AxisId,
    /// The parallel axis the left operand walks and the right one does not.
    pub rows: AxisId,
    /// The parallel axis the right operand walks and the left one does not.
    pub columns: AxisId,
    /// The other parallel axes, in axis order.
    pub batch: Vec<AxisId>,
}

impl Contraction {
    /// Returns the contraction `kernel` computes, or `None` for any other kernel.
    ///
    /// A contraction stores, once and without combining, a sum over the kernel's one reduction axis of the product of two direct loads of one `F16`, `BF16`, or `F32` operand type, whose rows and columns each have their own parallel axis that the store walks.
    #[must_use]
    pub fn of(kernel: &Kernel) -> Option<Self> {
        let [store] = kernel.stores.as_slice() else {
            return None;
        };
        if store.combiner.is_some() {
            return None;
        }

        let Expr::Reduce {
            combiner: Combiner::Sum,
            axes,
            value,
        } = &kernel.nodes[store.value.0].expr
        else {
            return None;
        };
        let &[reduced] = axes.as_slice() else {
            return None;
        };
        let reductions = kernel
            .axes
            .iter()
            .filter(|axis| axis.kind == AxisKind::Reduction)
            .count();
        let Expr::Binary(BinaryOp::Mul, x, y) = kernel.nodes[value.0].expr else {
            return None;
        };
        let load = |node: NodeId| match &kernel.nodes[node.0].expr {
            Expr::Load(access) if access.indirect.is_empty() => Some(access),
            _ => None,
        };
        let (x_access, y_access) = (load(x)?, load(y)?);
        let element = kernel.operands[x_access.operand.0].element;
        if reductions != 1
            || element != kernel.operands[y_access.operand.0].element
            || !matches!(
                element,
                ElementType::F16 | ElementType::Bf16 | ElementType::F32
            )
        {
            return None;
        }

        let walks = |access: &Access, axis: AxisId| access.axes().any(|walked| walked == axis);
        if !walks(x_access, reduced) || !walks(y_access, reduced) {
            return None;
        }

        let parallel = (0..kernel.axes.len())
            .map(AxisId)
            .filter(|axis| kernel.axes[axis.0].kind == AxisKind::Parallel)
            .collect::<Vec<_>>();
        let own = |access: &Access, other: &Access| {
            parallel
                .iter()
                .copied()
                .filter(|&axis| walks(access, axis) && !walks(other, axis))
                .collect::<Vec<_>>()
        };
        let (&[x_own], &[y_own]) = (
            own(x_access, y_access).as_slice(),
            own(y_access, x_access).as_slice(),
        ) else {
            return None;
        };
        // The rows come before the columns, as the output's dimensions order them.
        let (lhs, rhs, rows, columns) = if x_own < y_own {
            (x, y, x_own, y_own)
        } else {
            (y, x, y_own, x_own)
        };
        if parallel.iter().any(|&axis| !walks(&store.access, axis)) || store.access.base.is_some() {
            return None;
        }
        Some(Self {
            lhs,
            rhs,
            reduced,
            rows,
            columns,
            batch: parallel
                .into_iter()
                .filter(|&axis| axis != rows && axis != columns)
                .collect(),
        })
    }
}

// A contraction whose factors and result may be computed: `out[batch, i, j] = epilogue(Σ_k lhs(batch, i, k) · rhs(batch, k, j))`, which [`Schedule::Mma`](crate::schedule::Schedule::Mma) runs on tensor cores.
// Each factor is any expression of its own axes whose value is exactly a `F16` or `BF16` value, both of one type, so a tensor-core product of the rounded factors is the product the kernel computes; the epilogue is any expression of the parallel axes and the sum.
// The contraction `k` may span several reduction axes, as the blocks of a quantized weight split it; it walks them as one flat index, the last varying fastest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedContraction {
    pub sum: NodeId,
    pub lhs: NodeId,
    pub rhs: NodeId,
    pub element: ElementType,
    pub reduced: Vec<AxisId>,
    pub rows: AxisId,
    pub columns: AxisId,
    pub batch: Vec<AxisId>,
}

impl FusedContraction {
    #[must_use]
    pub fn of(kernel: &Kernel) -> Option<Self> {
        let [store] = kernel.stores.as_slice() else {
            return None;
        };
        let reductions = (0..kernel.axes.len())
            .map(AxisId)
            .filter(|axis| kernel.axes[axis.0].kind == AxisKind::Reduction)
            .collect::<Vec<_>>();
        if reductions.is_empty() || store.combiner.is_some() || store.access.base.is_some() {
            return None;
        }

        // The kernel's one reduction is a sum of a product over the reduction axis.
        let mut sums = kernel.nodes.iter().enumerate().filter(|(_, node)| {
            matches!(
                node.expr,
                Expr::Reduce { .. }
                    | Expr::SoftmaxSum { .. }
                    | Expr::ArgReduce { .. }
                    | Expr::Scan { .. }
            )
        });
        let (sum, node) = sums.next()?;
        if sums.next().is_some() {
            return None;
        }

        let Expr::Reduce {
            combiner: Combiner::Sum,
            axes,
            value,
        } = &node.expr
        else {
            return None;
        };
        if axes.len() != reductions.len() || !reductions.iter().all(|axis| axes.contains(axis)) {
            return None;
        }

        let Expr::Binary(BinaryOp::Mul, x, y) = kernel.nodes[value.0].expr else {
            return None;
        };
        let element = half_value(kernel, x)?;
        if half_value(kernel, y)? != element {
            return None;
        }

        let parallel = (0..kernel.axes.len())
            .map(AxisId)
            .filter(|axis| kernel.axes[axis.0].kind == AxisKind::Parallel)
            .collect::<Vec<_>>();
        let (x_domain, y_domain) = (kernel.domain(x), kernel.domain(y));
        let reduces = |domain: &[AxisId]| reductions.iter().any(|axis| domain.contains(axis));
        if !reduces(&x_domain) || !reduces(&y_domain) {
            return None;
        }

        let own = |domain: &[AxisId], other: &[AxisId]| {
            parallel
                .iter()
                .copied()
                .filter(|axis| domain.contains(axis) && !other.contains(axis))
                .collect::<Vec<_>>()
        };
        let (&[x_own], &[y_own]) = (
            own(&x_domain, &y_domain).as_slice(),
            own(&y_domain, &x_domain).as_slice(),
        ) else {
            return None;
        };
        let (lhs, rhs, rows, columns) = if x_own < y_own {
            (x, y, x_own, y_own)
        } else {
            (y, x, y_own, x_own)
        };
        let walks = |axis: AxisId| store.access.axes().any(|walked| walked == axis);
        if parallel.iter().any(|&axis| !walks(axis)) {
            return None;
        }
        Some(Self {
            sum: NodeId(sum),
            lhs,
            rhs,
            element,
            reduced: reductions,
            rows,
            columns,
            batch: parallel
                .into_iter()
                .filter(|&axis| axis != rows && axis != columns)
                .collect(),
        })
    }
}

/// The stages of each factor's half-precision tile in an [`Mma`](crate::schedule::Schedule::Mma) block that keeps both tiles: tensor cores multiply one while the next fills.
pub const MMA_STAGES: u32 = 2;

/// The slots of a staged load's bytes, which the copies fill two tiles ahead of the tile being decoded; a block that decodes fragments keeps as many slots of the left factor's tile.
pub const STAGED_SLOTS: u32 = 3;

/// The dynamic shared memory an `Mma` block may take, which every GPU with BF16 tensor cores, from `sm_80` on, lets a block opt into.
pub const MMA_SHARED_BYTES: u64 = 96 * 1024;

/// The values that pad each row of an `Mma` tile in shared memory, so the eight rows an `ldmatrix` reads fall in different banks.
pub const PAD: u32 = 8;

/// A load of the right factor whose bytes for a tile an `Mma` block copies into shared memory ahead of decoding them: the `bytes` of one column's window, from the load's offset at the tile's first point, which `chunks` aligned 16-byte chunks hold wherever it starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedLoad {
    pub node: NodeId,
    pub bytes: u32,
    pub chunks: u32,
}

/// The reduction axes a tile of an `Mma` block moves through: the innermost ones, which it covers whole and whose points number `points` together, and the next one out, a span of `k / points` points of which it covers when `points` is less than `k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileAxes {
    pub whole: Vec<AxisId>,
    pub spanned: Option<AxisId>,
    pub points: u64,
}

impl FusedContraction {
    /// Whether the right factor's tile keeps a row a column, contiguous along the contraction, so `ldmatrix` reads it untransposed: a plain load contiguous along the contraction, as linear layers store their weights, or a computed weight that is not contiguous along the columns, such as a quantized one.
    #[must_use]
    pub fn rhs_by_column(&self, kernel: &Kernel) -> bool {
        let cone = cone(kernel, self.rhs, None);
        match cone.as_slice() {
            &[node] => match &kernel.nodes[node.0].expr {
                Expr::Load(access) => {
                    access.indirect.is_empty()
                        && kernel.operands[access.operand.0].element == self.element
                        && walks_flat(kernel, access, &self.reduced)
                        && stride(kernel, access, self.columns) != Some(1)
                }
                _ => false,
            },
            cone => !cone.iter().any(|&node| match &kernel.nodes[node.0].expr {
                Expr::Load(access) => stride(kernel, access, self.columns) == Some(1),
                _ => false,
            }),
        }
    }

    /// Returns the reduction axes a tile of `k` points moves through, when every reduction axis has a static extent and the tiles cover the contraction exactly.
    #[must_use]
    pub fn tile_axes(&self, kernel: &Kernel, k: u32) -> Option<TileAxes> {
        let extents = self
            .reduced
            .iter()
            .map(|&axis| static_extent(kernel, axis))
            .collect::<Option<Vec<_>>>()?;
        let k = u64::from(k);
        if extents.contains(&0) || extents.iter().product::<u64>() % k != 0 {
            return None;
        }

        let mut whole = 0;
        let mut points = 1_u64;
        while let Some(&extent) = extents.iter().rev().nth(whole)
            && points.checked_mul(extent).is_some_and(|span| k % span == 0)
        {
            points *= extent;
            whole += 1;
        }

        let (outside, inside) = self.reduced.split_at(self.reduced.len() - whole);
        Some(TileAxes {
            whole: inside.to_vec(),
            spanned: outside.last().copied().filter(|_| points < k),
            points,
        })
    }

    /// Returns the loads of a computed right factor that a block of `n` columns stages `k` points of the contraction at a time.
    /// A load stages when it walks only the columns and the reduction axes, by static strides, and the tiles cover the contraction exactly, so a tile's window is a fixed span of each column's bytes.
    #[must_use]
    pub fn staged_loads(&self, kernel: &Kernel, k: u32) -> Vec<StagedLoad> {
        let cone = cone(kernel, self.rhs, None);
        let Some(tile) = self.tile_axes(kernel, k) else {
            return Vec::new();
        };
        if cone.len() < 2 || !self.rhs_by_column(kernel) {
            return Vec::new();
        }

        cone.into_iter()
            .filter_map(|node| {
                let Expr::Load(access) = &kernel.nodes[node.0].expr else {
                    return None;
                };
                if !access.indirect.is_empty()
                    || access
                        .strides
                        .iter()
                        .any(|&(axis, _)| axis != self.columns && !self.reduced.contains(&axis))
                {
                    return None;
                }

                // The offset of the window's last element from its first.
                let mut last = 0;
                for &axis in &tile.whole {
                    last += (static_extent(kernel, axis)? - 1) * stride(kernel, access, axis)?;
                }

                if let Some(axis) = tile.spanned {
                    last += (u64::from(k) / tile.points - 1) * stride(kernel, access, axis)?;
                }

                let size =
                    u64::try_from(kernel.operands[access.operand.0].element.size_bytes()).ok()?;
                let bytes = (last + 1) * size;
                // The window starts up to 15 bytes into its first aligned chunk.
                Some(StagedLoad {
                    node,
                    bytes: u32::try_from(bytes).ok()?,
                    chunks: u32::try_from((bytes + 15).div_ceil(16)).ok()?,
                })
            })
            .collect()
    }

    /// Returns whether an `Mma` block decodes the right factor straight into each warp's fragments, keeping no tile of it: when every load of the right factor stages, so a warp's decoding reads only shared memory.
    /// The block's warps then lie along the columns only, so no two decode the same value.
    #[must_use]
    pub fn decodes_fragments(&self, kernel: &Kernel, k: u32) -> bool {
        let staged = self.staged_loads(kernel, k);
        !staged.is_empty()
            && cone(kernel, self.rhs, None).iter().all(|&node| {
                !matches!(kernel.nodes[node.0].expr, Expr::Load(_))
                    || staged.iter().any(|load| load.node == node)
            })
    }

    /// Returns the shared memory an `Mma` block of `m` by `n` takes, `k` points of the contraction at a time.
    #[must_use]
    pub fn shared_bytes(&self, kernel: &Kernel, m: u32, n: u32, k: u32) -> u64 {
        let rhs = if self.rhs_by_column(kernel) {
            n * (k + PAD)
        } else {
            k * (n + PAD)
        };
        let tiles = if self.decodes_fragments(kernel, k) {
            u64::from(STAGED_SLOTS) * 2 * u64::from(m * (k + PAD))
        } else {
            u64::from(MMA_STAGES) * 2 * u64::from(m * (k + PAD) + rhs)
        };
        let staged = self
            .staged_loads(kernel, k)
            .iter()
            .map(|load| u64::from(STAGED_SLOTS) * u64::from(n) * 16 * u64::from(load.chunks))
            .sum::<u64>();
        tiles + staged
    }
}

/// Returns the nodes `root` depends on and itself, in node order, without `stop` and what only it depends on.
#[must_use]
pub fn cone(kernel: &Kernel, root: NodeId, stop: Option<NodeId>) -> Vec<NodeId> {
    let mut needed = vec![false; kernel.nodes.len()];
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if needed[node.0] || Some(node) == stop {
            continue;
        }

        needed[node.0] = true;
        pending.extend(kernel.nodes[node.0].expr.inputs());
    }
    needed
        .iter()
        .enumerate()
        .filter(|(_, needed)| **needed)
        .map(|(node, _)| NodeId(node))
        .collect()
}

/// Returns the extent of `axis` when it is static.
#[must_use]
pub fn static_extent(kernel: &Kernel, axis: AxisId) -> Option<u64> {
    match kernel.sizes[kernel.axes[axis.0].extent.0] {
        Size::Static(extent) => Some(extent),
        Size::Argument => None,
    }
}

/// Returns the static stride `access` walks `axis` by, zero when it does not walk it.
fn stride(kernel: &Kernel, access: &Access, axis: AxisId) -> Option<u64> {
    let mut strides = access.strides.iter().filter(|(walked, _)| *walked == axis);
    match (strides.next(), strides.next()) {
        (None, _) => Some(0),
        (Some(&(_, stride)), None) => match kernel.sizes[stride.0] {
            Size::Static(stride) => Some(stride),
            Size::Argument => None,
        },
        (Some(_), Some(_)) => None,
    }
}

/// Returns whether `access` steps through memory one element at a time along the flat contraction over `reduced`: by one along its last axis, and along each other by the extent of the axes after it.
#[must_use]
pub fn walks_flat(kernel: &Kernel, access: &Access, reduced: &[AxisId]) -> bool {
    let mut expected = 1;
    for &axis in reduced.iter().rev() {
        let Some(extent) = static_extent(kernel, axis) else {
            return false;
        };
        if stride(kernel, access, axis) != Some(expected) {
            return false;
        }

        expected *= extent;
    }
    access.indirect.iter().all(|&(node, _)| {
        !reduced
            .iter()
            .any(|axis| kernel.domain(node).contains(axis))
    })
}

// The half-precision type whose values `node` holds exactly: a load of a `F16` or `BF16` operand, or a value rounded to one, before or after widening back.
fn half_value(kernel: &Kernel, node: NodeId) -> Option<ElementType> {
    let half = |element: ElementType| {
        matches!(element, ElementType::F16 | ElementType::Bf16).then_some(element)
    };
    match &kernel.nodes[node.0].expr {
        Expr::Load(access) if access.indirect.is_empty() => {
            half(kernel.operands[access.operand.0].element)
        }
        Expr::Cast(inner) => half(kernel.nodes[node.0].element).or_else(|| {
            (kernel.nodes[node.0].element == ElementType::F32)
                .then(|| half(kernel.nodes[inner.0].element))
                .flatten()
        }),
        _ => None,
    }
}
