//! The schedules worth measuring for one kernel, and the memory each operand of a launch spans.
//!
//! The candidates follow from the kernel's structure: element kernels vary threads and vector width, row kernels the strategy that covers a row (a thread, some lanes of a warp, or a block) with its threads, lanes, vector width, and parallel tile, and contractions of half-precision factors their `mma.sync` tile and splits.
//! Every candidate launches for the given argument sizes; an emitter may still reject one, which the tuner skips.

use crate::{
    gpu::Gpu,
    ir::{AxisId, AxisKind, BinaryOp, Expr, Kernel, Literal, NodeId},
    schedule::{
        Schedule,
        contraction::{FusedContraction, MMA_SPLIT_TILES},
        parallel_tile::tiled_axes,
        reduces_contiguously, reduction_vector, size_values, vector_width,
    },
};

/// Returns the schedules to measure for `kernel` when its argument sizes take the values in `arguments` on `gpu`.
///
/// Returns nothing when `arguments` does not match the kernel.
#[must_use]
pub fn candidates(kernel: &Kernel, arguments: &[u64], gpu: Gpu) -> Vec<Schedule> {
    let Ok(sizes) = size_values(kernel, arguments) else {
        return Vec::new();
    };
    let has_reduction = kernel
        .axes
        .iter()
        .any(|axis| axis.kind == AxisKind::Reduction);
    let mut schedules = Vec::new();
    if has_reduction {
        if gpu.tensor_cores {
            schedules.extend(mma_schedules(kernel, &sizes, gpu));
        }

        schedules.extend(reduction_schedules(kernel, &sizes));
        schedules.extend(parallel_tiles(kernel, arguments, &sizes, &schedules));
    } else {
        for vector in powers_of_two(vector_width(kernel)) {
            for threads in [64, 128, 256, 512] {
                schedules.push(Schedule::Elements { threads, vector });
            }
        }
    }

    schedules.retain(|schedule| schedule.launch(kernel, arguments).is_ok());
    schedules
}

fn mma_schedules(kernel: &Kernel, sizes: &[u64], gpu: Gpu) -> Vec<Schedule> {
    let Some(contraction) = FusedContraction::of(kernel) else {
        return Vec::new();
    };
    // `mma.sync` tiles from 16 rows to tiles that cover the rows, with the contraction split between blocks; which split pays depends on how many blocks the GPU holds.
    let rows = sizes[kernel.axes[contraction.rows.0].extent.0];
    let k = 64;
    let depth_tiles = contraction
        .reduced
        .iter()
        .map(|&axis| sizes[kernel.axes[axis.0].extent.0])
        .product::<u64>()
        .div_ceil(u64::from(k));
    let mut schedules = Vec::new();
    for m in [16, 32, 64, 128] {
        if m > 16 && u64::from(m / 2) >= rows {
            continue;
        }

        for n in [32, 64, 128] {
            if contraction.shared_bytes(kernel, m, n, k) > gpu.max_shared_bytes {
                continue;
            }

            for splits in [1, 2, 4, 8] {
                if splits == 1 || depth_tiles >= MMA_SPLIT_TILES * u64::from(splits) {
                    schedules.push(Schedule::Mma { m, n, k, splits });
                }
            }
        }
    }
    schedules
}

fn reduction_schedules(kernel: &Kernel, sizes: &[u64]) -> Vec<Schedule> {
    let width = kernel
        .axes
        .iter()
        .filter(|axis| axis.kind == AxisKind::Reduction)
        .map(|axis| sizes[axis.extent.0])
        .fold(1_u64, u64::saturating_mul);
    let span = width.max(1).next_power_of_two();
    let mut schedules = Vec::new();
    if width <= 64 {
        for threads in [128, 256] {
            schedules.push(Schedule::Elements { threads, vector: 1 });
        }
    }

    for vector in powers_of_two(reduction_vector(kernel, 16)) {
        for lanes in [1, 2, 4, 8, 16, 32] {
            let covered = u64::from(lanes * vector);
            // Every lane has a vector, and none walks more than 64 of them.
            if covered > span || width.div_ceil(covered) > 64 {
                continue;
            }

            for threads in [128, 256] {
                schedules.push(Schedule::Warps {
                    threads,
                    vector,
                    lanes,
                    tiles: [1, 1],
                });
            }
        }

        for threads in [32, 64, 128, 256, 512, 1024] {
            let covered = u64::from(threads * vector);
            if (covered > span && threads > 32) || width.div_ceil(covered) > 64 {
                continue;
            }

            schedules.push(Schedule::Rows {
                threads,
                vector,
                tiles: [1, 1],
            });
        }
    }

    // Reductions over outer axes have consecutive points consecutive in memory, so a block holds at least eight points to coalesce its loads.
    if !reduces_contiguously(kernel) {
        for threads in [128, 256] {
            for splits in [2, 4, 8, 16, 32] {
                if threads / splits >= 8 && width >= u64::from(splits) {
                    schedules.push(Schedule::Columns { threads, splits });
                }
            }
        }
    }
    schedules
}

fn parallel_tiles(
    kernel: &Kernel,
    arguments: &[u64],
    sizes: &[u64],
    listed: &[Schedule],
) -> Vec<Schedule> {
    // The widest vector schedules among `listed` take parallel tiles of at most 32 points, for kernels whose loads some parallel axis shares.
    let [Some(first), second] = tiled_axes(kernel, arguments) else {
        return Vec::new();
    };
    let extent = |axis: Option<AxisId>| axis.map_or(1, |axis| sizes[kernel.axes[axis.0].extent.0]);
    let divides = |axis, factor: u32| extent(axis) % u64::from(factor) == 0;
    let widest = powers_of_two(reduction_vector(kernel, 16))
        .last()
        .copied()
        .unwrap_or(1);
    let bases = listed
        .iter()
        .copied()
        .filter(|schedule| match *schedule {
            Schedule::Rows {
                threads, vector, ..
            } => vector == widest && threads <= 256,
            Schedule::Warps { vector, lanes, .. } => vector == widest && lanes >= 16,
            _ => false,
        })
        .collect::<Vec<_>>();
    let mut schedules = Vec::new();
    for outer in [1, 2, 4, 8, 16] {
        for inner in [1, 2, 4, 8] {
            if [outer, inner] == [1, 1]
                || outer * inner > 32
                || !divides(Some(first), outer)
                || (inner > 1 && (second.is_none() || !divides(second, inner)))
            {
                continue;
            }

            let tiles = [outer, inner];
            schedules.extend(bases.iter().map(|schedule| match *schedule {
                Schedule::Rows {
                    threads, vector, ..
                } => Schedule::Rows {
                    threads,
                    vector,
                    tiles,
                },
                Schedule::Warps {
                    threads,
                    vector,
                    lanes,
                    ..
                } => Schedule::Warps {
                    threads,
                    vector,
                    lanes,
                    tiles,
                },
                other => other,
            }));
        }
    }
    schedules
}

/// Returns how many elements of each operand a launch with argument sizes `arguments` addresses: one past its largest offset, or zero for an operand no access reaches.
///
/// Returns `None` when an access adds an indexed term whose largest value `index_bound` cannot find, as for indices loaded from memory, or `arguments` does not match the kernel.
#[must_use]
pub fn operand_lengths(kernel: &Kernel, arguments: &[u64]) -> Option<Vec<u64>> {
    let sizes = size_values(kernel, arguments).ok()?;
    let mut lengths = vec![0_u64; kernel.operands.len()];
    let loads = kernel.nodes.iter().filter_map(|node| match &node.expr {
        Expr::Load(access) => Some(access),
        _ => None,
    });
    for access in loads.chain(kernel.stores.iter().map(|store| &store.access)) {
        let mut last = access.base.map_or(0, |base| sizes[base.0]);
        for &(node, stride) in &access.indirect {
            last =
                last.checked_add(index_bound(kernel, &sizes, node)?.checked_mul(sizes[stride.0])?)?;
        }

        let mut empty = false;
        for &(axis, stride) in &access.strides {
            let extent = sizes[kernel.axes[axis.0].extent.0];
            empty |= extent == 0;
            last = last.checked_add(extent.saturating_sub(1).checked_mul(sizes[stride.0])?)?;
        }
        if !empty {
            let length = &mut lengths[access.operand.0];
            *length = (*length).max(last + 1);
        }
    }
    Some(lengths)
}

/// Returns the largest value integer `node` of `kernel` takes, with sizes of the values `sizes`, when it follows from axis indices, non-negative literals, sums, products, minimums, selections, and checked indices alone.
fn index_bound(kernel: &Kernel, sizes: &[u64], node: NodeId) -> Option<u64> {
    let bound = |node: NodeId| index_bound(kernel, sizes, node);
    match &kernel.nodes[node.0].expr {
        Expr::Literal(Literal::Int(value)) => u64::try_from(*value).ok(),
        Expr::AxisIndex(axis) => Some(sizes[kernel.axes[axis.0].extent.0].saturating_sub(1)),
        Expr::CheckIndex { extent, .. } => Some(sizes[extent.0].saturating_sub(1)),
        Expr::Cast(value) if kernel.nodes[value.0].element.is_integer() => bound(*value),
        Expr::Binary(BinaryOp::Add, lhs, rhs) => bound(*lhs)?.checked_add(bound(*rhs)?),
        Expr::Binary(BinaryOp::Mul, lhs, rhs) => bound(*lhs)?.checked_mul(bound(*rhs)?),
        // A minimum is at most either operand, so one bounded operand bounds it, as a clamp to the last index does.
        Expr::Binary(BinaryOp::Min, lhs, rhs) => match (bound(*lhs), bound(*rhs)) {
            (Some(lhs), Some(rhs)) => Some(lhs.min(rhs)),
            (bounded, None) | (None, bounded) => bounded,
        },
        Expr::Select {
            if_true, if_false, ..
        } => Some(bound(*if_true)?.max(bound(*if_false)?)),
        _ => None,
    }
}

/// Returns the powers of two from one up to `limit`.
fn powers_of_two(limit: u32) -> Vec<u32> {
    let mut powers = vec![1];
    while powers[powers.len() - 1] * 2 <= limit {
        powers.push(powers[powers.len() - 1] * 2);
    }
    powers
}

#[cfg(test)]
mod tests;
