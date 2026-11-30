//! Searches a kernel's schedules for the fastest one whose outputs match the default schedule's.

use std::{
    iter,
    time::{Duration, Instant},
};

use half::{bf16, f16};
use singe_codegen::{
    abi::Bindings,
    ir::{AxisKind, ElementType, Kernel, OperandRole},
    schedule::{Schedule, size_values, space::candidates},
};

use crate::{
    backend::cuda::{
        codegen::{KernelArtifact, KernelDescription, PlanningContext, emit_kernel},
        kernel_tuning::measure::{KernelBench, median},
        runtime::runtime_for_device,
        tuning::{CandidateFailure, Comparison, FailureStage},
    },
    device::Device,
    error::Result,
};

/// How a search runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuneOptions {
    /// Whether Tile IR schedules are candidates, each of which `tileiras` compiles alone.
    pub tile: bool,
    /// How many interleaved rounds each candidate is timed over.
    pub rounds: usize,
    /// The time after which no further candidates are compiled or timed.
    pub budget: Duration,
}

impl Default for TuneOptions {
    fn default() -> Self {
        Self {
            tile: false,
            rounds: 25,
            budget: Duration::from_secs(10),
        }
    }
}

/// The fewest rounds a comparison is judged on, since `Comparison` reads quartiles across rounds.
const MIN_ROUNDS: usize = 5;

const COMPILE_BATCH: usize = 16;

/// What a search found for one candidate schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Its median time per launch over the rounds it was timed.
    Timed(Duration),
    /// The emitter rejected the schedule, or its kernel failed to compile or launch.
    Failed(CandidateFailure),
    /// Its outputs differ from the default schedule's beyond the outputs' tolerance.
    Disagreed,
    /// The budget ran out before it was timed.
    Skipped,
}

/// The candidates of one search and the schedule it chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuningResult {
    pub default: Schedule,
    pub best: Schedule,
    /// Every candidate, the default first, with what the search found for it.
    pub candidates: Vec<(Schedule, Outcome)>,
}

impl TuningResult {
    /// Returns the median time of `schedule`, when the search timed it.
    #[must_use]
    pub fn median(&self, schedule: Schedule) -> Option<Duration> {
        self.candidates
            .iter()
            .find_map(|(candidate, outcome)| match outcome {
                Outcome::Timed(median) if *candidate == schedule => Some(*median),
                _ => None,
            })
    }
}

/// Returns the fastest schedule for `kernel` with `bindings` on `device`, among `default`, which the result never does worse than, and the candidates its space lists.
///
/// Every candidate's outputs are compared with the default's before it is timed, and a candidate replaces the default only when `Comparison` says it wins.
///
/// # Errors
///
/// Returns an error if the default schedule fails or its buffers cannot be made.
pub fn tune(
    device: Device,
    kernel: &Kernel,
    default: Schedule,
    bindings: &Bindings,
    options: TuneOptions,
) -> Result<TuningResult> {
    let started = Instant::now();
    let mut bench = KernelBench::create(device, kernel, bindings)?;
    let reference_kernel = emit_kernel(kernel, default, bindings, &KernelDescription::default())?;
    let reference = bench.outputs(&reference_kernel)?;
    let runtime = runtime_for_device(device)?;
    let mut schedules = vec![default];
    for schedule in candidates(
        kernel,
        &bindings.sizes,
        options.tile,
        PlanningContext::for_runtime(&runtime).gpu(),
    ) {
        if !schedules.contains(&schedule) {
            schedules.push(schedule);
        }
    }

    let mut outcomes = vec![Outcome::Skipped; schedules.len()];
    let mut timed = vec![(0, reference_kernel)];
    let emitted = schedules
        .iter()
        .map(|&schedule| emit_kernel(kernel, schedule, bindings, &KernelDescription::default()))
        .collect::<Vec<_>>();
    let output_elements = kernel
        .operands
        .iter()
        .filter(|operand| operand.role == OperandRole::Output)
        .map(|operand| operand.element)
        .collect::<Vec<_>>();
    let sizes = size_values(kernel, &bindings.sizes)?;
    let reduced = kernel
        .axes
        .iter()
        .filter(|axis| axis.kind == AxisKind::Reduction)
        .map(|axis| sizes[axis.extent.0])
        .fold(1_u64, u64::saturating_mul);
    for (index, generated) in emitted.iter().enumerate().skip(1) {
        // Checking stops at half the budget, which leaves the rest for timing what matched.
        if started.elapsed() > options.budget / 2 {
            break;
        }

        // CUDA C++ candidates compile together in batches; a candidate that fails says why below, when it compiles alone.
        if (index - 1).is_multiple_of(COMPILE_BATCH) {
            let _ = runtime.prepare_kernels(emitted[index..].iter().take(COMPILE_BATCH).flatten());
        }

        let generated = match generated {
            Ok(generated) => generated.clone(),
            Err(error) => {
                outcomes[index] =
                    Outcome::Failed(CandidateFailure::from_error(FailureStage::Export, error));
                continue;
            }
        };
        match bench.outputs(&generated) {
            Err(error) => {
                outcomes[index] =
                    Outcome::Failed(CandidateFailure::from_error(FailureStage::Run, &error));
            }
            Ok(values) if !agrees(&output_elements, &values, &reference, reduced) => {
                outcomes[index] = Outcome::Disagreed;
            }
            Ok(_) => timed.push((index, generated)),
        }
    }

    let kernels = timed
        .iter()
        .map(|(_, generated)| generated.clone())
        .collect::<Vec<KernelArtifact>>();
    let batches = bench.batches(&kernels)?;
    // Timing every matched candidate over every round can take minutes on a large kernel, so one round first says what a round costs, and the rounds after it fit what is left of the budget.
    let probed = Instant::now();
    let probe = batches.time_rounds(1)?;
    let left = options.budget.saturating_sub(started.elapsed());
    let (kept, rounds) = rounds_that_fit(&probe, probed.elapsed(), left, options.rounds);
    let timed = kept.iter().map(|&at| timed[at].clone()).collect::<Vec<_>>();
    // The default alone has nothing to be compared with, so its probe round stands.
    let rounds = if kept.len() > 1 {
        batches.select(&kept).time_rounds(rounds)?
    } else {
        probe.into_iter().take(1).collect()
    };
    let medians = rounds.iter().cloned().map(median).collect::<Vec<_>>();
    for ((index, _), median) in timed.iter().zip(&medians) {
        outcomes[*index] = Outcome::Timed(*median);
    }

    let best = timed
        .iter()
        .zip(&medians)
        .zip(&rounds)
        .min_by_key(|((_, median), _)| **median)
        .filter(|(_, candidate)| {
            Comparison::of(&rounds[0], candidate).is_some_and(|comparison| comparison.wins())
        })
        .map_or(default, |(((index, _), _), _)| schedules[*index]);
    Ok(TuningResult {
        default,
        best,
        candidates: schedules.into_iter().zip(outcomes).collect(),
    })
}

/// Returns which kernels to time again, by their index in `probe`, and over how many rounds, so the timing fits in `left`.
/// `probe` holds one round of every kernel, the default first, which took `spent`.
/// Every kernel gets up to `rounds` when each can have `MIN_ROUNDS`; otherwise the default and the probe's fastest get `MIN_ROUNDS`.
fn rounds_that_fit(
    probe: &[Vec<Duration>],
    spent: Duration,
    left: Duration,
    rounds: usize,
) -> (Vec<usize>, usize) {
    let fewest = rounds.clamp(1, MIN_ROUNDS);
    let kernels = probe.len().max(1);
    let per_kernel = (spent.as_nanos() / u128::try_from(kernels).unwrap_or(u128::MAX)).max(1);
    let affordable = usize::try_from(left.as_nanos() / per_kernel).unwrap_or(usize::MAX);
    let each = affordable / kernels;
    if each >= fewest {
        return ((0..probe.len()).collect(), rounds.min(each));
    }

    let mut fastest = (1..probe.len()).collect::<Vec<_>>();
    fastest.sort_by_key(|&at| probe[at].iter().min().copied().unwrap_or(Duration::MAX));
    let kept = iter::once(0)
        .chain(fastest)
        .take((affordable / fewest).max(1))
        .collect();
    (kept, fewest)
}

/// Returns whether every output in `values` agrees with `reference`, both from a kernel that reduces `reduced` terms into each output: exact for integers and `bool`, and for floats within a tolerance relative to the larger of one and the reference's magnitude.
fn agrees(
    elements: &[ElementType],
    values: &[Vec<u8>],
    reference: &[Vec<u8>],
    reduced: u64,
) -> bool {
    let reordering = |epsilon: f64| 2.0 * epsilon * (reduced as f64).sqrt();
    elements
        .iter()
        .zip(values.iter().zip(reference))
        .all(|(&element, (value, reference))| {
            let tolerance = match element {
                ElementType::F16 => 2e-3 + reordering(f64::from(f32::EPSILON)),
                ElementType::Bf16 => 1.6e-2 + reordering(f64::from(f32::EPSILON)),
                ElementType::F32 => 1e-4 + reordering(f64::from(f32::EPSILON)),
                ElementType::F64 => 1e-10 + reordering(f64::EPSILON),
                _ => return value == reference,
            };
            let (value, reference) = (decode(element, value), decode(element, reference));
            value.len() == reference.len()
                && value.iter().zip(&reference).all(|(value, reference)| {
                    value == reference
                        || (value.is_nan() && reference.is_nan())
                        || (value - reference).abs() <= tolerance * reference.abs().max(1.0)
                })
        })
}

fn decode(element: ElementType, bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(element.size_bytes())
        .map(|chunk| match element {
            ElementType::F16 => f16::from_le_bytes([chunk[0], chunk[1]]).to_f64(),
            ElementType::Bf16 => bf16::from_le_bytes([chunk[0], chunk[1]]).to_f64(),
            ElementType::F32 => {
                f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            }
            _ => f64::from_le_bytes(chunk.try_into().unwrap_or([0; 8])),
        })
        .collect()
}
