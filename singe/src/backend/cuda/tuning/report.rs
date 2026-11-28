use std::{collections::BTreeMap, error::Error as StdError, fmt, time::Duration};

use serde::{Deserialize, Serialize};
use singe_core::ErrorChain;

use crate::backend::cuda::tuning::comparison::{Comparison, change};

// Where a candidate stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FailureStage {
    // Making the small graph of a choice point.
    Graph,
    // Writing the candidate's kernel or program.
    Export,
    // Compiling and loading a program.
    Build,
    // Compiling the graph.
    Prepare,
    // Running it.
    Run,
    // Reading back what it computed.
    ReadBack,
}

pub type Attempt<T, E = CandidateFailure> = Result<T, E>;

// Why a candidate has no time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateFailure {
    pub stage: FailureStage,
    pub message: String,
}

impl CandidateFailure {
    pub(crate) fn at(stage: FailureStage, message: impl Into<String>) -> Self {
        Self {
            stage,
            message: message.into(),
        }
    }

    // A failure at `stage`, whose message keeps everything `error` was caused by.
    pub(crate) fn from_error(stage: FailureStage, error: &(dyn StdError + 'static)) -> Self {
        Self {
            stage,
            message: ErrorChain(error).to_string(),
        }
    }
}

// What became of one candidate of a choice point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateOutcome {
    Timed { median_ns: u64, bytes: u64 },
    Failed(CandidateFailure),
    // Its values differ from the evaluated graph's beyond what rounding allows.
    Disagreed,
    // It allocates more than the whole plan may.
    OverMemory { bytes: u64 },
    // The budget ran out before it was timed.
    Skipped,
    // A library refused the configuration it states, so nothing could time that configuration.
    Refused,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateReport {
    // What the candidate chose, as a reader of the file sees it.
    pub choice: String,
    pub outcome: CandidateOutcome,
}

// Where the values a choice point's second inputs should give came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecondReference {
    // Eager evaluation on the host, which shares no library with a candidate.
    Host,
    // Eager evaluation on the device, as the first inputs' values are, since the inputs did not fit on the host or the host could not evaluate them.
    Device,
}

// What a choice point's candidates came to, or why it has none.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceReport {
    pub key: String,
    pub candidates: Vec<CandidateReport>,
    pub failure: Option<CandidateFailure>,
    // Where the values of the second inputs every candidate is also judged on came from, or `None` when it had no floating input to change.
    pub second_reference: Option<SecondReference>,
    // What timing the fastest candidates against the first in rounds showed.
    pub comparisons: Vec<ComparisonReport>,
    // What timing a later winner against the winner it would replace showed.
    pub between_winners: Vec<ComparisonReport>,
}

impl ChoiceReport {
    pub(crate) const fn new(key: String, candidates: Vec<CandidateReport>) -> Self {
        Self {
            key,
            candidates,
            failure: None,
            second_reference: None,
            comparisons: Vec::new(),
            between_winners: Vec::new(),
        }
    }

    // A choice point that has no candidates, because of `failure`.
    pub(crate) fn failed(key: String, failure: CandidateFailure) -> Self {
        Self {
            failure: Some(failure),
            ..Self::new(key, Vec::new())
        }
    }
}

// What timing one candidate against the first in rounds showed, or why that could not finish.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub choice: String,
    pub comparison: Option<Comparison>,
    pub failure: Option<CandidateFailure>,
}

impl ComparisonReport {
    pub(crate) fn of(choice: String, compared: Attempt<Comparison>) -> Self {
        let (comparison, failure) = match compared {
            Ok(comparison) => (Some(comparison), None),
            Err(failure) => (None, Some(failure)),
        };
        Self {
            choice,
            comparison,
            failure,
        }
    }

    // Whether the comparison finished and the candidate won it.
    pub(crate) fn wins(&self) -> bool {
        self.comparison.is_some_and(|comparison| comparison.wins())
    }
}

// What timing a plan against itself showed, which is how far timing alone moves a comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfComparison {
    pub key: String,
    pub in_rounds: Comparison,
    // The second of two separate timings over the first, in millionths.
    pub in_turn_ppm: u32,
}

// Where a tuning step's time went, in nanoseconds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSpent {
    pub total_ns: u64,
    pub export_ns: u64,
    pub build_ns: u64,
    pub create_ns: u64,
    pub run_ns: u64,
    pub check_ns: u64,
    // Searching generated kernels' schedules, each timed alone, which the stages above leave out.
    pub schedules_ns: u64,
}

impl TimeSpent {
    pub(crate) const fn add(&mut self, other: &Self) {
        self.total_ns += other.total_ns;
        self.export_ns += other.export_ns;
        self.build_ns += other.build_ns;
        self.create_ns += other.create_ns;
        self.run_ns += other.run_ns;
        self.check_ns += other.check_ns;
        self.schedules_ns += other.schedules_ns;
    }
}

// Why a plan lost a choice point's records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DropReason {
    Failed(CandidateFailure),
    Disagreed,
    OverMemory,
    Slower,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DroppedChoice {
    pub key: String,
    pub reason: DropReason,
}

// How one check of a whole plan went.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanCheckReport {
    pub default_ns: Option<u64>,
    pub default_bytes: Option<u64>,
    pub plan_ns: Option<u64>,
    pub plan_bytes: Option<u64>,
    // Why the path with no records could not be timed or does not agree, which a reader should look into.
    pub default_failure: Option<CandidateFailure>,
    pub default_disagreed: bool,
    pub default_over_limit: bool,
    // The plan timed in rounds against the path with no records, which drift between the two timings above does not move.
    pub against_default: Option<Comparison>,
    pub dropped: Vec<DroppedChoice>,
}

// What a tuning step tried, and why what lost lost.
// Compiling and exporting never read this, so it does not count towards records being equal.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningReport {
    pub choices: Vec<ChoiceReport>,
    pub checks: Vec<PlanCheckReport>,
    // Only when `GraphTuneOptions::self_comparisons` asked.
    pub self_comparisons: Vec<SelfComparison>,
    pub spent: TimeSpent,
}

// How many candidates ended each way, with the first failure of each stage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutcomeCounts {
    pub timed: usize,
    pub failed: usize,
    pub disagreed: usize,
    pub over_memory: usize,
    pub skipped: usize,
    pub refused: usize,
    pub compared: usize,
    pub won: usize,
    pub between_winners: usize,
    pub replaced: usize,
    pub by_stage: BTreeMap<FailureStage, (usize, String)>,
}

impl OutcomeCounts {
    fn note_failure(&mut self, failure: &CandidateFailure) {
        self.by_stage
            .entry(failure.stage)
            .or_insert_with(|| (0, failure.message.clone()))
            .0 += 1;
    }

    fn note_comparison_failure(&mut self, compared: &ComparisonReport) {
        if let Some(failure) = &compared.failure {
            self.failed += 1;
            self.note_failure(failure);
        }
    }
}

impl TuningReport {
    #[must_use]
    pub fn counts(&self) -> OutcomeCounts {
        let mut counts = OutcomeCounts::default();
        for choice in &self.choices {
            if let Some(failure) = &choice.failure {
                counts.failed += 1;
                counts.note_failure(failure);
            }

            for candidate in &choice.candidates {
                match &candidate.outcome {
                    CandidateOutcome::Timed { .. } => counts.timed += 1,
                    CandidateOutcome::Failed(failure) => {
                        counts.failed += 1;
                        counts.note_failure(failure);
                    }
                    CandidateOutcome::Disagreed => counts.disagreed += 1,
                    CandidateOutcome::OverMemory { .. } => counts.over_memory += 1,
                    CandidateOutcome::Skipped => counts.skipped += 1,
                    CandidateOutcome::Refused => counts.refused += 1,
                }
            }

            for compared in &choice.comparisons {
                counts.compared += 1;
                counts.won += usize::from(compared.wins());
                counts.note_comparison_failure(compared);
            }

            for compared in &choice.between_winners {
                counts.between_winners += 1;
                counts.replaced += usize::from(compared.wins());
                counts.note_comparison_failure(compared);
            }
        }
        counts
    }

    // The candidates that failed or disagreed, each with its choice point's key, which are what a reader should look into.
    pub fn problems(&self) -> impl Iterator<Item = (&str, &str, &CandidateOutcome)> {
        self.choices.iter().flat_map(|choice| {
            choice
                .candidates
                .iter()
                .filter(|candidate| {
                    matches!(
                        candidate.outcome,
                        CandidateOutcome::Failed(_) | CandidateOutcome::Disagreed
                    )
                })
                .map(|candidate| {
                    (
                        choice.key.as_str(),
                        candidate.choice.as_str(),
                        &candidate.outcome,
                    )
                })
        })
    }

    fn write_self_comparisons(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let widest = |ratio: fn(&SelfComparison) -> f64| {
            self.self_comparisons
                .iter()
                .map(|compared| ratio(compared).abs())
                .fold(0.0, f64::max)
                * 100.0
        };
        let won = |comparison: fn(&SelfComparison) -> Comparison| {
            self.self_comparisons
                .iter()
                .filter(|compared| comparison(compared).wins())
                .count()
        };
        writeln!(
            f,
            "self comparisons: {}, {} won, {} with sides swapped; widest median round {:.2}%, widest in turn {:.2}%",
            self.self_comparisons.len(),
            won(|compared| compared.in_rounds),
            won(|compared| compared.in_rounds.inverted()),
            widest(|compared| change(compared.in_rounds.median_ppm)),
            widest(|compared| change(compared.in_turn_ppm)),
        )?;
        for compared in &self.self_comparisons {
            writeln!(
                f,
                "  {}: median round {:+.2}%, quartiles {:+.2}% to {:+.2}%, in turn {:+.2}%",
                compared.key,
                percent(compared.in_rounds.median_ppm),
                percent(compared.in_rounds.lower_quartile_ppm),
                percent(compared.in_rounds.upper_quartile_ppm),
                percent(compared.in_turn_ppm),
            )?;
        }
        Ok(())
    }
}

impl fmt::Display for TuningReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let counts = self.counts();
        writeln!(
            f,
            "{} choice points: {} timed, {} failed, {} disagreed, {} over memory, {} skipped, {} refused; {} compared in rounds, {} won; {} between winners, {} replaced",
            self.choices.len(),
            counts.timed,
            counts.failed,
            counts.disagreed,
            counts.over_memory,
            counts.skipped,
            counts.refused,
            counts.compared,
            counts.won,
            counts.between_winners,
            counts.replaced,
        )?;
        for (stage, (count, first)) in &counts.by_stage {
            writeln!(f, "  {stage:?}: {count}, first: {first}")?;
        }

        let referenced = |reference| {
            self.choices
                .iter()
                .filter(|choice| choice.second_reference == reference)
                .count()
        };
        writeln!(
            f,
            "second inputs: {} judged on the host, {} on the device, {} without",
            referenced(Some(SecondReference::Host)),
            referenced(Some(SecondReference::Device)),
            referenced(None),
        )?;
        for check in &self.checks {
            write!(f, "{check}")?;
        }

        if !self.self_comparisons.is_empty() {
            self.write_self_comparisons(f)?;
        }
        write!(f, "{}", self.spent)
    }
}

impl fmt::Display for PlanCheckReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "plan check: default {}; plan {}; {} dropped",
            measured(self.default_ns, self.default_bytes),
            measured(self.plan_ns, self.plan_bytes),
            self.dropped.len(),
        )?;
        if let Some(compared) = &self.against_default {
            writeln!(
                f,
                "  plan in rounds against default: median {:+.2}%, quartiles {:+.2}% to {:+.2}%",
                percent(compared.median_ppm),
                percent(compared.lower_quartile_ppm),
                percent(compared.upper_quartile_ppm),
            )?;
        }

        if let Some(failure) = &self.default_failure {
            writeln!(f, "  default failed: {failure:?}")?;
        }

        if self.default_disagreed {
            writeln!(f, "  default disagrees with the evaluated graph")?;
        }

        if self.default_over_limit {
            writeln!(f, "  default exceeds the memory limit")?;
        }

        for dropped in &self.dropped {
            writeln!(f, "  dropped {}: {:?}", dropped.key, dropped.reason)?;
        }
        Ok(())
    }
}

impl fmt::Display for TimeSpent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seconds = |nanoseconds: u64| Duration::from_nanos(nanoseconds).as_secs_f64();
        writeln!(
            f,
            "spent {:.1}s: export {:.1}s, build {:.1}s, create {:.1}s, run {:.1}s, check {:.1}s, schedules {:.1}s",
            seconds(self.total_ns),
            seconds(self.export_ns),
            seconds(self.build_ns),
            seconds(self.create_ns),
            seconds(self.run_ns),
            seconds(self.check_ns),
            seconds(self.schedules_ns),
        )
    }
}

fn percent(ppm: u32) -> f64 {
    change(ppm) * 100.0
}

// A time in milliseconds, or that nothing was timed.
pub fn milliseconds(nanoseconds: Option<u64>) -> String {
    nanoseconds.map_or_else(
        || "not timed".to_owned(),
        |nanoseconds| {
            format!(
                "{:.3} ms",
                Duration::from_nanos(nanoseconds).as_secs_f64() * 1e3
            )
        },
    )
}

fn measured(nanoseconds: Option<u64>, bytes: Option<u64>) -> String {
    let time = milliseconds(nanoseconds);
    bytes.map_or_else(|| time.clone(), |bytes| format!("{time}, {bytes} bytes"))
}
