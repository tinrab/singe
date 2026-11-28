use std::{
    cmp::Reverse,
    time::{Duration, Instant},
};

use crate::backend::cuda::tuning::{
    comparison::Comparison,
    records::{TunedChoice, TunedRecord, TuningEnvironment, TuningRecordSet},
    report::{
        Attempt, CandidateFailure, CandidateOutcome, CandidateReport, ChoiceReport,
        ComparisonReport, DropReason, DroppedChoice, FailureStage, PlanCheckReport,
    },
};

// How many of a choice point's fastest candidates are timed in rounds, since the fastest of many alike is only the luckiest.
const FINALISTS: usize = 8;

// One candidate of a choice point, as the records that force it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub choices: Vec<(String, TunedChoice)>,
}

impl Candidate {
    pub fn describe(&self) -> String {
        if self.choices.is_empty() {
            return "default".to_owned();
        }
        self.choices
            .iter()
            .map(|(_, choice)| format!("{choice:?}"))
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

// A candidate's values judged, its time, and what it allocates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measured {
    pub agrees: bool,
    pub median: Duration,
    pub bytes: u64,
}

// What running one candidate can come to, short of being judged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeasureError {
    Failed(CandidateFailure),
    OverMemory(u64),
    // A library refused the configuration this candidate states.
    Refused,
}

impl From<CandidateFailure> for MeasureError {
    fn from(failure: CandidateFailure) -> Self {
        Self::Failed(failure)
    }
}

// Why a candidate that could not be judged failed, for a report to say.
impl From<MeasureError> for CandidateFailure {
    fn from(error: MeasureError) -> Self {
        match error {
            MeasureError::Failed(failure) => failure,
            MeasureError::OverMemory(bytes) => {
                Self::at(FailureStage::Run, format!("refused {bytes} bytes"))
            }
            MeasureError::Refused => {
                Self::at(FailureStage::Run, "a library refused its configuration")
            }
        }
    }
}

// A candidate that ran and agreed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alternative {
    pub candidate: Candidate,
    pub median_ns: u64,
    pub bytes: u64,
}

// One choice point, with what its candidates came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoicePoint {
    pub key: String,
    // The first candidate's time, which nothing has when it failed or disagreed.
    pub default_ns: Option<u64>,
    pub default_bytes: Option<u64>,
    pub alternatives: Vec<Alternative>,
    // The alternative this choice point keeps, if any.
    pub chosen: Option<usize>,
}

// Which alternative each choice point runs, or none for the path with no record.
pub type Plan = Vec<Option<usize>>;

pub fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

// Times `candidates` of one choice point, the first being what runs with no record, and returns what they came to.
// The fastest is only provisional until `confirm` times it against the first, and every candidate is free to win when the first failed or disagreed, since no record would then run something broken.
pub fn decide(
    key: String,
    candidates: &[Candidate],
    budget: Duration,
    measure: impl FnMut(&Candidate) -> Attempt<Measured, MeasureError>,
) -> (ChoicePoint, ChoiceReport) {
    decide_in_two(key, candidates, candidates.len(), budget, measure)
}

// As `decide`, with the candidates from `second` on taking a budget of their own, so what is costly to time and comes last still gets its turn.
pub fn decide_in_two(
    key: String,
    candidates: &[Candidate],
    second: usize,
    budget: Duration,
    mut measure: impl FnMut(&Candidate) -> Attempt<Measured, MeasureError>,
) -> (ChoicePoint, ChoiceReport) {
    let mut started = Instant::now();
    let mut point = ChoicePoint {
        key: key.clone(),
        default_ns: None,
        default_bytes: None,
        alternatives: Vec::new(),
        chosen: None,
    };
    let mut reports = Vec::with_capacity(candidates.len());
    let mut timed_before_second = 0;
    for (index, candidate) in candidates.iter().enumerate() {
        if index == second {
            started = Instant::now();
            timed_before_second = point.alternatives.len();
        }

        // Each part times at least one of its candidates.
        let timed_in_part = point.alternatives.len() > timed_before_second;
        let outcome = if started.elapsed() > budget && timed_in_part {
            CandidateOutcome::Skipped
        } else {
            let measured = measure(candidate);
            if let Ok(measured) = &measured
                && measured.agrees
            {
                let median_ns = nanoseconds(measured.median);
                if index == 0 {
                    point.default_ns = Some(median_ns);
                    point.default_bytes = Some(measured.bytes);
                }

                point.alternatives.push(Alternative {
                    candidate: candidate.clone(),
                    median_ns,
                    bytes: measured.bytes,
                });
            }

            outcome_of(&measured)
        };
        reports.push(CandidateReport {
            choice: candidate.describe(),
            outcome,
        });
    }

    let fastest = point
        .alternatives
        .iter()
        .enumerate()
        .min_by_key(|(_, alternative)| alternative.median_ns)
        .map(|(index, _)| index);
    point.chosen = fastest;
    (point, ChoiceReport::new(key, reports))
}

// Settles what `decide` found: the first stands unless one of the fastest wins when both are timed in rounds, which `compare` does, given what stands and then the candidate.
// A later winner must also win against the winner it would replace, since a cost both sides share moves a ratio between one comparison and the next, so two ratios against the first cannot say which of two winners is faster.
pub fn confirm(
    point: &mut ChoicePoint,
    report: &mut ChoiceReport,
    mut compare: impl FnMut(&Candidate, &Candidate) -> Attempt<Comparison, MeasureError>,
) {
    let Some(default_ns) = point.default_ns else {
        return;
    };

    let mut finalists = (1..point.alternatives.len())
        .filter(|&index| point.alternatives[index].median_ns < default_ns)
        .collect::<Vec<_>>();
    finalists.sort_by_key(|&index| point.alternatives[index].median_ns);
    finalists.truncate(FINALISTS);
    // In the order they were listed, which does not depend on how fast one timing made them look.
    finalists.sort_unstable();
    let first = point.alternatives[0].candidate.clone();
    let mut best = None;
    for index in finalists {
        let candidate = &point.alternatives[index].candidate;
        let compared = ComparisonReport::of(
            candidate.describe(),
            compare(&first, candidate).map_err(CandidateFailure::from),
        );
        let wins = compared.wins();
        report.comparisons.push(compared);
        if !wins {
            continue;
        }

        let Some(standing) = best else {
            best = Some(index);
            continue;
        };
        let standing = &point.alternatives[standing].candidate;
        let compared = ComparisonReport::of(
            format!("{} over {}", candidate.describe(), standing.describe()),
            compare(standing, candidate).map_err(CandidateFailure::from),
        );
        if compared.wins() {
            best = Some(index);
        }

        report.between_winners.push(compared);
    }

    point.chosen = Some(best.unwrap_or(0));
}

fn outcome_of(measured: &Attempt<Measured, MeasureError>) -> CandidateOutcome {
    match measured {
        Err(MeasureError::Failed(failure)) => CandidateOutcome::Failed(failure.clone()),
        Err(MeasureError::OverMemory(bytes)) => CandidateOutcome::OverMemory { bytes: *bytes },
        Err(MeasureError::Refused) => CandidateOutcome::Refused,
        Ok(measured) if !measured.agrees => CandidateOutcome::Disagreed,
        Ok(measured) => CandidateOutcome::Timed {
            median_ns: nanoseconds(measured.median),
            bytes: measured.bytes,
        },
    }
}

// What runs whole plans and says what they did, which is all that the logic here needs of a device.
pub trait PlanRunner {
    // Runs the graph under `records`.
    //
    // # Errors
    //
    // Returns why the plan could not be built or run.
    fn run(&mut self, records: &TuningRecordSet) -> Attempt<Measured>;

    // Times `candidate` against `baseline` in rounds.
    //
    // # Errors
    //
    // Returns why either could not be built or run.
    fn compare(
        &mut self,
        baseline: &TuningRecordSet,
        candidate: &TuningRecordSet,
    ) -> Attempt<Comparison>;
}

// The records a plan makes.
#[must_use]
pub fn plan_records(
    points: &[ChoicePoint],
    plan: &[Option<usize>],
    environment: Option<&TuningEnvironment>,
) -> TuningRecordSet {
    let mut records = TuningRecordSet::new(environment.cloned());
    for (point, chosen) in points.iter().zip(plan) {
        let Some(alternative) = chosen.and_then(|index| point.alternatives.get(index)) else {
            continue;
        };
        for (key, choice) in &alternative.candidate.choices {
            records.insert(
                key.clone(),
                TunedRecord {
                    choice: choice.clone(),
                    default_ns: point.default_ns,
                    best_ns: alternative.median_ns,
                    bytes: alternative.bytes,
                },
            );
        }
    }
    records
}

// What a check of a whole plan may do.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanLimits {
    pub memory: Option<u64>,
    // Whether a plan slower than the path with no records loses its records.
    pub speed: bool,
}

struct Checker<'a, R: PlanRunner> {
    points: &'a [ChoicePoint],
    plan: Plan,
    environment: Option<&'a TuningEnvironment>,
    runner: &'a mut R,
    dropped: Vec<DroppedChoice>,
}

impl<R: PlanRunner> Checker<'_, R> {
    fn run(&mut self, plan: &[Option<usize>]) -> Attempt<Measured> {
        let records = plan_records(self.points, plan, self.environment);
        self.runner.run(&records)
    }

    fn drop_choice(&mut self, index: usize, reason: DropReason) {
        self.plan[index] = None;
        self.dropped.push(DroppedChoice {
            key: self.points[index].key.clone(),
            reason,
        });
    }

    // Keeps those of `testing` that hold together with `kept`, halving to find those at fault, which it drops.
    fn keep_what_holds(&mut self, kept: &mut Vec<usize>, testing: &[usize]) {
        if testing.is_empty() {
            return;
        }

        let mut plan = vec![None; self.plan.len()];
        for &index in kept.iter().chain(testing) {
            plan[index] = self.plan[index];
        }

        let reason = match self.run(&plan) {
            Err(failure) => DropReason::Failed(failure),
            Ok(measured) if !measured.agrees => DropReason::Disagreed,
            Ok(_) => {
                kept.extend_from_slice(testing);
                return;
            }
        };
        if let [only] = testing {
            self.drop_choice(*only, reason);
            return;
        }

        let (left, right) = testing.split_at(testing.len() / 2);
        self.keep_what_holds(kept, left);
        self.keep_what_holds(kept, right);
    }

    // Drops what adds the most bytes over the path with no records, until what is left fits.
    fn fit(&mut self, kept: &[usize], limit: u64) -> Attempt<Measured> {
        let mut adding = kept.to_vec();
        adding.sort_by_key(|&index| {
            let point = &self.points[index];
            let bytes = self.plan[index]
                .and_then(|chosen| point.alternatives.get(chosen))
                .map_or(0, |alternative| alternative.bytes);
            Reverse(bytes.saturating_sub(point.default_bytes.unwrap_or(0)))
        });
        let mut measured = self.run(&self.plan.clone())?;
        for index in adding {
            if measured.bytes <= limit {
                break;
            }

            self.drop_choice(index, DropReason::OverMemory);
            measured = self.run(&self.plan.clone())?;
        }
        Ok(measured)
    }

    // The plan timed in rounds against the path with no records, since one timing of each can be noise.
    fn against_default(&mut self) -> Option<Comparison> {
        let empty = plan_records(self.points, &vec![None; self.plan.len()], self.environment);
        let plan = plan_records(self.points, &self.plan, self.environment);
        self.runner.compare(&empty, &plan).ok()
    }
}

// Runs the plan as a whole, against the path with no records, and returns the plan that holds, which loses what is at fault.
// What this returns does not fail, disagree, or exceed the limit, unless the path with no records does.
pub fn check_plan<R: PlanRunner>(
    points: &[ChoicePoint],
    plan: Plan,
    environment: Option<&TuningEnvironment>,
    limits: PlanLimits,
    runner: &mut R,
) -> (Plan, PlanCheckReport) {
    let mut report = PlanCheckReport::default();
    let chosen = (0..plan.len())
        .filter(|&index| plan[index].is_some())
        .collect::<Vec<_>>();
    if chosen.is_empty() {
        return (plan, report);
    }

    let empty = vec![None; plan.len()];
    let mut checker = Checker {
        points,
        plan,
        environment,
        runner,
        dropped: Vec::new(),
    };
    let default = match checker.run(&empty) {
        Ok(default) => {
            report.default_ns = Some(nanoseconds(default.median));
            report.default_bytes = Some(default.bytes);
            report.default_disagreed = !default.agrees;
            Some(default)
        }
        Err(failure) => {
            report.default_failure = Some(failure);
            None
        }
    };
    if let (Some(limit), Some(default)) = (limits.memory, &default)
        && default.bytes > limit
    {
        report.default_over_limit = true;
        for index in chosen {
            checker.drop_choice(index, DropReason::OverMemory);
        }

        report.dropped = checker.dropped;
        return (empty, report);
    }

    let mut kept = Vec::new();
    checker.keep_what_holds(&mut kept, &chosen);
    let mut measured = match limits.memory {
        Some(limit) => checker.fit(&kept, limit),
        None => checker.run(&checker.plan.clone()),
    };
    // What held in pieces should hold whole, and when it does not, nothing here can say which is at fault.
    let broken = match &measured {
        Ok(run) if run.agrees => None,
        Ok(_) => Some(DropReason::Disagreed),
        Err(failure) => Some(DropReason::Failed(failure.clone())),
    };
    let lose_everything = broken.or_else(|| {
        let plan_time = measured.as_ref().ok()?.median;
        let default = default.as_ref().filter(|default| default.agrees)?;
        if !limits.speed || !checker.plan.iter().any(Option::is_some) {
            return None;
        }

        report.against_default = checker.against_default();
        // Without rounds to read, one timing of each is judged by the same rule.
        let loses = report
            .against_default
            .or_else(|| Comparison::of(&[default.median], &[plan_time]))
            .is_some_and(|comparison| comparison.loses());
        loses.then_some(DropReason::Slower)
    });
    if let Some(reason) = lose_everything {
        for index in 0..checker.plan.len() {
            if checker.plan[index].is_some() {
                checker.drop_choice(index, reason.clone());
            }
        }

        measured = default.ok_or_else(|| CandidateFailure::at(FailureStage::Run, "no default"));
    }

    if let Ok(run) = &measured {
        report.plan_ns = Some(nanoseconds(run.median));
        report.plan_bytes = Some(run.bytes);
    }

    report.dropped = checker.dropped;
    (checker.plan, report)
}
