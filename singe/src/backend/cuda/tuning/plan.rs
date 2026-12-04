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

const FINALISTS: usize = 8;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measured {
    pub agrees: bool,
    pub median: Duration,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeasureError {
    Failed(CandidateFailure),
    OverMemory(u64),
    Refused,
}

impl From<CandidateFailure> for MeasureError {
    fn from(failure: CandidateFailure) -> Self {
        Self::Failed(failure)
    }
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alternative {
    pub candidate: Candidate,
    pub median_ns: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoicePoint {
    pub key: String,
    pub default_ns: Option<u64>,
    pub default_bytes: Option<u64>,
    pub alternatives: Vec<Alternative>,
    pub chosen: Option<usize>,
}

pub type Plan = Vec<Option<usize>>;

pub fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

pub fn decide(
    key: String,
    candidates: &[Candidate],
    budget: Duration,
    measure: impl FnMut(&Candidate) -> Attempt<Measured, MeasureError>,
) -> (ChoicePoint, ChoiceReport) {
    decide_with_libraries(key, candidates, candidates.len(), budget, measure)
}

pub fn decide_with_libraries(
    key: String,
    candidates: &[Candidate],
    libraries_from: usize,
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
    let mut timed_before_libraries = 0;
    for (index, candidate) in candidates.iter().enumerate() {
        if index == libraries_from {
            started = Instant::now();
            timed_before_libraries = point.alternatives.len();
        }

        // Each part times at least one of its candidates.
        let timed_in_part = point.alternatives.len() > timed_before_libraries;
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
    // The fastest of many alike is only the luckiest, so only the fastest few are timed in rounds.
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

        // A cost both sides share moves a ratio between one comparison and the next, so two ratios against the first cannot say which of two winners is faster.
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

pub trait PlanRunner {
    fn run(&mut self, records: &TuningRecordSet) -> Attempt<Measured>;

    fn compare(
        &mut self,
        baseline: &TuningRecordSet,
        candidate: &TuningRecordSet,
    ) -> Attempt<Comparison>;
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanLimits {
    pub memory: Option<u64>,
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

    fn against_default(&mut self) -> Option<Comparison> {
        let empty = plan_records(self.points, &vec![None; self.plan.len()], self.environment);
        let plan = plan_records(self.points, &self.plan, self.environment);
        self.runner.compare(&empty, &plan).ok()
    }

    fn whole_plan_fault(
        &mut self,
        measured: &Attempt<Measured>,
        default: Option<&Measured>,
        limits: PlanLimits,
        report: &mut PlanCheckReport,
    ) -> Option<DropReason> {
        // What held in pieces should hold whole, and when it does not, nothing here can say which is at fault.
        let plan_time = match measured {
            Ok(run) if run.agrees => run.median,
            Ok(_) => return Some(DropReason::Disagreed),
            Err(failure) => return Some(DropReason::Failed(failure.clone())),
        };
        let default = default.filter(|default| default.agrees)?;
        if !limits.speed || !self.plan.iter().any(Option::is_some) {
            return None;
        }

        report.against_default = self.against_default();
        // Without rounds to read, one timing of each is judged by the same rule.
        let loses = report
            .against_default
            .or_else(|| Comparison::of(&[default.median], &[plan_time]))
            .is_some_and(|comparison| comparison.loses());
        loses.then_some(DropReason::Slower)
    }
}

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
    if let Some(reason) = checker.whole_plan_fault(&measured, default.as_ref(), limits, &mut report)
    {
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
