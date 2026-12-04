// Tuning is one explicit step: `tune_graph` measures what a graph can choose, and compiling and exporting read the records it returns and never measure.
//
// A choice point is a set of nodes and the mutually exclusive ways to run them, and a record states its winner outright, keyed by everything the winner depends on.
// The tuner forces one candidate at a time through the ordinary compile path, so what it times is what a graph runs.
// `tune_graph` runs in stages:
// - it compiles the graph once (`Analysis`) and evaluates it, which is what every candidate is compared against;
// - it times each choice point on a small graph cut around it (`timed_graph`, `measure::Measurer`), fusion groups first, with `plan::decide_with_libraries` and `plan::confirm`;
// - it decides the choices only a whole graph can judge, each tuned for itself first;
// - it checks the whole plan (`plan::check_plan`), which drops what fails, disagrees, does not fit, or makes the graph slower;
// - it searches the schedules of the generated kernels the plan leaves (`kernel_tuning`), keeps them if they win together, and checks the plan again.
// The measurement, graph replay or program, comes from `GraphTuneOptions` alone, and records hold only where they were measured.

mod comparison;
mod keys;
mod library;
mod measure;
mod plan;
mod records;
pub(crate) mod reference;
mod report;
mod timed_graph;
pub(crate) mod timing;
mod tune;

pub use self::{
    comparison::Comparison,
    keys::{
        fused_attention_key, group_key, library_key, parameter_key, schedule_key, way_key,
        weight_key,
    },
    library::{ForcedLibrary, LibraryRecorder, build_forced},
    records::{
        Measurement, RecordCoverage, TunedChoice, TunedRecord, TunedWay, TuningEnvironment,
        TuningRecordSet,
    },
    report::{
        CandidateFailure, CandidateOutcome, CandidateReport, ChoiceReport, ComparisonReport,
        DropReason, DroppedChoice, FailureStage, OutcomeCounts, PlanCheckReport, SecondReference,
        SelfComparison, TimeSpent, TuningReport,
    },
    tune::{GraphTuneOptions, tune_graph},
};

#[cfg(test)]
mod plan_tests;
#[cfg(test)]
mod tests;
