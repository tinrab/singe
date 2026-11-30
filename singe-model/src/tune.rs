//! Tuning settings, read the same way by `singe export`, `singe serve`, a server config's `tune` table, and the examples.

#[cfg(feature = "cuda_13_4")]
use std::{collections::HashMap, fs, path::Path};
use std::{path::PathBuf, time::Duration};

use bytesize::ByteSize;
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda_13_4")]
use singe::{
    Device, Tensor,
    backend::cuda::{
        LoweringPolicy,
        export::{GpuArchitecture, compiled::program_target},
        tuning::{GraphTuneOptions, Measurement, TuningRecordSet, tune_graph},
    },
    graph::Graph,
};

use crate::error::{Error, Result};

/// A preset for the settings a run leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TuneLevel {
    /// Each choice point timed for up to 1 s over 5 runs, without schedules.
    Quick,
    /// Each choice point timed for up to 10 s over 25 runs, then generated kernels' schedules searched for up to 2 minutes.
    #[default]
    Default,
}

/// Whether to tune, and how: read records, or measure them with these settings.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TuneConfig {
    /// Measures on the local GPU; giving `records` instead reads them.
    pub enabled: bool,
    /// Records to read instead of measuring.
    pub records: Option<PathBuf>,
    /// Where measured records are saved.
    pub save_records: Option<PathBuf>,
    /// A safetensors file of the inputs tuning runs on, for models that run on files.
    pub inputs: Option<PathBuf>,
    /// The preset for the settings left out, `default` when this is left out too.
    pub level: Option<TuneLevel>,
    /// The time per choice point.
    #[serde(with = "humantime_serde")]
    pub budget: Option<Duration>,
    /// The timed runs per candidate.
    pub runs: Option<usize>,
    /// Whether generated kernels' schedules are searched.
    pub schedules: Option<bool>,
    /// The time to search schedules across every graph a run tunes.
    #[serde(with = "humantime_serde")]
    pub schedule_budget: Option<Duration>,
    /// The most memory a whole plan may allocate for itself.
    pub memory_limit: Option<ByteSize>,
    /// How many programs compile at once, which only measuring exported programs does.
    pub jobs: Option<usize>,
    /// Also times each choice point, and the whole plan, against itself.
    pub self_comparisons: bool,
}

impl TuneConfig {
    /// Returns whether any setting applies only to measuring, which reading records skips.
    const fn has_measuring_settings(&self) -> bool {
        self.level.is_some()
            || self.budget.is_some()
            || self.runs.is_some()
            || self.schedules.is_some()
            || self.schedule_budget.is_some()
            || self.memory_limit.is_some()
            || self.jobs.is_some()
            || self.self_comparisons
            || self.save_records.is_some()
    }

    /// Returns these settings when they ask for tuning, or `None` when they leave it off.
    ///
    /// # Errors
    ///
    /// Returns an error if settings for measuring are given with tuning off, or if `records` is given with tuning enabled or with settings for measuring, since reading records measures nothing.
    pub fn get_enabled(&self) -> Result<Option<Self>> {
        if self.records.is_some() && (self.enabled || self.has_measuring_settings()) {
            return Err(Error::invalid(
                "tuning records with tuning enabled or settings for measuring, which reading records skips",
            ));
        }

        if self.enabled || self.records.is_some() {
            return Ok(Some(self.clone()));
        }

        if self.has_measuring_settings() || self.inputs.is_some() {
            return Err(Error::invalid(
                "tuning settings without tuning enabled or records to read",
            ));
        }
        Ok(None)
    }

    /// Returns the options tuning measures with, which the level fills in where these settings leave a value out.
    #[cfg(feature = "cuda_13_4")]
    fn options(&self, policy: LoweringPolicy, measurement: Measurement) -> GraphTuneOptions {
        let defaults = GraphTuneOptions::default();
        let (budget, runs, schedules) = match self.level.unwrap_or_default() {
            TuneLevel::Quick => (Duration::from_secs(1), 5, false),
            TuneLevel::Default => (defaults.choice_budget, defaults.runs, defaults.schedules),
        };
        GraphTuneOptions {
            policy,
            measurement,
            choice_budget: self.budget.unwrap_or(budget),
            runs: self.runs.unwrap_or(runs),
            schedules: self.schedules.unwrap_or(schedules),
            schedule_budget: self.schedule_budget.unwrap_or(defaults.schedule_budget),
            memory_limit: self.memory_limit.as_ref().map(ByteSize::as_u64),
            build_jobs: self.jobs.unwrap_or(defaults.build_jobs),
            self_comparisons: self.self_comparisons,
            ..defaults
        }
    }

    /// Returns the records `records` names, made for `architecture` when that is given, or those tuning the graphs `graphs` returns measures, saved to `save_records`.
    ///
    /// # Errors
    ///
    /// Returns an error if the records were made elsewhere, `jobs` is given for graphs run in process, or building the graphs, tuning, or saving fails.
    #[cfg(feature = "cuda_13_4")]
    pub fn get_records(
        &self,
        measurement: Measurement,
        architecture: Option<GpuArchitecture>,
        device: Device,
        policy: LoweringPolicy,
        graphs: impl FnOnce() -> Result<Vec<(Graph, HashMap<String, Tensor>)>>,
    ) -> Result<TuningRecordSet> {
        if let Some(path) = &self.records {
            let records = TuningRecordSet::read(path)?;
            if let Some(mismatch) = records.mismatch(architecture, None, measurement) {
                return Err(Error::invalid(format!(
                    "tuning records {} made {mismatch}",
                    path.display()
                )));
            }

            return Ok(records);
        }

        if measurement == Measurement::GraphReplay && self.jobs.is_some() {
            return Err(Error::invalid(
                "tuning jobs, which only measuring exported programs compiles",
            ));
        }

        let records = tune_graphs(&graphs()?, device, &self.options(policy, measurement))?;
        if let Some(report) = records.report() {
            tracing::info!(
                "tuned {} records: {}",
                records.len(),
                report.to_string().lines().next().unwrap_or_default()
            );
            tracing::debug!("tuning report:\n{report}");
        }

        if let Some(save) = &self.save_records {
            write_records(&records, save)?;
        }
        Ok(records)
    }

    /// Returns the records a program for `architecture` reads, as [`Self::get_records`] returns them, which only a GPU of that architecture can measure.
    /// They are saved where `save_records` says, or as `tuning.json` in `output`, beside the program.
    ///
    /// # Errors
    ///
    /// Returns an error if the records were made elsewhere, the local GPU cannot measure for `architecture`, or tuning or saving fails.
    #[cfg(feature = "cuda_13_4")]
    pub fn get_program_records(
        &self,
        architecture: GpuArchitecture,
        device: Device,
        policy: LoweringPolicy,
        output: &Path,
        graphs: impl FnOnce() -> Result<Vec<(Graph, HashMap<String, Tensor>)>>,
    ) -> Result<TuningRecordSet> {
        let records =
            self.get_records(Measurement::Program, Some(architecture), device, policy, || {
                let local = program_target(device)
                    .ok_or_else(|| Error::invalid("tuning without a GPU and nvcc to measure on"))?;
                if local != architecture {
                    return Err(Error::invalid(format!(
                        "tuning for {architecture} on a {local} GPU, which measures only its own architecture"
                    )));
                }

                graphs()
            })?;
        if self.save_records.is_none() {
            write_records(&records, &output.join("tuning.json"))?;
        }
        Ok(records)
    }
}

/// Writes `records` to `path`, making its directory.
#[cfg(feature = "cuda_13_4")]
fn write_records(records: &TuningRecordSet, path: &Path) -> Result<()> {
    if let Some(directory) = path
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
    {
        fs::create_dir_all(directory).map_err(Error::io(directory))?;
    }

    records.write(path)?;
    Ok(())
}

/// Tunes each graph on its inputs and merges what each found, as for the steps of one program or the sizes of one step, whose keys differ.
/// The schedule budget covers all of them: each graph searches schedules for what the graphs before it left, so the first graphs, such as a decoder's one-token step, come first.
#[cfg(feature = "cuda_13_4")]
fn tune_graphs(
    graphs: &[(Graph, HashMap<String, Tensor>)],
    device: Device,
    options: &GraphTuneOptions,
) -> Result<TuningRecordSet> {
    let mut options = options.clone();
    let mut merged: Option<TuningRecordSet> = None;
    for (index, (graph, inputs)) in graphs.iter().enumerate() {
        tracing::info!("tuning graph {} of {}", index + 1, graphs.len());
        let records = tune_graph(graph, inputs, device, &options)?;
        let searched = records
            .report()
            .map_or(0, |report| report.spent.schedules_ns);
        options.schedule_budget = options
            .schedule_budget
            .saturating_sub(Duration::from_nanos(searched));
        match &mut merged {
            Some(merged) => merged.merge(records)?,
            None => merged = Some(records),
        }
    }
    merged.ok_or_else(|| Error::invalid("tuning no graphs"))
}
