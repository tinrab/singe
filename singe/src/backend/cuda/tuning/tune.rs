use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet, VecDeque},
    env,
    hash::BuildHasher,
    iter,
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use singe_codegen::schedule::space::operand_lengths;
use singe_cuda::architecture::ComputeCapability;

use crate::{
    backend::{
        cuda::{
            codegen::{KernelRecorder, PlanningContext},
            compiled::{
                build::prepare::channels_last_convolution_chains,
                plan::{
                    fusion::{FusionPlan, GroupKind, ModuleKind, fusible_weights, plan_fusion},
                    group::module_parameters,
                    kernel::KernelFeasibility,
                    lowering::{CudaGraphProvider, LoweringPlan, LoweringPolicy},
                },
            },
            graph_binding::{InPlaceWritePlan, WritableInputs, graph_users},
            kernel_plan::{KernelInput, KernelParameters, KernelPlanner},
            kernel_tuning::{self, Outcome, PlannedKernel, TuningResult},
            runtime::runtime_for_device,
            tuning::{
                comparison::Comparison,
                keys::{
                    dependent_launch_key, fused_attention_key, group_key, library_key,
                    schedule_key, way_key, weight_key,
                },
                measure::{
                    Measurer, WholeGraphRunner, listed_library_choices, remove_abandoned_candidates,
                },
                plan::{
                    Alternative, Candidate, ChoicePoint, MeasureError, Plan, PlanLimits,
                    PlanRunner, check_plan, confirm, decide, decide_in_two, nanoseconds,
                    plan_records,
                },
                records::{
                    Measurement, TunedChoice, TunedRecord, TunedWay, TuningEnvironment,
                    TuningRecordSet,
                },
                reference::{Evaluated, evaluate},
                report::{
                    CandidateFailure, CandidateOutcome, CandidateReport, ChoiceReport,
                    ComparisonReport, FailureStage, TuningReport, milliseconds,
                },
                small_graph::{SmallGraph, restore_written, subgraph, whole_graph},
            },
        },
        registry::Operation,
    },
    device::Device,
    error::Result,
    graph::{
        Graph, GraphCompileOptions, GraphPrepareOptions,
        ir::{Graph as IrGraph, ValueId},
    },
    tensor::Tensor,
};

// How the tuning step runs.
#[derive(Debug, Clone)]
pub struct GraphTuneOptions {
    // The providers and libraries candidates may use.
    pub policy: LoweringPolicy,
    // The time after which a choice point times no more candidates, which does not count building them.
    pub choice_budget: Duration,
    // How many replays each candidate is timed over.
    pub runs: usize,
    // Whether generated kernels' schedules are searched too, once the other choices are made.
    pub schedules: bool,
    // How candidates are timed, which decides what can read the records: graphs, or programs.
    pub measurement: Measurement,
    // Where `Measurement::Program` builds its candidates.
    pub build_directory: PathBuf,
    // The most a whole plan may allocate for itself, without inputs, outputs, state, driver resources, or libraries' internal memory.
    pub memory_limit: Option<u64>,
    // Whether a whole plan slower than the path with no records loses its records.
    pub plan_speed: bool,
    // The time the search of generated kernels' schedules takes in all, which goes first to the kernels addressing the most bytes.
    pub schedule_budget: Duration,
    // How many programs compile at once under `Measurement::Program`, which never run beside a timing.
    pub build_jobs: usize,
    // Whether to time each choice point and whole plan against itself too, which says how far timing alone moves a comparison.
    pub self_comparisons: bool,
}

impl Default for GraphTuneOptions {
    fn default() -> Self {
        Self {
            policy: LoweringPolicy::default(),
            choice_budget: Duration::from_secs(10),
            runs: 25,
            schedules: true,
            measurement: Measurement::GraphReplay,
            build_directory: env::temp_dir().join("singe-tuning"),
            memory_limit: None,
            plan_speed: true,
            schedule_budget: Duration::from_secs(120),
            build_jobs: thread::available_parallelism()
                .map_or(1, |threads| (threads.get() / 2).max(1)),
            self_comparisons: false,
        }
    }
}

// A record of `choice` no timing has decided yet.
pub fn held_record(choice: &TunedChoice) -> TunedRecord {
    TunedRecord {
        choice: choice.clone(),
        default_ns: None,
        best_ns: 0,
        bytes: 0,
    }
}

fn holding(mut records: TuningRecordSet, choices: &[(String, TunedChoice)]) -> TuningRecordSet {
    for (key, choice) in choices {
        records.insert(key.clone(), held_record(choice));
    }
    records
}

// The records that force `candidate`.
pub fn forced_records(candidate: &Candidate, environment: &TuningEnvironment) -> TuningRecordSet {
    holding(
        TuningRecordSet::new(Some(environment.clone())),
        &candidate.choices,
    )
}

// Which libraries' own configurations a choice point lists, and the key their records go under.
#[derive(Default)]
struct LibraryChoices {
    providers: Vec<CudaGraphProvider>,
    key: String,
}

// What tuning reads of a graph compiled for the device it tunes on.
struct Analysis {
    ir: Arc<IrGraph>,
    order: Vec<ValueId>,
    planner: KernelPlanner,
    lowering: LoweringPlan,
    users: HashMap<ValueId, Vec<ValueId>>,
    outputs: HashSet<ValueId>,
    in_place: InPlaceWritePlan,
}

impl Analysis {
    fn create(placed: &Graph, device: Device, options: &GraphTuneOptions) -> Result<Self> {
        let compiled = placed.compile_with_options(
            GraphCompileOptions::new().with_cuda_providers(options.policy.graph_providers()),
        )?;
        let ir = channels_last_convolution_chains(compiled.shared_ir())?;
        let order = compiled.value_order().to_vec();
        let runtime = runtime_for_device(device)?;
        let context = PlanningContext {
            generated_convolutions: true,
            ..PlanningContext::for_runtime(&runtime)
        };
        let lowering = LoweringPlan::create(
            &ir,
            &order,
            &options.policy,
            &KernelFeasibility::new(&context),
        )?;
        let users = graph_users(&ir, &order)?;
        let outputs = ir.output_value_set();
        let in_place =
            InPlaceWritePlan::analyze(&ir, &order, &users, &outputs, WritableInputs::Every)?;
        Ok(Self {
            ir,
            order,
            planner: KernelPlanner::new(context),
            lowering,
            users,
            outputs,
            in_place,
        })
    }

    // The fusion groups the graph runs when records hold `assumed`.
    fn fusion(&self, assumed: &[(String, TunedChoice)]) -> Result<FusionPlan> {
        let records = holding(TuningRecordSet::new(None), assumed);
        plan_fusion(
            &self.ir,
            &self.order,
            &self.users,
            &self.outputs,
            &self.lowering,
            None,
            Some(&records),
            self.planner.has_tensor_cores(),
        )
    }
}

// What every choice point of one tuning run reads.
#[derive(Clone, Copy)]
struct Shared<'a> {
    analysis: &'a Analysis,
    evaluated: &'a Evaluated,
    environment: &'a TuningEnvironment,
    device: Device,
    options: &'a GraphTuneOptions,
}

// One search of choice points, with what it has found so far.
struct ChoiceSearch<'a, 'o> {
    shared: Shared<'a>,
    measurer: &'a mut Measurer<'o>,
    report: &'a mut TuningReport,
    // What this search assumes, which every candidate of it runs with.
    assumed: Vec<(String, TunedChoice)>,
    // The choice points decided already, by this search or an earlier one.
    keys: HashSet<String>,
    points: Vec<ChoicePoint>,
}

impl<'a, 'o> ChoiceSearch<'a, 'o> {
    const fn new(
        shared: Shared<'a>,
        measurer: &'a mut Measurer<'o>,
        report: &'a mut TuningReport,
        assumed: Vec<(String, TunedChoice)>,
        keys: HashSet<String>,
    ) -> Self {
        Self {
            shared,
            measurer,
            report,
            assumed,
            keys,
            points: Vec::new(),
        }
    }

    // What won each choice point this search decided.
    fn chosen(&self) -> Vec<(String, TunedChoice)> {
        self.points
            .iter()
            .filter_map(|point| point.chosen.and_then(|index| point.alternatives.get(index)))
            .flat_map(|alternative| alternative.candidate.choices.iter().cloned())
            .collect()
    }

    // Times one choice point's candidates on the small graph of `members`, and keeps what they came to.
    fn decide(
        &mut self,
        key: String,
        members: &[ValueId],
        outputs: &[ValueId],
        mut candidates: Vec<Candidate>,
        libraries: &LibraryChoices,
    ) {
        let Shared {
            analysis,
            evaluated,
            environment,
            options,
            device,
        } = self.shared;
        let small = match subgraph(
            &analysis.ir,
            evaluated,
            members,
            outputs,
            &analysis.in_place,
            device,
        ) {
            Ok(small) => small,
            Err(error) => {
                self.report.choices.push(ChoiceReport::failed(
                    key,
                    CandidateFailure::from_error(FailureStage::Graph, &error),
                ));
                return;
            }
        };
        // What libraries could run this with comes last, with a budget of its own, since a program's candidates take seconds to build.
        let ways = candidates.len();
        candidates.extend(self.library_candidates(&small, &key, libraries));
        let assumed = Candidate {
            choices: self.assumed.clone(),
        };
        let records_of = |candidate: &Candidate| {
            holding(forced_records(&assumed, environment), &candidate.choices)
        };
        let all_records = candidates.iter().map(&records_of).collect::<Vec<_>>();
        self.measurer.build_ahead(&small, &all_records);
        let measurer = &mut *self.measurer;
        let (mut point, mut report) = decide_in_two(
            key.clone(),
            &candidates,
            ways,
            options.choice_budget,
            |candidate| measurer.measure(&small, &records_of(candidate), options.memory_limit),
        );
        confirm(&mut point, &mut report, |first, candidate| {
            measurer.compare(&small, &records_of(first), &records_of(candidate))
        });
        report.second_reference = small.second.as_ref().map(|second| second.reference);
        tracing::info!(
            key = point.key.as_str(),
            "choice point {} of this graph chose {}",
            self.points.len() + 1,
            point
                .chosen
                .and_then(|index| point.alternatives.get(index))
                .map_or_else(
                    || "nothing".to_owned(),
                    |alternative| alternative.candidate.describe()
                ),
        );
        if options.self_comparisons {
            match measurer.self_comparison(&key, &small, &all_records[0]) {
                Ok(compared) => self.report.self_comparisons.push(compared),
                Err(error) => self.report.choices.push(ChoiceReport::failed(
                    format!("{key} timed against itself"),
                    error.into(),
                )),
            }
        }

        self.points.push(point);
        self.report.choices.push(report);
    }

    // The configurations each of `libraries` lists for the choice point `key` on `small`, taken from each list in turns, so one library's long list does not take the other's budget.
    fn library_candidates(
        &self,
        small: &SmallGraph,
        key: &str,
        libraries: &LibraryChoices,
    ) -> Vec<Candidate> {
        let mut lists = libraries
            .providers
            .iter()
            .map(|&provider| {
                let way = (
                    key.to_owned(),
                    TunedChoice::Way(TunedWay::Library(provider)),
                );
                let forced = Candidate {
                    choices: vec![way.clone()],
                };
                listed_library_choices(
                    small,
                    &holding(
                        forced_records(&forced, self.shared.environment),
                        &self.assumed,
                    ),
                    self.shared.device,
                    self.shared.options,
                    key,
                    provider,
                )
                .into_iter()
                .map(|choice| Candidate {
                    choices: vec![way.clone(), (libraries.key.clone(), choice)],
                })
                .collect::<VecDeque<_>>()
            })
            .collect::<Vec<_>>();
        let mut candidates = Vec::new();
        while lists.iter().any(|list| !list.is_empty()) {
            candidates.extend(lists.iter_mut().filter_map(VecDeque::pop_front));
        }
        candidates
    }

    // Finds and times what the graph can choose that is not decided already: fusion groups first, since whether a group runs at all decides which nodes have choices of their own, and then each node with more than one way to run.
    fn find(&mut self, fusion: &FusionPlan) -> Result<()> {
        if self
            .shared
            .options
            .policy
            .provider_enabled(CudaGraphProvider::Fusion)
        {
            self.find_groups(fusion)?;
        }
        self.find_nodes()
    }

    // Times each fusion group's parameters and running its members apart.
    fn find_groups(&mut self, fusion: &FusionPlan) -> Result<()> {
        let analysis = self.shared.analysis;
        let ir = &*analysis.ir;
        for group in fusion.groups() {
            let key = group_key(ir, &group.members)?;
            if !self.keys.insert(key.clone()) {
                continue;
            }

            let mut candidates = vec![Candidate {
                choices: Vec::new(),
            }];
            // The first of a module's parameters is its default, which the empty candidate runs.
            if let GroupKind::Module(kind) = &group.kind {
                let (parameter_key, parameters) = module_parameters(&analysis.planner, ir, kind)?;
                candidates.extend(parameters.into_iter().skip(1).map(|parameters| Candidate {
                    choices: vec![(parameter_key.clone(), TunedChoice::Parameters(parameters))],
                }));
            }

            candidates.push(Candidate {
                choices: vec![(key.clone(), TunedChoice::Way(TunedWay::Separate))],
            });
            self.decide(
                key,
                &group.members,
                &group.outputs,
                candidates,
                &LibraryChoices::default(),
            );
        }

        let weights = fusible_weights(ir, &analysis.order, &analysis.users, &analysis.outputs)?;
        for (matmul, weight) in weights {
            if fusion
                .groups()
                .iter()
                .any(|group| group.members.contains(&matmul))
            {
                continue;
            }

            let members = weight.members_with(matmul);
            let key = weight_key(ir, &members)?;
            if !self.keys.insert(key.clone()) {
                continue;
            }

            let candidates = vec![
                Candidate {
                    choices: Vec::new(),
                },
                Candidate {
                    choices: vec![(key.clone(), TunedChoice::Way(TunedWay::Generated))],
                },
            ];
            self.decide(
                key,
                &members,
                &[matmul],
                candidates,
                &LibraryChoices::default(),
            );
        }
        Ok(())
    }

    // Times the ways each node can run, the libraries and generated kernel parameters its lowering lists.
    fn find_nodes(&mut self) -> Result<()> {
        let analysis = self.shared.analysis;
        let ir = &*analysis.ir;
        let mut seen = HashSet::new();
        for &id in &analysis.order {
            let Ok(operation) = ir.required_operation_for_value(id) else {
                continue;
            };
            let Some(opcode) = operation.opcode() else {
                continue;
            };
            if !seen.insert(operation.id()) {
                continue;
            }

            let key = way_key(ir, id)?;
            if self.keys.contains(&key) {
                continue;
            }

            let providers = analysis
                .lowering
                .candidates(id)
                .iter()
                .map(|candidate| candidate.provider())
                .filter(|provider| {
                    !matches!(
                        provider,
                        CudaGraphProvider::Alias
                            | CudaGraphProvider::Kernel
                            | CudaGraphProvider::Fusion
                    )
                })
                .collect::<Vec<_>>();
            let metadata = operation
                .inputs()
                .iter()
                .map(|&input| {
                    Ok(KernelInput::new(
                        ir.required_value_data_type(input)?,
                        ir.required_value_layout(input)?.clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let (parameter_key, parameters) = analysis
                .planner
                .parameter_candidates(opcode, operation.attributes(), &metadata)
                .unwrap_or_else(|| (String::new(), Vec::new()));
            let mut candidates = providers
                .iter()
                .map(|&provider| Candidate {
                    choices: vec![(key.clone(), TunedChoice::Way(TunedWay::Library(provider)))],
                })
                .collect::<Vec<_>>();
            if analysis
                .lowering
                .node_supports(id, CudaGraphProvider::Kernel)
            {
                if parameters.is_empty() {
                    candidates.push(Candidate {
                        choices: vec![(key.clone(), TunedChoice::Way(TunedWay::Generated))],
                    });
                }

                candidates.extend(parameters.iter().map(|&parameters: &KernelParameters| {
                    Candidate {
                        choices: vec![
                            (key.clone(), TunedChoice::Way(TunedWay::Generated)),
                            (parameter_key.clone(), TunedChoice::Parameters(parameters)),
                        ],
                    }
                }));
            }

            if candidates.len() < 2 {
                continue;
            }

            let members = if is_paged_attention(opcode) {
                attention_results(ir, &analysis.order, id)?
            } else {
                operation.result_values().collect::<Vec<_>>()
            };
            // A library's own configurations are choices too, for those the policy enables.
            let libraries = LibraryChoices {
                providers: providers
                    .iter()
                    .copied()
                    .filter(|provider| {
                        matches!(
                            provider,
                            CudaGraphProvider::CublasLt | CudaGraphProvider::CudnnBackend
                        )
                    })
                    .collect(),
                key: library_key(ir, id)?,
            };
            self.keys.insert(key.clone());
            self.decide(key, &members, &members, candidates, &libraries);
        }
        Ok(())
    }
}

// A choice only a whole plan can judge, with what it leaves new already tuned for it.
struct WholeChoice {
    key: String,
    choice: TunedChoice,
    tuned: Vec<(String, TunedChoice)>,
}

// What one tuning run has decided, and what it reports.
struct Tuning<'a> {
    device: Device,
    options: &'a GraphTuneOptions,
    environment: TuningEnvironment,
    points: Vec<ChoicePoint>,
    report: TuningReport,
}

impl<'a> Tuning<'a> {
    fn create(device: Device, options: &'a GraphTuneOptions) -> Result<Self> {
        Ok(Self {
            device,
            options,
            environment: TuningEnvironment::current(device, options.measurement)?,
            points: Vec::new(),
            report: TuningReport::default(),
        })
    }

    // The plan of every choice point's own winner.
    fn chosen(&self) -> Plan {
        self.points.iter().map(|point| point.chosen).collect()
    }

    fn records(&self, plan: &Plan) -> TuningRecordSet {
        plan_records(&self.points, plan, Some(&self.environment))
    }

    // Times each choice point of `analysis` alone, and returns the choices only a whole plan can judge.
    fn tune_choice_points(
        &mut self,
        analysis: &Analysis,
        evaluated: &Evaluated,
        measurer: &mut Measurer<'_>,
    ) -> Result<Vec<WholeChoice>> {
        let shared = Shared {
            analysis,
            evaluated,
            environment: &self.environment,
            options: self.options,
            device: self.device,
        };
        let mut search = ChoiceSearch::new(
            shared,
            measurer,
            &mut self.report,
            Vec::new(),
            HashSet::new(),
        );
        search.find(&analysis.fusion(&[])?)?;
        let keys = search.keys;
        self.points = search.points;

        // Attention fused with its query's rotation, wherever a graph has one to fuse, is judged tuned for itself, so what it leaves new is timed first.
        let mut whole = Vec::new();
        let key = fused_attention_key(&analysis.ir);
        let fused = vec![(key.clone(), TunedChoice::FusedAttention)];
        let fusion = analysis.fusion(&fused)?;
        if fusion.groups().iter().any(|group| {
            matches!(
                group.kind,
                GroupKind::Module(ModuleKind::RotaryAttention(_))
            )
        }) {
            let mut search = ChoiceSearch::new(shared, measurer, &mut self.report, fused, keys);
            search.find(&fusion)?;
            whole.push(WholeChoice {
                key,
                choice: TunedChoice::FusedAttention,
                tuned: search.chosen(),
            });
        }

        // How a program launches its kernels, on targets that have the instructions.
        if self.options.measurement == Measurement::Program
            && runtime_for_device(self.device)?
                .architecture()
                .compute_capability()
                >= ComputeCapability::new(9, 0)
        {
            whole.push(WholeChoice {
                key: dependent_launch_key(&analysis.ir),
                choice: TunedChoice::DependentLaunch,
                tuned: Vec::new(),
            });
        }
        Ok(whole)
    }

    // Decides each whole-plan choice against the plan without it.
    fn decide_whole_choices(
        &mut self,
        runner: &mut WholeGraphRunner<'_>,
        choices: Vec<WholeChoice>,
    ) {
        for WholeChoice { key, choice, tuned } in choices {
            let base = self.records(&self.chosen());
            let candidates = [
                Candidate {
                    choices: Vec::new(),
                },
                Candidate {
                    choices: iter::once((key.clone(), choice)).chain(tuned).collect(),
                },
            ];
            let records_of = |candidate: &Candidate| holding(base.clone(), &candidate.choices);
            // Each is one decision of two whole plans, and a budget meant for many small graphs would skip the second on a large model.
            let (mut point, mut report) = decide(key, &candidates, Duration::MAX, |candidate| {
                runner
                    .run(&records_of(candidate))
                    .map_err(MeasureError::Failed)
            });
            confirm(&mut point, &mut report, |first, candidate| {
                runner
                    .compare(&records_of(first), &records_of(candidate))
                    .map_err(MeasureError::Failed)
            });
            self.points.push(point);
            self.report.choices.push(report);
        }
    }

    fn compare_with_itself(&mut self, runner: &mut WholeGraphRunner<'_>) {
        match runner.self_comparison("whole plan", &self.records(&self.chosen())) {
            Ok(compared) => self.report.self_comparisons.push(compared),
            Err(failure) => self.report.choices.push(ChoiceReport::failed(
                "whole plan timed against itself".to_owned(),
                failure,
            )),
        }
    }

    // Runs `plan` whole, and returns it without whatever failed, disagreed, did not fit, or made it slower.
    fn check(&mut self, plan: Plan, runner: &mut WholeGraphRunner<'_>) -> Plan {
        let limits = PlanLimits {
            memory: self.options.memory_limit,
            speed: self.options.plan_speed,
        };
        let (plan, check) = check_plan(&self.points, plan, Some(&self.environment), limits, runner);
        tracing::info!(
            "checked the whole plan: {} dropped, {} against {} without records",
            check.dropped.len(),
            milliseconds(check.plan_ns),
            milliseconds(check.default_ns),
        );
        self.report.checks.push(check);
        plan
    }

    // Searches the schedules of the generated kernels `plan` leaves, most bytes first, and returns `plan` with the schedules that win together.
    fn tune_schedules(
        &mut self,
        placed: &Graph,
        whole: &SmallGraph,
        plan: Plan,
        runner: &mut WholeGraphRunner<'_>,
    ) -> Result<Plan> {
        let recorder = KernelRecorder::new();
        let cuda = whole
            .cuda_options(
                &self.options.policy,
                self.records(&plan).measured_as(Measurement::GraphReplay),
            )
            .with_kernel_recorder(recorder.clone());
        let mut prepared =
            placed.prepare(GraphPrepareOptions::new(self.device).with_cuda_options(cuda))?;
        prepared.run(&whole.inputs)?;
        let started = Instant::now();
        let mut kernels = recorder
            .take()?
            .into_iter()
            .map(|planned| (launch_bytes(&planned), planned))
            .collect::<Vec<_>>();
        kernels.sort_by_key(|(bytes, _)| Reverse(*bytes));
        tracing::info!(
            "searching the schedules of {} generated kernels for up to {:?}",
            kernels.len(),
            self.options.schedule_budget,
        );
        let mut tuned = plan.clone();
        for (_, planned) in kernels {
            let key = schedule_key(&planned.kernel, &planned.bindings);
            let left = self
                .options
                .schedule_budget
                .saturating_sub(started.elapsed());
            if left.is_zero() {
                self.report.choices.push(ChoiceReport::failed(
                    key,
                    CandidateFailure::at(
                        FailureStage::Run,
                        "the schedule budget ran out before this kernel",
                    ),
                ));
                continue;
            }

            let search = kernel_tuning::tune(
                self.device,
                &planned.kernel,
                planned.schedule,
                &planned.bindings,
                kernel_tuning::TuneOptions {
                    budget: self.options.choice_budget.min(left),
                    rounds: self.options.runs,
                    ..kernel_tuning::TuneOptions::default()
                },
            );
            let result = match search {
                Ok(result) => result,
                Err(error) => {
                    self.report.choices.push(ChoiceReport::failed(
                        key,
                        CandidateFailure::from_error(FailureStage::Run, &error),
                    ));
                    continue;
                }
            };
            self.report.choices.push(ChoiceReport::new(
                key.clone(),
                result
                    .candidates
                    .iter()
                    .map(|(schedule, outcome)| CandidateReport {
                        choice: format!("{schedule:?}"),
                        outcome: schedule_outcome(outcome),
                    })
                    .collect(),
            ));
            if result.best != result.default {
                self.points.push(schedule_point(key, &result));
                tuned.push(Some(0));
            }
        }

        self.report.spent.schedules_ns += nanoseconds(started.elapsed());
        if tuned.len() == plan.len() {
            return Ok(plan);
        }

        // Each schedule won alone, on its own kernel, so what they do together is still to be shown, and the plan with them answers to the check again.
        let mut without = plan;
        without.resize(tuned.len(), None);
        let compared = runner.compare(&self.records(&without), &self.records(&tuned));
        let wins = compared.as_ref().is_ok_and(Comparison::wins);
        let mut report = ChoiceReport::new("schedules".to_owned(), Vec::new());
        report.comparisons.push(ComparisonReport::of(
            "every schedule that won alone".to_owned(),
            compared,
        ));
        self.report.choices.push(report);
        Ok(if wins {
            self.check(tuned, runner)
        } else {
            without
        })
    }

    fn into_records(self, plan: &Plan) -> TuningRecordSet {
        let mut records = self.records(plan);
        records.set_report(self.report);
        records
    }
}

// Measures what `graph` can choose on `device`, on `inputs`, and returns records that compiling and exporting read.
// Each choice point is timed alone, as its records will be read, against the values the graph evaluates to, and identical choice points are timed once.
// The whole plan is then checked, and what it returns loses whatever failed, disagreed, did not fit, or made it slower, which `TuningRecordSet::report` explains.
//
// # Errors
//
// Returns an error if the graph cannot be analyzed or evaluated, or a candidate list cannot be made.
pub fn tune_graph<S: BuildHasher>(
    graph: &Graph,
    inputs: &HashMap<String, Tensor, S>,
    device: Device,
    options: &GraphTuneOptions,
) -> Result<TuningRecordSet> {
    let started = Instant::now();
    if options.measurement == Measurement::Program {
        remove_abandoned_candidates(&options.build_directory);
    }

    let placed = graph.placed_on(device)?;
    let analysis = Analysis::create(&placed, device, options)?;
    tracing::info!(
        "tuning a graph of {} values, measured as {:?}",
        analysis.order.len(),
        options.measurement,
    );
    let inputs = inputs
        .iter()
        .map(|(name, tensor)| Ok((name.clone(), tensor.to_device(device)?)))
        .collect::<Result<HashMap<String, Tensor>>>()?;
    let evaluated = evaluate(&analysis.ir, &analysis.order, &inputs, device)?;
    let mut tuning = Tuning::create(device, options)?;
    let mut measurer = Measurer::for_choice_points(device, options);
    let whole_choices = tuning.tune_choice_points(&analysis, &evaluated, &mut measurer)?;

    // Each choice held alone, so now the plan they make must hold whole.
    let whole = whole_graph(&placed, &analysis.ir, &analysis.order, &evaluated, &inputs)?;
    // The expected values are on the host now, so only the plan's own tensors stay on the device.
    drop(evaluated);
    let mut runner = WholeGraphRunner::new(&whole, device, options);
    tuning.decide_whole_choices(&mut runner, whole_choices);
    if options.self_comparisons {
        tuning.compare_with_itself(&mut runner);
    }

    let mut plan = tuning.check(tuning.chosen(), &mut runner);
    if options.schedules {
        plan = tuning.tune_schedules(&placed, &whole, plan, &mut runner)?;
    }

    // The runs wrote the caller's tensors, which now get back what they held.
    restore_written(&whole)?;
    tuning.report.spent.add(measurer.spent());
    tuning.report.spent.add(runner.spent());
    tuning.report.spent.total_ns = nanoseconds(started.elapsed());
    tracing::info!(
        "tuned the graph in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    Ok(tuning.into_records(&plan))
}

// The choice point of a schedule that won its own search.
fn schedule_point(key: String, result: &TuningResult) -> ChoicePoint {
    let median_ns = |schedule| result.median(schedule).map_or(0, nanoseconds);
    ChoicePoint {
        key: key.clone(),
        default_ns: Some(median_ns(result.default)),
        default_bytes: None,
        alternatives: vec![Alternative {
            candidate: Candidate {
                choices: vec![(key, TunedChoice::Schedule(result.best))],
            },
            median_ns: median_ns(result.best),
            bytes: 0,
        }],
        chosen: Some(0),
    }
}

fn schedule_outcome(outcome: &Outcome) -> CandidateOutcome {
    match outcome {
        Outcome::Timed(median) => CandidateOutcome::Timed {
            median_ns: nanoseconds(*median),
            bytes: 0,
        },
        Outcome::Failed(failure) => CandidateOutcome::Failed(failure.clone()),
        Outcome::Disagreed => CandidateOutcome::Disagreed,
        Outcome::Skipped => CandidateOutcome::Skipped,
    }
}

// Whether `opcode` is one of the two results of paged attention, which run as one node.
const fn is_paged_attention(opcode: Operation) -> bool {
    matches!(
        opcode,
        Operation::PagedAttentionOutput
            | Operation::PagedAttentionLse
            | Operation::PagedMlaAttentionOutput
            | Operation::PagedMlaAttentionLse
    )
}

// The values of both results of the attention node producing `id`, in order, so a small graph computes them together.
fn attention_results(ir: &IrGraph, order: &[ValueId], id: ValueId) -> Result<Vec<ValueId>> {
    let operation = ir.required_operation_for_value(id)?;
    let inputs = operation.inputs();
    let mut results = Vec::new();
    for &other in order {
        let candidate = ir.required_operation_for_value(other)?;
        if candidate.inputs() == inputs
            && candidate.attributes() == operation.attributes()
            && candidate.opcode().is_some_and(is_paged_attention)
        {
            results.push(other);
        }
    }
    Ok(results)
}

// The bytes `planned` addresses in one launch, which ranks kernels for the search of schedules: most generated kernels are bound by memory, and bytes need no timing to count.
fn launch_bytes(planned: &PlannedKernel) -> u64 {
    operand_lengths(&planned.kernel, &planned.bindings.sizes).map_or(0, |lengths| {
        lengths
            .iter()
            .zip(&planned.kernel.operands)
            .map(|(&length, operand)| {
                length.saturating_mul(u64::try_from(operand.element.size_bytes()).unwrap_or(0))
            })
            .fold(0, u64::saturating_add)
    })
}
