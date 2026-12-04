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

use crate::{
    backend::cuda::{
        codegen::{KernelRecorder, PlanningContext},
        compiled::{
            build::{lower::results::projected_node, prepare::channels_last_convolution_chains},
            plan::{
                fusion::{FusionPlan, GroupKind, ModuleKind, fusible_weights, plan_fusion},
                group::module_parameters,
                kernel::KernelFeasibility,
                lowering::{CudaGraphProvider, LoweringPlan, LoweringPolicy},
            },
        },
        graph_binding::{InPlaceWritePlan, WritableInputs, graph_users},
        kernel_plan::{KernelInput, KernelPlanner},
        kernel_tuning::{self, Outcome, PlannedKernel, TuningResult},
        runtime::runtime_for_device,
        tuning::{
            comparison::Comparison,
            keys::{
                fused_attention_key, group_key, library_key, schedule_key, way_key, weight_key,
            },
            measure::{
                Measurer, WholeGraphRunner, listed_library_choices, remove_abandoned_candidates,
            },
            plan::{
                Alternative, Candidate, ChoicePoint, MeasureError, Plan, PlanLimits, PlanRunner,
                check_plan, confirm, decide, decide_with_libraries, nanoseconds, plan_records,
            },
            records::{
                Measurement, TunedChoice, TunedRecord, TunedWay, TuningEnvironment, TuningRecordSet,
            },
            reference::{Evaluated, evaluate},
            report::{
                CandidateFailure, CandidateOutcome, CandidateReport, ChoiceReport,
                ComparisonReport, FailureStage, TuningReport, milliseconds,
            },
            timed_graph::{TimedGraph, restore_written, subgraph, whole_graph},
        },
    },
    device::Device,
    error::Result,
    graph::{
        Graph, GraphCompileOptions, GraphPrepareOptions,
        ir::{Graph as IrGraph, ValueId},
    },
    tensor::Tensor,
};

#[derive(Debug, Clone)]
pub struct GraphTuneOptions {
    pub policy: LoweringPolicy,
    pub choice_budget: Duration,
    pub runs: usize,
    pub schedules: bool,
    pub measurement: Measurement,
    pub build_directory: PathBuf,
    pub memory_limit: Option<u64>,
    pub plan_speed: bool,
    pub schedule_budget: Duration,
    pub build_jobs: usize,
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

pub fn untimed_record(choice: &TunedChoice) -> TunedRecord {
    TunedRecord {
        choice: choice.clone(),
        default_ns: None,
        best_ns: 0,
        bytes: 0,
    }
}

fn with_choices(
    mut records: TuningRecordSet,
    choices: &[(String, TunedChoice)],
) -> TuningRecordSet {
    for (key, choice) in choices {
        records.insert(key.clone(), untimed_record(choice));
    }
    records
}

pub fn forced_records(candidate: &Candidate, environment: &TuningEnvironment) -> TuningRecordSet {
    with_choices(
        TuningRecordSet::new(Some(environment.clone())),
        &candidate.choices,
    )
}

#[derive(Default)]
struct LibraryChoices {
    providers: Vec<CudaGraphProvider>,
    key: String,
}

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

    fn fusion(&self, assumed: &[(String, TunedChoice)]) -> Result<FusionPlan> {
        let records = with_choices(TuningRecordSet::new(None), assumed);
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

#[derive(Clone, Copy)]
struct Shared<'a> {
    analysis: &'a Analysis,
    evaluated: &'a Evaluated,
    environment: &'a TuningEnvironment,
    device: Device,
    options: &'a GraphTuneOptions,
}

struct ChoiceSearch<'a, 'o> {
    shared: Shared<'a>,
    measurer: &'a mut Measurer<'o>,
    report: &'a mut TuningReport,
    assumed: Vec<(String, TunedChoice)>,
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

    fn chosen(&self) -> Vec<(String, TunedChoice)> {
        self.points
            .iter()
            .filter_map(|point| point.chosen.and_then(|index| point.alternatives.get(index)))
            .flat_map(|alternative| alternative.candidate.choices.iter().cloned())
            .collect()
    }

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
        let timed = match subgraph(
            &analysis.ir,
            evaluated,
            members,
            outputs,
            &analysis.in_place,
            device,
        ) {
            Ok(timed) => timed,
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
        candidates.extend(self.library_candidates(&timed, &key, libraries));
        let assumed = Candidate {
            choices: self.assumed.clone(),
        };
        let records_of = |candidate: &Candidate| {
            with_choices(forced_records(&assumed, environment), &candidate.choices)
        };
        let all_records = candidates.iter().map(&records_of).collect::<Vec<_>>();
        self.measurer.build_ahead(&timed, &all_records);
        let measurer = &mut *self.measurer;
        let (mut point, mut report) = decide_with_libraries(
            key.clone(),
            &candidates,
            ways,
            options.choice_budget,
            |candidate| measurer.measure(&timed, &records_of(candidate), options.memory_limit),
        );
        confirm(&mut point, &mut report, |first, candidate| {
            measurer.compare(&timed, &records_of(first), &records_of(candidate))
        });
        report.second_reference = timed.second.as_ref().map(|second| second.reference);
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
            match measurer.self_comparison(&key, &timed, &all_records[0]) {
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

    fn library_candidates(
        &self,
        timed: &TimedGraph,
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
                    timed,
                    &with_choices(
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
        // Taking from each list in turn keeps one library's long list from taking the other's budget.
        while lists.iter().any(|list| !list.is_empty()) {
            candidates.extend(lists.iter_mut().filter_map(VecDeque::pop_front));
        }
        candidates
    }

    fn find(&mut self, fusion: &FusionPlan) -> Result<()> {
        if self
            .shared
            .options
            .policy
            .provider_enabled(CudaGraphProvider::Fusion)
        {
            self.find_groups(fusion)?;
            self.find_weights(fusion)?;
        }
        self.find_nodes()
    }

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
            let module = match &group.kind {
                GroupKind::Module(kind) => module_parameters(&analysis.planner, ir, kind)?,
                _ => None,
            };
            // The first of a module's parameters is its default, which the empty candidate runs.
            if let Some((parameter_key, parameters)) = module {
                candidates.extend(parameters.into_iter().skip(1).map(|parameters| Candidate {
                    choices: vec![(parameter_key.clone(), TunedChoice::Parameters(parameters))],
                }));
            }

            if is_separable(&group.kind) {
                candidates.push(Candidate {
                    choices: vec![(key.clone(), TunedChoice::Way(TunedWay::Separate))],
                });
            }

            if candidates.len() < 2 {
                continue;
            }

            self.decide(
                key,
                &group.members,
                &group.outputs,
                candidates,
                &LibraryChoices::default(),
            );
        }
        Ok(())
    }

    fn find_weights(&mut self, fusion: &FusionPlan) -> Result<()> {
        let analysis = self.shared.analysis;
        let ir = &*analysis.ir;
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

    fn find_nodes(&mut self) -> Result<()> {
        let analysis = self.shared.analysis;
        let ir = &*analysis.ir;
        let mut seen = HashSet::new();
        for &id in &analysis.order {
            let Ok(operation) = ir.required_operation_for_value(id) else {
                continue;
            };
            if operation.opcode().is_none() || !seen.insert(operation.id()) {
                continue;
            }

            let key = way_key(ir, id)?;
            if self.keys.contains(&key) {
                continue;
            }

            let (candidates, libraries) = self.node_candidates(id, &key)?;
            if candidates.len() < 2 {
                continue;
            }

            let members = node_results(ir, &analysis.order, id)?;
            self.keys.insert(key.clone());
            self.decide(key, &members, &members, candidates, &libraries);
        }
        Ok(())
    }

    fn node_candidates(&self, id: ValueId, key: &str) -> Result<(Vec<Candidate>, LibraryChoices)> {
        let analysis = self.shared.analysis;
        let ir = &*analysis.ir;
        let operation = ir.required_operation_for_value(id)?;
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
        let way = |way| (key.to_owned(), TunedChoice::Way(way));
        let mut candidates = providers
            .iter()
            .map(|&provider| Candidate {
                choices: vec![way(TunedWay::Library(provider))],
            })
            .collect::<Vec<_>>();
        if analysis
            .lowering
            .node_supports(id, CudaGraphProvider::Kernel)
        {
            let inputs = operation
                .inputs()
                .iter()
                .map(|&input| {
                    Ok(KernelInput::new(
                        ir.required_value_data_type(input)?,
                        ir.required_value_layout(input)?.clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let parameters = operation.opcode().and_then(|opcode| {
                analysis
                    .planner
                    .parameter_candidates(opcode, operation.attributes(), &inputs)
            });
            match parameters {
                Some((parameter_key, parameters)) if !parameters.is_empty() => {
                    candidates.extend(parameters.into_iter().map(|parameters| Candidate {
                        choices: vec![
                            way(TunedWay::Generated),
                            (parameter_key.clone(), TunedChoice::Parameters(parameters)),
                        ],
                    }));
                }
                _ => candidates.push(Candidate {
                    choices: vec![way(TunedWay::Generated)],
                }),
            }
        }

        // A library's own configurations are choices too, for those the policy enables.
        let libraries = LibraryChoices {
            providers: providers
                .into_iter()
                .filter(|provider| {
                    matches!(
                        provider,
                        CudaGraphProvider::CublasLt | CudaGraphProvider::CudnnBackend
                    )
                })
                .collect(),
            key: library_key(ir, id)?,
        };
        Ok((candidates, libraries))
    }
}

struct WholeChoice {
    key: String,
    choice: TunedChoice,
    tuned: Vec<(String, TunedChoice)>,
}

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

    fn chosen(&self) -> Plan {
        self.points.iter().map(|point| point.chosen).collect()
    }

    fn records(&self, plan: &Plan) -> TuningRecordSet {
        plan_records(&self.points, plan, Some(&self.environment))
    }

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

        Ok(whole)
    }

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
            let records_of = |candidate: &Candidate| with_choices(base.clone(), &candidate.choices);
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

    fn tune_schedules(
        &mut self,
        placed: &Graph,
        whole: &TimedGraph,
        plan: Plan,
        runner: &mut WholeGraphRunner<'_>,
    ) -> Result<Plan> {
        let kernels = self.planned_kernels(placed, whole, &plan)?;
        tracing::info!(
            "searching the schedules of {} generated kernels for up to {:?}",
            kernels.len(),
            self.options.schedule_budget,
        );
        let started = Instant::now();
        let mut tuned = plan.clone();
        for planned in kernels {
            let left = self
                .options
                .schedule_budget
                .saturating_sub(started.elapsed());
            if let Some(point) = self.search_schedule(&planned, left) {
                self.points.push(point);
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

    fn planned_kernels(
        &self,
        placed: &Graph,
        whole: &TimedGraph,
        plan: &Plan,
    ) -> Result<Vec<PlannedKernel>> {
        let recorder = KernelRecorder::new();
        let cuda = whole
            .cuda_options(
                &self.options.policy,
                self.records(plan).measured_as(Measurement::GraphReplay),
            )
            .with_kernel_recorder(recorder.clone());
        let mut prepared =
            placed.prepare(GraphPrepareOptions::new(self.device).with_cuda_options(cuda))?;
        prepared.run(&whole.inputs)?;
        let mut kernels = recorder.take()?;
        // The budget goes first to the kernels addressing the most bytes, since most generated kernels are bound by memory, and bytes need no timing to count.
        kernels.sort_by_cached_key(|planned| Reverse(launch_bytes(planned)));
        Ok(kernels)
    }

    fn search_schedule(&mut self, planned: &PlannedKernel, left: Duration) -> Option<ChoicePoint> {
        let key = schedule_key(&planned.kernel, &planned.bindings);
        if left.is_zero() {
            self.report.choices.push(ChoiceReport::failed(
                key,
                CandidateFailure::at(
                    FailureStage::Run,
                    "the schedule budget ran out before this kernel",
                ),
            ));
            return None;
        }

        let search = kernel_tuning::tune(
            self.device,
            &planned.kernel,
            planned.schedule,
            &planned.bindings,
            kernel_tuning::TuneOptions {
                budget: self.options.choice_budget.min(left),
                rounds: self.options.runs,
            },
        );
        let result = match search {
            Ok(result) => result,
            Err(error) => {
                self.report.choices.push(ChoiceReport::failed(
                    key,
                    CandidateFailure::from_error(FailureStage::Run, &error),
                ));
                return None;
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
        (result.best != result.default).then(|| schedule_point(key, &result))
    }

    fn into_records(self, plan: &Plan) -> TuningRecordSet {
        let mut records = self.records(plan);
        records.set_report(self.report);
        records
    }
}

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

fn is_separable(kind: &GroupKind) -> bool {
    // Fusing memory-bound members only saves traffic, as vLLM and FlashInfer fuse norms, activations and residual adds by rule.
    // A group whose separate form can run a library matmul or attention may lose to it, and the rotary cache write's kernel lost to its members run apart at every SmolLM2 size, by up to 29%.
    matches!(kind, GroupKind::Contraction { .. } | GroupKind::Module(_))
}

fn node_results(ir: &IrGraph, order: &[ValueId], id: ValueId) -> Result<Vec<ValueId>> {
    let operation = ir.required_operation_for_value(id)?;
    let Some(opcode) = operation.opcode() else {
        return Ok(operation.result_values().collect());
    };
    let node = projected_node(opcode);
    if node == opcode {
        return Ok(operation.result_values().collect());
    }

    // A node projected into several results runs once for all of them, so a small graph computes them together.
    let mut results = Vec::new();
    for &other in order {
        let candidate = ir.required_operation_for_value(other)?;
        if candidate.inputs() == operation.inputs()
            && candidate.attributes() == operation.attributes()
            && candidate.opcode().map(projected_node) == Some(node)
        {
            results.push(other);
        }
    }
    Ok(results)
}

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
