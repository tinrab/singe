mod asynchronous;
mod builtin;
mod collective;
mod control;
mod data;
mod float_unit;
mod initialization;
mod integer_unit;
mod matrix;
mod memory_unit;
mod scheduling;
mod warp;

use std::{
    borrow::Cow,
    cell::Cell,
    mem,
    ops::Range,
    result::Result as StdResult,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

pub(crate) use self::initialization::GridBuilder;
use self::initialization::{Admission, StoragePlan};

use crate::{
    ast::{ScalarType, StateSpace},
    emulator::{
        CompiledKernel,
        budget::{Reservation, node},
        engine::{
            asynchronous::{AsyncLane, AsyncState},
            matrix::MatrixWaiting,
            scheduling::WarpOrder,
        },
        execution_error::{ExecutionError, FaultLocation, StalledLane},
        ir::{
            self, Address, AddressBase, BooleanOp, CollectiveOperation, Combine, Destination,
            FrameRole, FunctionId, Match, MemoryOperation, MemoryRef, Operation, Predicate, Scope,
            Shuffle, Source, SpecialRegister, Vote,
        },
        memory::{
            Actor, GridId, Memory, Owner, Window, canonical_address, generic_address, specific,
            validate_address_size,
        },
        numeric::{self, extend, mask},
        runtime::{EmulatorOptions, ExecutionReport, LaunchConfig},
        snapshot::{FrameSnapshot, LaneSnapshot, RegisterSnapshot},
        target::{self, MAX_RESIDENT_CTAS, NAMED_BARRIERS, WARP_SIZE, WARPS_PER_CTA},
    },
};

type Result<T> = StdResult<T, ExecutionError>;

const GRID_WORKSPACE_BYTES: u32 = 8;

/// Whether an executed instruction moves its lane to the next instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    Advance,
    /// The operation set the program counter itself, or parked the lane until a rendezvous releases it.
    Hold,
}

/// One register's value.
/// Every PTX write replaces the whole register, so a register is either fully initialized or not at all.
#[derive(Clone, Copy, Default)]
struct Register {
    // Two words instead of a `u128` keep a register at 24 bytes rather than 32.
    words: [u64; 2],
    initialized: bool,
}

impl Register {
    fn new(value: u128) -> Self {
        Self {
            words: [numeric::low_u64(value), numeric::low_u64(value >> 64)],
            initialized: true,
        }
    }

    fn value(self) -> Option<u128> {
        self.initialized
            .then(|| u128::from(self.words[0]) | (u128::from(self.words[1]) << 64))
    }
}

struct RegisterFile {
    count: usize,
    zeroes_undefined: bool,
    values: Vec<u64>,
    high: Vec<u64>,
    defined: Vec<u32>,
}

impl RegisterFile {
    fn create(warps: usize, function: &ir::Function, zeroes_undefined: bool) -> Result<Self> {
        let count = function.registers.len();
        let rows = warps
            .checked_mul(count)
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let cells = rows
            .checked_mul(WARP_SIZE)
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let is_wide = function
            .registers
            .iter()
            .any(|register| register.ty.bit_width() > 64);
        let mut file = Self {
            count,
            zeroes_undefined,
            values: Vec::new(),
            high: Vec::new(),
            defined: Vec::new(),
        };
        file.values
            .try_reserve_exact(cells)
            .and_then(|()| file.high.try_reserve_exact(if is_wide { cells } else { 0 }))
            .and_then(|()| file.defined.try_reserve_exact(rows))
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        file.values.resize(cells, 0);
        if is_wide {
            file.high.resize(cells, 0);
        }

        file.defined.resize(rows, 0);
        Ok(file)
    }

    fn get(&self, warp: usize, lane: u32, id: usize) -> Option<u128> {
        let row = warp * self.count + id;
        if self.defined[row] & (1 << lane) == 0 {
            return None;
        }

        let cell = row * WARP_SIZE + lane as usize;
        let low = u128::from(self.values[cell]);
        Some(
            self.high
                .get(cell)
                .map_or(low, |&high| low | (u128::from(high) << 64)),
        )
    }

    fn set(&mut self, warp: usize, lane: u32, id: usize, value: u128) {
        let row = warp * self.count + id;
        self.defined[row] |= 1 << lane;
        let cell = row * WARP_SIZE + lane as usize;
        self.values[cell] = numeric::low_u64(value);
        if let Some(high) = self.high.get_mut(cell) {
            *high = numeric::low_u64(value >> 64);
        }
    }

    fn clear(&mut self, warp: usize, lane: u32, id: usize) {
        let row = warp * self.count + id;
        self.defined[row] &= !(1 << lane);
        if !self.zeroes_undefined {
            return;
        }

        // The decoded path reads an undefined cell as it is, so the cell holds the zero `zero_uninitialized_registers` reads.
        let cell = row * WARP_SIZE + lane as usize;
        self.values[cell] = 0;
        if let Some(high) = self.high.get_mut(cell) {
            *high = 0;
        }
    }

    fn clear_rows(&mut self, warp: usize, ids: Range<usize>) {
        let rows = warp * self.count + ids.start..warp * self.count + ids.end;
        self.defined[rows.clone()].fill(0);
        if !self.zeroes_undefined {
            return;
        }

        let cells = rows.start * WARP_SIZE..rows.end * WARP_SIZE;
        self.values[cells.clone()].fill(0);
        if let Some(high) = self.high.get_mut(cells) {
            high.fill(0);
        }
    }

    fn row(&self, warp: usize, id: usize) -> (u32, &[u64]) {
        let row = warp * self.count + id;
        (
            self.defined[row],
            &self.values[row * WARP_SIZE..(row + 1) * WARP_SIZE],
        )
    }
}

struct Frame {
    function: FunctionId,
    resume_pc: usize,
    registers: Vec<Register>,
    objects: Vec<u64>,
    owned: Vec<u64>,
    returns: Vec<u64>,
    charge: usize,
}

#[derive(Clone, Copy)]
struct Cursor {
    function: FunctionId,
    pc: usize,
    depth: usize,
    waiting: bool,
}

struct Lane {
    cta: usize,
    thread: usize,
    warp: usize,
    frames: Vec<Frame>,
    waiting: Option<Waiting>,
    carry: Option<bool>,
    asynchronous: AsyncLane,
}

impl Lane {
    /// Returns this lane's index within its warp.
    fn warp_lane(&self) -> u32 {
        u32::try_from(self.thread % WARP_SIZE).expect("warp lane is below the warp size")
    }

    /// Returns this lane's bit in a warp membership mask.
    fn lane_bit(&self) -> u32 {
        1 << self.warp_lane()
    }
}

struct Warp {
    lanes: Range<usize>,
    cursor: usize,
    converged: Option<u32>,
}

#[derive(Clone)]
enum Waiting {
    Matrix(MatrixWaiting),
    Async {
        through: u64,
    },
    Cta {
        barrier: usize,
        generation: u64,
        count: Option<usize>,
        reduction: Option<(ir::BarrierReduction, bool)>,
    },
    Warp {
        mask: u32,
        operation: WarpOperation,
    },
}

#[derive(Clone)]
enum WarpOperation {
    Barrier,
    ReduceAdd {
        destination: Destination,
        value: u32,
    },
    Shuffle {
        mode: Shuffle,
        destination: Destination,
        valid: Option<Destination>,
        value: Option<u128>,
        lane: u32,
        control: u32,
    },
    Vote {
        mode: Vote,
        destination: Destination,
        predicate: bool,
    },
    Match {
        mode: Match,
        destination: Destination,
        all_equal: Option<Destination>,
        value: u128,
    },
}

impl WarpOperation {
    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Barrier, Self::Barrier) | (Self::ReduceAdd { .. }, Self::ReduceAdd { .. }) => {
                true
            }
            (Self::Shuffle { mode: a, .. }, Self::Shuffle { mode: b, .. }) => a == b,
            (Self::Vote { mode: a, .. }, Self::Vote { mode: b, .. }) => a == b,
            (Self::Match { mode: a, .. }, Self::Match { mode: b, .. }) => a == b,
            _ => false,
        }
    }
}

/// The lane and instruction that suspended a launch at `brkpt`.
#[derive(Clone, Copy)]
struct PausedAt {
    lane: usize,
    pc: usize,
}

/// Indices whose waiters must be examined again, each listed at most once.
#[derive(Default)]
struct DirtySet {
    flags: Vec<bool>,
    pending: Vec<usize>,
}

impl DirtySet {
    /// Reserves every flag and list slot up front, so marking never allocates.
    fn create(count: usize) -> Result<Self> {
        let mut set = Self::default();
        set.flags
            .try_reserve_exact(count)
            .and_then(|()| set.pending.try_reserve_exact(count))
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        set.flags.resize(count, false);
        Ok(set)
    }

    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn mark(&mut self, index: usize) {
        if !mem::replace(&mut self.flags[index], true) {
            self.pending.push(index);
        }
    }

    /// Takes the marked indices and clears the set; hand the buffer back with `restore`.
    fn take(&mut self) -> Vec<usize> {
        let pending = mem::take(&mut self.pending);
        for &index in &pending {
            self.flags[index] = false;
        }
        pending
    }

    fn restore(&mut self, mut buffer: Vec<usize>) {
        buffer.clear();
        self.pending = buffer;
    }
}

pub(crate) struct GridCharge {
    pub(crate) resident: usize,
    grid: usize,
    cta: usize,
    storage: StoragePlan,
}

impl GridCharge {
    pub(crate) fn total(&self, resident: usize) -> Result<usize> {
        self.core(resident)?
            .checked_add(self.storage(resident)?)
            .ok_or(ExecutionError::ExecutionStateLimit)
    }

    fn core(&self, resident: usize) -> Result<usize> {
        self.cta
            .checked_mul(resident)
            .and_then(|ctas| ctas.checked_add(self.grid))
            .ok_or(ExecutionError::ExecutionStateLimit)
    }

    fn storage(&self, resident: usize) -> Result<usize> {
        self.storage
            .charge
            .checked_mul(resident)
            .ok_or(ExecutionError::ExecutionStateLimit)
    }
}

struct Slot {
    cta: Option<usize>,
    globals: Vec<u64>,
    shared: Vec<Vec<u64>>,
    generations: [u64; NAMED_BARRIERS],
    remaining_lanes: usize,
    barrier_waiters: usize,
    counted_waiters: usize,
    allocations: Vec<u64>,
}

impl Slot {
    fn create(globals: usize, functions: usize, allocations: usize) -> Result<Self> {
        let mut slot = Self {
            cta: None,
            globals: Vec::new(),
            shared: Vec::new(),
            generations: [0; NAMED_BARRIERS],
            remaining_lanes: 0,
            barrier_waiters: 0,
            counted_waiters: 0,
            allocations: Vec::new(),
        };
        slot.globals
            .try_reserve_exact(globals)
            .and_then(|()| slot.shared.try_reserve_exact(functions))
            .and_then(|()| slot.allocations.try_reserve_exact(allocations))
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        Ok(slot)
    }
}

pub(crate) struct Engine {
    asynchronous: AsyncState,
    code: Arc<ir::Executable>,
    config: LaunchConfig,
    options: EmulatorOptions,
    device: usize,
    grid: GridId,
    threads: usize,
    warps_per_cta: usize,
    ctas: usize,
    next_cta: usize,
    module_globals: Vec<u64>,
    args: Arc<[Vec<u8>]>,
    workspace: Option<u64>,
    storage: StoragePlan,
    slots: Vec<Slot>,
    free_slots: Vec<usize>,
    admission: Option<Admission>,
    lanes: Vec<Lane>,
    cursors: Vec<Cursor>,
    registers: RegisterFile,
    warps: Vec<Warp>,
    order: WarpOrder,
    report: ExecutionReport,
    result_charge: usize,
    steps: u64,
    /// Slots whose named barriers may have become ready.
    dirty_slots: DirtySet,
    /// Warps whose collective or matrix operations may have become ready.
    dirty_warps: DirtySet,
    undefined: Cell<Undefined>,
    is_fine_grained: bool,
    breakpoint: Option<PausedAt>,
    #[cfg(test)]
    pub(crate) trace: Vec<TraceEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Undefined {
    Fault,
    Propagate,
    Read,
}

/// One instruction issued to one lane, recorded by test builds.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TraceEntry {
    pub(crate) lane: usize,
    pub(crate) function: FunctionId,
    pub(crate) pc: usize,
}

/// A [`TraceEntry`] tagged with the launch that issued it.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LaunchTraceEntry {
    pub(crate) launch: u64,
    pub(crate) entry: TraceEntry,
}

fn product(dimensions: [u32; 3]) -> Result<usize> {
    dimensions
        .into_iter()
        .try_fold(1usize, |n, d| n.checked_mul(d as usize))
        .ok_or(ExecutionError::ExecutionStateLimit)
}

fn coordinates(index: usize, dimensions: [u32; 3]) -> [u32; 3] {
    let x = index % dimensions[0] as usize;
    let y = index / dimensions[0] as usize % dimensions[1] as usize;
    let z = index / dimensions[0] as usize / dimensions[1] as usize;
    {
        let coordinate =
            |value| u32::try_from(value).expect("coordinates are bounded by u32 launch dimensions");
        [coordinate(x), coordinate(y), coordinate(z)]
    }
}

fn frame_charge(function: &ir::Function) -> Result<usize> {
    let transfer_peak = function
        .parameters
        .iter()
        .chain(&function.returns)
        .try_fold(0usize, |sum, parameter| {
            let bytes = usize::try_from(parameter.layout.byte_len())
                .map_err(|_| ExecutionError::ExecutionStateLimit)?;
            sum.checked_add(bytes)
                .ok_or(ExecutionError::ExecutionStateLimit)
        })?;
    function
        .registers
        .len()
        .checked_mul(size_of::<Register>())
        .and_then(|v| v.checked_add(function.objects.len().checked_mul(24)?))
        .and_then(|v| v.checked_add(function.returns.len().checked_mul(8)?))
        .and_then(|v| v.checked_add(size_of::<Frame>()))
        .and_then(|v| v.checked_add(transfer_peak.checked_mul(2)?))
        .ok_or(ExecutionError::ExecutionStateLimit)
}

/// Returns the storage reserved up front for a launch's result: the report, the deepest possible fault location, and the largest possible stall list.
fn result_charge(
    code: &CompiledKernel,
    options: &EmulatorOptions,
    lane_count: usize,
) -> Result<usize> {
    // Reserve diagnostics before any instruction, including the largest possible stall list.
    // Error chains and reports are immutable and shared after publication.
    let name_bytes = code
        .artifact
        .executable
        .functions
        .iter()
        .map(|f| f.name.len())
        .max()
        .unwrap_or(0);
    let diagnostic_depth = if code.artifact.executable.functions.iter().any(|function| {
        function.instructions.iter().any(|instruction| {
            matches!(
                instruction.operation,
                Operation::Control(
                    ir::ControlOperation::Call { .. } | ir::ControlOperation::IndirectCall { .. }
                )
            )
        })
    }) {
        options.call_depth
    } else {
        1
    };
    diagnostic_depth
        .checked_add(1)
        .and_then(|depth| depth.checked_mul(name_bytes.checked_add(size_of::<String>())?))
        .and_then(|bytes| bytes.checked_add(lane_count.checked_mul(2 * size_of::<StalledLane>())?))
        .and_then(|bytes| bytes.checked_add(1024 + size_of::<ExecutionReport>()))
        .ok_or(ExecutionError::ExecutionStateLimit)
}

fn shared_allocations(code: &CompiledKernel) -> usize {
    let executable = &code.artifact.executable;
    let variables = executable
        .module
        .variables
        .iter()
        .filter(|variable| variable.space == StateSpace::Shared && !variable.dynamic)
        .count();
    let objects = executable
        .functions
        .iter()
        .flat_map(|function| function.objects.iter())
        .filter(|object| object.space == StateSpace::Shared && !object.dynamic)
        .count();
    // The dynamic shared region is one more allocation.
    variables + objects + 1
}

/// Returns the per-CTA storage: global and shared address tables, the list of shared allocations, barrier generations, and scheduling state.
fn cta_charge(code: &CompiledKernel, global_count: usize) -> Result<usize> {
    let shared_charge = code
        .artifact
        .executable
        .functions
        .iter()
        .try_fold(0usize, |total, function| {
            function
                .objects
                .len()
                .checked_mul(8)?
                .checked_add(24)?
                .checked_add(total)
        })
        .ok_or(ExecutionError::ExecutionStateLimit)?;
    global_count
        .checked_mul(8)
        .and_then(|v| v.checked_add(shared_charge))
        .and_then(|v| v.checked_add(shared_allocations(code).checked_mul(8)?))
        .and_then(|v| {
            // Barrier generations, remaining lanes, and a dirty flag and list slot.
            v.checked_add(
                size_of::<[u64; NAMED_BARRIERS]>()
                    + 2 * size_of::<usize>()
                    + size_of::<bool>()
                    + 48,
            )
        })
        .ok_or(ExecutionError::ExecutionStateLimit)
}

fn cancel(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::Acquire) {
        Err(ExecutionError::Cancelled)
    } else {
        Ok(())
    }
}

impl Engine {
    fn inspection_lane(&self, cta: [u32; 3], lane: [u32; 3]) -> Result<usize> {
        let index = |coordinates: [u32; 3], dimensions: [u32; 3]| {
            if coordinates
                .into_iter()
                .zip(dimensions)
                .any(|(coordinate, bound)| coordinate >= bound)
            {
                return None;
            }
            coordinates.into_iter().zip(dimensions).rev().try_fold(
                0usize,
                |index, (coordinate, bound)| {
                    index
                        .checked_mul(bound as usize)?
                        .checked_add(coordinate as usize)
                },
            )
        };
        let (Some(linear), Some(thread)) = (
            index(cta, self.config.grid()),
            index(lane, self.config.block()),
        ) else {
            return Err(ExecutionError::Invalid(
                "inspection coordinates are outside the launch".into(),
            ));
        };
        self.slots
            .iter()
            .position(|slot| slot.cta == Some(linear))
            .map(|slot| slot * self.threads + thread)
            .ok_or(ExecutionError::CtaNotResident {
                cta,
                retired: linear < self.next_cta,
            })
    }

    pub(crate) fn snapshot_storage(
        &self,
        cta: [u32; 3],
        lane: [u32; 3],
        cancellation: &AtomicBool,
    ) -> Result<usize> {
        cancel(cancellation)?;
        let selected = &self.lanes[self.inspection_lane(cta, lane)?];
        let frames = selected
            .frames
            .len()
            .checked_mul(size_of::<FrameSnapshot>());
        let mut size = frames
            .and_then(|frames| frames.checked_add(node::<LaneSnapshot>()))
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        for frame in &selected.frames {
            cancel(cancellation)?;
            let function = &self.code.function(frame.function);
            size = size
                .checked_add(function.name.len())
                .and_then(|size| {
                    size.checked_add(
                        function
                            .registers
                            .len()
                            .checked_mul(size_of::<RegisterSnapshot>())?,
                    )
                })
                .ok_or(ExecutionError::ExecutionStateLimit)?;
            for register in &function.registers {
                cancel(cancellation)?;
                size = size
                    .checked_add(register.name.len())
                    .ok_or(ExecutionError::ExecutionStateLimit)?;
            }
        }
        Ok(size)
    }

    pub(crate) fn snapshot(
        &self,
        cta: [u32; 3],
        lane: [u32; 3],
        cancellation: &AtomicBool,
    ) -> Result<LaneSnapshot> {
        cancel(cancellation)?;
        let index = self.inspection_lane(cta, lane)?;
        let selected = &self.lanes[index];
        let mut frames = Vec::with_capacity(selected.frames.len());
        for (position, frame) in selected.frames.iter().enumerate() {
            cancel(cancellation)?;
            let function = &self.code.function(frame.function);
            let mut registers = Vec::with_capacity(function.registers.len());
            for (id, layout) in function.registers.iter().enumerate() {
                cancel(cancellation)?;
                let value = if position == 0 {
                    self.registers.get(selected.warp, selected.warp_lane(), id)
                } else {
                    frame.registers[id].value()
                };
                registers.push(RegisterSnapshot {
                    name: layout.name.clone(),
                    ty: layout.ty,
                    declaration: layout.span,
                    value,
                });
            }

            let pc = if position + 1 == selected.frames.len() {
                self.cursors[index].pc
            } else {
                frame.resume_pc
            };
            frames.push(FrameSnapshot {
                function: function.name.clone(),
                instruction: pc,
                span: function
                    .instructions
                    .get(pc)
                    .map(|instruction| instruction.span),
                registers,
            });
        }
        Ok(LaneSnapshot {
            cta,
            lane,
            carry: selected.carry,
            frames,
        })
    }

    #[cfg(test)]
    pub(crate) fn create(
        code: &CompiledKernel,
        globals: &[u64],
        config: LaunchConfig,
        args: &[Vec<u8>],
        options: &EmulatorOptions,
        cancellation: &AtomicBool,
        memory: &mut Memory,
    ) -> Result<Self> {
        let mut builder = GridBuilder::create(
            code,
            globals,
            args.into(),
            config,
            false,
            options,
            memory,
            0,
        )?
        .ok_or(ExecutionError::ExecutionStateLimit)?;
        loop {
            match builder.advance(cancellation, memory) {
                Ok(true) => return Ok(builder.finish()),
                Ok(false) => {}
                Err(error) => {
                    builder.release(memory);
                    return Err(error);
                }
            }
        }
    }

    pub(crate) fn grid_charge(
        code: &CompiledKernel,
        global_count: usize,
        config: LaunchConfig,
        options: &EmulatorOptions,
    ) -> Result<GridCharge> {
        let ctas = product(config.grid)?;
        let threads = product(config.block)?;
        let entry_charge = frame_charge(code.artifact.executable.entry_function())?;
        let lane_charge = entry_charge
            .checked_add(
                size_of::<Lane>()
                    + size_of::<Warp>()
                    + size_of::<usize>()
                    + size_of::<bool>()
                    + 2 * size_of::<StalledLane>()
                    + 128usize.max(matrix::SCRATCH_BYTES_PER_LANE),
            )
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let cta_tables = cta_charge(code, global_count)?;
        let cta = threads
            .checked_mul(lane_charge)
            .and_then(|lanes| lanes.checked_add(cta_tables))
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let grid = result_charge(code, options, 0)?
            .checked_add(size_of::<Self>())
            .and_then(|v| v.checked_add(global_count.checked_mul(size_of::<u64>())?))
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let storage = initialization::storage_plan(code, config)?;
        let per_cta = cta
            .checked_add(storage.charge)
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        let fitting = options
            .execution_storage_bytes
            .checked_sub(grid)
            .map_or(0, |free| free / per_cta);
        let resident = ctas.min(MAX_RESIDENT_CTAS).min(fitting);
        if resident == 0 {
            return Err(ExecutionError::ExecutionStateLimit);
        }
        Ok(GridCharge {
            resident,
            grid,
            cta,
            storage,
        })
    }

    fn reserve_grid(
        code: &CompiledKernel,
        globals: &[u64],
        args: Arc<[Vec<u8>]>,
        config: LaunchConfig,
        cooperative: bool,
        options: &EmulatorOptions,
        memory: &mut Memory,
        device: usize,
        grid: GridId,
        charge: GridCharge,
    ) -> Result<Self> {
        if options.call_depth == 0 {
            return Err(ExecutionError::CallDepth);
        }

        let mut order = WarpOrder::create(options.schedule, grid.sequence());
        let resident = if cooperative {
            charge.resident
        } else {
            order.draw_resident(charge.resident)
        };
        let threads = product(config.block)?;
        let warps_per_cta = threads.div_ceil(WARP_SIZE);
        let result = result_charge(code, options, resident * threads)?;
        memory.reserve_execution(grid, charge.core(resident)?)?;
        memory.reserve_grid_allocations(grid, charge.storage(resident)?)?;
        let mut module_globals = Vec::new();
        module_globals
            .try_reserve_exact(globals.len())
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        module_globals.extend_from_slice(globals);
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(resident)
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        let functions = code.artifact.executable.functions.len();
        let allocations = shared_allocations(code);
        for _ in 0..resident {
            slots.push(Slot::create(globals.len(), functions, allocations)?);
        }

        let mut lanes = Vec::new();
        lanes
            .try_reserve_exact(resident * threads)
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        lanes.extend((0..resident * threads).map(|index| Lane {
            cta: 0,
            thread: index % threads,
            warp: index / threads * warps_per_cta + index % threads / WARP_SIZE,
            frames: Vec::new(),
            waiting: None,
            carry: None,
            asynchronous: AsyncLane::default(),
        }));
        let cursors = vec![
            Cursor {
                function: code.artifact.executable.entry,
                pc: 0,
                depth: 0,
                waiting: false,
            };
            lanes.len()
        ];
        // A slot's warps are adjacent, so a round-robin pass runs one CTA's warps before the next CTA's.
        let mut warps = Vec::new();
        warps
            .try_reserve_exact(resident * warps_per_cta)
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        for slot in 0..resident {
            for warp in 0..warps_per_cta {
                let start = slot * threads + warp * WARP_SIZE;
                warps.push(Warp {
                    lanes: start..(start + WARP_SIZE).min((slot + 1) * threads),
                    cursor: 0,
                    converged: None,
                });
            }
        }

        let mut free_slots = Vec::new();
        free_slots
            .try_reserve_exact(resident)
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        // Slots are popped from the end, so the first CTA takes slot 0.
        free_slots.extend((0..resident).rev());
        let ctas = product(config.grid)?;
        let registers = RegisterFile::create(
            resident * warps_per_cta,
            code.artifact.executable.entry_function(),
            options.zero_uninitialized_registers,
        )?;
        let dirty_slots = DirtySet::create(resident)?;
        let dirty_warps = DirtySet::create(resident * warps_per_cta)?;
        // The grid barrier of cooperative groups counts arrivals in a workspace the driver allocates for a cooperative launch and names in `%envreg1` and `%envreg2`.
        let workspace = if cooperative {
            let address =
                memory.allocate_device(device, GRID_WORKSPACE_BYTES as usize, 8, false)?;
            memory.write(address, &GRID_WORKSPACE_BYTES.to_le_bytes(), 4, None, None)?;
            Some(address)
        } else {
            None
        };
        Ok(Self {
            asynchronous: AsyncState::default(),
            code: Arc::clone(&code.artifact.executable),
            config,
            options: options.clone(),
            device,
            grid,
            threads,
            warps_per_cta,
            ctas,
            next_cta: 0,
            module_globals,
            args,
            storage: charge.storage,
            workspace,
            slots,
            free_slots,
            admission: None,
            lanes,
            cursors,
            registers,
            warps,
            order,
            report: ExecutionReport {
                launch_id: grid.sequence(),
                device,
                ..Default::default()
            },
            result_charge: result,
            steps: 0,
            dirty_slots,
            dirty_warps,
            undefined: Cell::new(Undefined::Fault),
            is_fine_grained: false,
            breakpoint: None,
            #[cfg(test)]
            trace: Vec::new(),
        })
    }

    fn slot_warps(&self, slot: usize) -> Range<usize> {
        slot * self.warps_per_cta..(slot + 1) * self.warps_per_cta
    }

    fn slot(&self, lane: usize) -> usize {
        lane / self.threads
    }

    fn slot_lanes(&self, slot: usize) -> Range<usize> {
        slot * self.threads..(slot + 1) * self.threads
    }

    fn frame(
        &self,
        function_id: FunctionId,
        lane: usize,
        args: &[u64],
        returns: Vec<u64>,
        cancellation: &AtomicBool,
        memory: &mut Memory,
    ) -> Result<Frame> {
        let actor = self.actor(lane);
        let function = self.code.function(function_id);
        let charge = frame_charge(function)?;
        let mut frame = Frame {
            function: function_id,
            resume_pc: 0,
            registers: vec![Register::default(); function.registers.len()],
            objects: self.slots[self.slot(lane)].shared[function_id.0].clone(),
            owned: Vec::new(),
            returns,
            charge,
        };
        let mut argument = 0;
        for (id, object) in function.objects.iter().enumerate() {
            if object.space == StateSpace::Shared {
                continue;
            }

            let size = usize::try_from(object.layout.byte_len())
                .map_err(|_| ExecutionError::ExecutionStateLimit)?;
            let address = memory.allocate(
                size,
                object.layout.alignment(),
                object.space,
                Owner::Lane(self.grid, actor.lane),
                false,
                cancellation,
            )?;
            frame.owned.push(address);
            validate_address_size(address, size, self.code.module.address_size)?;
            frame.objects[id] = address;
            if matches!(object.role, FrameRole::Input | FrameRole::KernelInput) {
                memory.copy_parameter(args[argument], address, size, actor, cancellation)?;
                memory.protect(address);
                argument += 1;
            }
        }
        Ok(frame)
    }

    fn current(&self, lane: usize) -> &Frame {
        &self.lanes[lane].frames[self.lanes[lane].frames.len() - 1]
    }

    /// Returns the function executing in the lane's innermost frame.
    fn function(&self, lane: usize) -> &ir::Function {
        self.code.function(self.cursors[lane].function)
    }

    fn actor(&self, lane: usize) -> Actor {
        actor_of(&self.lanes, self.device, self.grid, self.threads, lane)
    }

    pub(crate) fn release(&self, memory: &mut Memory) {
        memory.release_grid(self.grid);
        if let Some(address) = self.workspace {
            memory.release(address);
        }
    }

    pub(crate) fn identify(&mut self, launch_id: u64, stream_id: u64) {
        self.report.launch_id = launch_id;
        self.report.stream_id = stream_id;
    }

    #[cfg(test)]
    pub(crate) fn launch_id(&self) -> u64 {
        self.report.launch_id
    }

    fn current_mut(&mut self, lane: usize) -> &mut Frame {
        let index = self.lanes[lane].frames.len() - 1;
        &mut self.lanes[lane].frames[index]
    }

    fn object(&self, lane: usize, object: MemoryRef) -> u64 {
        match object {
            MemoryRef::Global(id) => self.slots[self.slot(lane)].globals[id.0],
            MemoryRef::Frame(id) => self.current(lane).objects[id.0],
        }
    }

    fn register(&self, lane: usize, id: ir::RegisterId, bits: u32) -> Result<u128> {
        let value = match self.register_slot(lane) {
            Some((warp, bit)) => self.registers.get(warp, bit, id.0),
            None => self.current(lane).registers[id.0].value(),
        };
        let Some(value) = value else {
            if self.options.zero_uninitialized_registers {
                return Ok(0);
            }

            self.read_undefined(|| {
                let name = &self.function(lane).registers[id.0].name;
                format!("register `{name}`")
            })?;
            return Ok(0);
        };
        Ok(value & mask(bits))
    }

    fn propagate_undefined<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.undefined.set(Undefined::Propagate);
        let result = run(self);
        self.undefined.set(Undefined::Fault);
        result
    }

    fn defined_source(&self, lane: usize, source: &Source, ty: ScalarType) -> Result<Option<u128>> {
        let previous = self.undefined.replace(Undefined::Propagate);
        let value = self.source(lane, source, ty);
        let is_undefined = self.undefined.replace(previous) == Undefined::Read;
        Ok(if is_undefined { None } else { Some(value?) })
    }

    fn read_undefined(&self, describe: impl FnOnce() -> String) -> Result<()> {
        if self.undefined.get() == Undefined::Fault {
            return Err(ExecutionError::Indeterminate(describe()));
        }

        self.undefined.set(Undefined::Read);
        Ok(())
    }

    fn has_read_undefined(&self) -> bool {
        self.undefined.get() == Undefined::Read
    }

    fn source(&self, lane: usize, source: &Source, ty: ScalarType) -> Result<u128> {
        Ok(match source {
            Source::Register(id) => self.register(lane, *id, ty.bit_width())?,
            Source::Immediate(value) => *value,
            Source::Address { object, offset } => {
                let address = specific(self.object(lane, *object))
                    .checked_add_signed(*offset)
                    .ok_or_else(|| ExecutionError::Memory("address overflow".into()))?;
                if u128::from(address) > mask(ty.bit_width()) {
                    return Err(ExecutionError::Memory(
                        "address exceeds destination width".into(),
                    ));
                }
                u128::from(address)
            }
            Source::Special(special) => {
                let item = &self.lanes[lane];
                u128::from(match special {
                    SpecialRegister::ThreadId(axis) => {
                        coordinates(item.thread, self.config.block)[axis.index()]
                    }
                    SpecialRegister::BlockId(axis) => {
                        coordinates(item.cta, self.config.grid)[axis.index()]
                    }
                    SpecialRegister::BlockDimensions(axis) => self.config.block[axis.index()],
                    SpecialRegister::GridDimensions(axis) => self.config.grid[axis.index()],
                    SpecialRegister::LaneId => item.warp_lane(),
                    SpecialRegister::WarpId => u32::try_from(item.thread / WARP_SIZE)
                        .expect("validated block size bounds warp index"),
                    SpecialRegister::WarpCount => target::WARP_IDENTIFIER_COUNT,
                    SpecialRegister::SmId => 0,
                    SpecialRegister::SmCount => 1,
                    SpecialRegister::GridId => {
                        return Ok(u128::from(self.report.launch_id) & mask(ty.bit_width()));
                    }
                    // The clocks count the launch's lane steps, so they advance as the kernel runs and replay under a seed.
                    SpecialRegister::Clock => {
                        return Ok(u128::from(self.report.instructions) & mask(ty.bit_width()));
                    }
                    SpecialRegister::ClockLow => numeric::low_u32(self.report.instructions),
                    SpecialRegister::ClockHigh => numeric::low_u32(self.report.instructions >> 32),
                    SpecialRegister::Environment(index) => self.environment_register(*index),
                    SpecialRegister::LaneMask(selection) => selection.bits(item.warp_lane()),
                })
            }
        } & mask(ty.bit_width()))
    }

    fn environment_register(&self, index: u8) -> u32 {
        let workspace = self.workspace.map_or(0, generic_address);
        match index {
            1 => numeric::low_u32(workspace >> 32),
            2 => numeric::low_u32(workspace),
            _ => 0,
        }
    }

    /// Reads a source operand as an unsigned 32-bit value.
    fn u32_source(&self, lane: usize, source: &Source) -> Result<u32> {
        Ok(numeric::low_u32(self.source(
            lane,
            source,
            ScalarType::U32,
        )?))
    }

    /// Reads a source operand as an untyped 32-bit value.
    fn b32_source(&self, lane: usize, source: &Source) -> Result<u32> {
        Ok(numeric::low_u32(self.source(
            lane,
            source,
            ScalarType::B32,
        )?))
    }

    /// Evaluates the predicate a combining comparison folds into its result.
    fn combine(&self, lane: usize, combine: Option<Combine>) -> Result<Option<(BooleanOp, bool)>> {
        combine
            .map(|combine| {
                self.predicate(lane, combine.predicate)
                    .map(|value| (combine.op, value))
            })
            .transpose()
    }

    fn predicate(&self, lane: usize, predicate: Predicate) -> Result<bool> {
        match predicate {
            Predicate::Constant(value) => Ok(value),
            Predicate::Register { register, negated } => {
                Ok((self.register(lane, register, 1)? != 0) != negated)
            }
        }
    }

    fn register_slot(&self, lane: usize) -> Option<(usize, u32)> {
        let item = &self.lanes[lane];
        (self.cursors[lane].depth == 1).then(|| (item.warp, item.warp_lane()))
    }

    fn write(&mut self, lane: usize, destination: Destination, value: u128, ty: ScalarType) {
        let Destination::Register(id) = destination else {
            return;
        };
        if self.has_read_undefined() {
            self.write_unspecified(lane, destination);
            return;
        }

        let declared = self.function(lane).registers[id.0].ty;
        let value = extend(value, ty) & mask(declared.bit_width());
        match self.register_slot(lane) {
            Some((warp, bit)) => self.registers.set(warp, bit, id.0, value),
            None => self.current_mut(lane).registers[id.0] = Register::new(value),
        }
    }

    /// Leaves a destination register without a defined value, so reading it faults.
    fn write_unspecified(&mut self, lane: usize, destination: Destination) {
        let Destination::Register(id) = destination else {
            return;
        };
        match self.register_slot(lane) {
            Some((warp, bit)) => self.registers.clear(warp, bit, id.0),
            None => self.current_mut(lane).registers[id.0] = Register::default(),
        }
    }

    fn address(&self, lane: usize, address: Address, space: Option<StateSpace>) -> Result<u64> {
        let base = match address.base {
            AddressBase::Register(id) => {
                let ty = self.function(lane).registers[id.0].ty;
                numeric::low_u64(self.register(lane, id, ty.bit_width())?)
            }
            AddressBase::Object(object) => {
                let address = self.object(lane, object);
                if space.is_some() {
                    specific(address)
                } else {
                    address
                }
            }
        };
        resolve_address(base, address.offset, space)
    }

    fn read_memory<'a>(
        &self,
        global: &'a Memory,
        lane: usize,
        address: u64,
        size: usize,
        align: usize,
        space: Option<StateSpace>,
    ) -> Result<Cow<'a, [u8]>> {
        global.read_as(address, size, align, space, self.actor(lane))
    }

    fn store_memory(
        &self,
        global: &mut Memory,
        lane: usize,
        address: u64,
        bytes: &[u8],
        align: usize,
        space: Option<StateSpace>,
    ) -> Result<()> {
        global.write(address, bytes, align, space, Some(self.actor(lane)))
    }

    fn location(&self, lane: usize, error: ExecutionError) -> ExecutionError {
        ExecutionError::Lane {
            location: Arc::new(self.fault_location(lane, self.cursors[lane].pc)),
            cause: Arc::new(error),
        }
    }

    fn fault_location(&self, lane: usize, pc: usize) -> FaultLocation {
        let function = self.function(lane);
        FaultLocation {
            launch_id: self.report.launch_id,
            stream_id: self.report.stream_id,
            device: self.device,
            span: function.instructions[pc].span,
            function: function.name.clone(),
            cta: coordinates(self.lanes[lane].cta, self.config.grid),
            lane: coordinates(self.lanes[lane].thread, self.config.block),
            instruction: pc,
            call_stack: self.lanes[lane]
                .frames
                .iter()
                .map(|f| self.code.function(f.function).name.clone())
                .collect(),
        }
    }

    pub(crate) fn set_fine_grained(&mut self, is_fine_grained: bool) {
        self.is_fine_grained = is_fine_grained;
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.breakpoint.is_some()
    }

    pub(crate) fn resume(&mut self) {
        self.breakpoint = None;
    }

    pub(crate) fn breakpoint_location(&self) -> Option<FaultLocation> {
        self.breakpoint
            .map(|paused| self.fault_location(paused.lane, paused.pc))
    }

    pub(crate) fn breakpoint_storage(&self) -> Result<usize> {
        let PausedAt { lane, .. } = self
            .breakpoint
            .ok_or_else(|| ExecutionError::Invalid("launch is not paused".into()))?;
        self.lanes[lane]
            .frames
            .iter()
            .try_fold(size_of::<FaultLocation>() + 256, |bytes, frame| {
                self.code
                    .function(frame.function)
                    .name
                    .len()
                    .checked_mul(2)
                    .and_then(|names| names.checked_add(size_of::<String>()))
                    .and_then(|frame| bytes.checked_add(frame))
                    .ok_or(ExecutionError::ExecutionStateLimit)
            })
    }

    pub(crate) fn step(
        &mut self,
        global: &mut Memory,
        cancellation: &AtomicBool,
    ) -> Result<Option<ExecutionReport>> {
        self.step_inner(global, cancellation)
            .map_err(|cause| self.failure(cause))
    }

    pub(crate) fn failure(&mut self, cause: ExecutionError) -> ExecutionError {
        ExecutionError::Launch {
            report: Arc::new(self.take_report()),
            cause: Arc::new(cause),
        }
    }

    pub(crate) fn retain_result(&self, memory: &mut Memory) -> Arc<Reservation> {
        Arc::new(memory.retain_execution(self.grid, self.result_charge))
    }

    fn step_inner(
        &mut self,
        global: &mut Memory,
        cancellation: &AtomicBool,
    ) -> Result<Option<ExecutionReport>> {
        cancel(cancellation)?;
        if self.is_paused() {
            return Ok(None);
        }

        // A grid that accessed a faulted peer may spin on a flag the peer will never write, so it stops with the peer's fault.
        if let Some(device) = global.faulted_peer(self.grid) {
            return Err(ExecutionError::PeerFaulted { device });
        }

        if self.is_admitting() {
            self.admit(cancellation, global)?;
            return Ok(None);
        }

        let asynchronous_progress = self.advance_async(global, cancellation)?;
        let is_dirty = !self.dirty_slots.is_empty() || !self.dirty_warps.is_empty();
        if is_dirty {
            self.resolve_waiters(cancellation)?;
        }

        let selected = self.order.select(
            &mut self.warps,
            &self.cursors,
            self.steps,
            asynchronous_progress || is_dirty,
            cancellation,
        )?;
        let Some((warp_id, leader)) = selected else {
            if asynchronous_progress {
                return Ok(None);
            }

            if self.lanes.iter().all(|lane| lane.frames.is_empty()) {
                if self.next_cta < self.ctas {
                    return Err(ExecutionError::Invalid(
                        "resident CTAs exited without retiring".into(),
                    ));
                }

                global.publish_grid(self.grid);
                return Ok(Some(self.take_report()));
            }
            return Err(ExecutionError::Stall(
                self.lanes
                    .iter()
                    .filter(|l| l.waiting.is_some())
                    .map(|l| StalledLane {
                        device: self.device,
                        cta: coordinates(l.cta, self.config.grid),
                        lane: coordinates(l.thread, self.config.block),
                    })
                    .collect(),
            ));
        };
        let code = Arc::clone(&self.code);
        self.issue(global, &code, warp_id, leader, cancellation)?;
        // Under round-robin a warp keeps the scheduler for its quantum while nothing wakes a waiter, so it issues here as the next steps would, without repeating their checks.
        while self.is_quiet(global) {
            cancel(cancellation)?;
            let Some(leader) = self.order.continue_running(&mut self.warps, &self.cursors) else {
                break;
            };
            self.issue(global, &code, warp_id, leader, cancellation)?;
        }

        global.drain_some();
        Ok(None)
    }

    fn is_quiet(&self, global: &Memory) -> bool {
        !self.is_fine_grained
            && !self.asynchronous.has_ready()
            && self.dirty_slots.is_empty()
            && self.dirty_warps.is_empty()
            && !self.is_admitting()
            && !self.is_paused()
            && !global.is_weakly_ordered()
    }

    fn issue(
        &mut self,
        global: &mut Memory,
        code: &ir::Executable,
        warp_id: usize,
        leader: usize,
        cancellation: &AtomicBool,
    ) -> Result<()> {
        let Cursor {
            function,
            pc,
            depth,
            ..
        } = self.cursors[leader];
        let instruction = &code.function(function).instructions[pc];
        let warp_lanes = self.warps[warp_id].lanes.clone();
        let start = warp_lanes.start;
        // The lanes of a converged warp share the leader's cursor, which spares comparing 32 cursors per instruction.
        let (matched_mask, is_converged) = if let Some(mask) = self.warps[warp_id].converged {
            (mask, true)
        } else {
            let (mut matched_mask, mut live_mask) = (0u32, 0u32);
            for (bit, cursor) in self.cursors[warp_lanes].iter().enumerate() {
                live_mask |= u32::from(cursor.depth != 0) << bit;
                if !cursor.waiting
                    && (cursor.function, cursor.pc, cursor.depth) == (function, pc, depth)
                {
                    matched_mask |= 1 << bit;
                }
            }
            (matched_mask, matched_mask == live_mask)
        };
        let mut matched = [0usize; WARP_SIZE];
        let mut matched_count = 0;
        for bit in warp::set_bits(matched_mask) {
            matched[matched_count] = start + bit;
            matched_count += 1;
        }

        let matched = &matched[..matched_count];
        let left = self.options.launch_instructions.saturating_sub(self.steps);
        if let Some(&lane) = usize::try_from(left)
            .ok()
            .and_then(|left| matched.get(left))
        {
            return Err(self.location(lane, ExecutionError::InstructionLimit));
        }

        self.steps += matched_count as u64;
        let guards = match instruction.guard {
            Some(guard) if depth == 1 => self.warp_guard(warp_id, matched_mask, guard),
            _ => None,
        };
        let mut active = [0usize; WARP_SIZE];
        let mut active_count = 0;
        let mut active_mask = 0u32;
        if let Some(guard) = instruction.guard {
            for &lane in matched {
                let bit = 1 << (lane - start);
                let enabled = match guards {
                    Some(guards) => guards & bit != 0,
                    None => self
                        .predicate(lane, guard)
                        .map_err(|error| self.location(lane, error))?,
                };
                if enabled {
                    active[active_count] = lane;
                    active_count += 1;
                    active_mask |= bit;
                } else {
                    self.cursors[lane].pc += 1;
                }
            }
        } else {
            active[..matched_count].copy_from_slice(matched);
            active_count = matched_count;
            active_mask = matched_mask;
        }

        let lanes = &active[..active_count];
        // A `bra` moves the active lanes together, and a warp in its entry frame runs a decoded operation once for all of them; anything else, or an access whose address or stored value a lane has not defined, runs lane by lane.
        let next = if let Operation::Control(ir::ControlOperation::Branch { target }) =
            instruction.operation
        {
            Some(target.0)
        } else if let Some(decoded) = &code.function(function).decoded[pc]
            && depth == 1
            && !lanes.is_empty()
        {
            self.execute_decoded(
                global,
                warp_id,
                active_mask,
                decoded,
                &instruction.operation,
            )?
            .then_some(pc + 1)
        } else {
            None
        };
        if let Some(next) = next {
            self.report.instructions += lanes.len() as u64;
            #[cfg(test)]
            for &lane in lanes {
                self.record_trace(lane, function, pc);
            }

            for &lane in lanes {
                self.cursors[lane].pc = next;
            }

            // The warp stays converged when its lanes move together: every lane to the next instruction, or every lane along the branch.
            self.warps[warp_id].converged = (is_converged
                && (next == pc + 1 || active_mask == matched_mask))
                .then_some(matched_mask);
        } else {
            // Only guarded-off lanes, which all moved to the next instruction, keep the warp converged.
            self.warps[warp_id].converged =
                (is_converged && lanes.is_empty()).then_some(matched_mask);
            for &lane in lanes {
                self.report.instructions += 1;
                #[cfg(test)]
                self.record_trace(lane, function, pc);
                self.execute(
                    global,
                    lane,
                    &instruction.operation,
                    active_mask,
                    cancellation,
                )
                .map_err(|error| self.location(lane, error))?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn record_trace(&mut self, lane: usize, function: FunctionId, pc: usize) {
        if self.trace.len() < 4096 {
            self.trace.push(TraceEntry { lane, function, pc });
        }
    }

    fn take_report(&mut self) -> ExecutionReport {
        mem::take(&mut self.report)
    }

    fn execute(
        &mut self,
        global: &mut Memory,
        lane: usize,
        operation: &Operation,
        active_mask: u32,
        cancellation: &AtomicBool,
    ) -> Result<()> {
        let step = match operation {
            // An operation whose results only reach registers leaves them undefined when it reads an undefined value, as a GPU computes garbage from garbage.
            // The value faults only where it decides a branch, an address, or an atomic.
            Operation::Integer(operation) => {
                self.propagate_undefined(|engine| engine.execute_integer(lane, operation))?;
                Step::Advance
            }
            Operation::Float(operation) => {
                self.propagate_undefined(|engine| engine.execute_float(lane, operation))?;
                Step::Advance
            }
            Operation::Data(operation) => {
                self.propagate_undefined(|engine| engine.execute_data(lane, operation))?;
                Step::Advance
            }
            Operation::Memory(operation @ MemoryOperation::ConvertAddress { .. }) => {
                self.propagate_undefined(|engine| engine.execute_memory(global, lane, operation))?;
                Step::Advance
            }
            Operation::Memory(operation) => {
                self.execute_memory(global, lane, operation)?;
                Step::Advance
            }
            Operation::Async(operation) => {
                // `mbarrier` arrivals release at CTA scope, and copies may read what the lane stored, so asynchronous operations publish to the CTA.
                global.publish(self.actor(lane), Scope::Cta);
                self.execute_async(global, lane, operation, cancellation)?
            }
            Operation::Control(operation) => {
                self.execute_control(global, lane, operation, cancellation)?
            }
            Operation::Collective(operation) => {
                if matches!(
                    operation,
                    CollectiveOperation::CtaBarrier { .. }
                        | CollectiveOperation::WarpBarrier { .. }
                ) {
                    global.publish(self.actor(lane), Scope::Cta);
                }
                self.execute_collective(global, lane, operation, active_mask)?
            }
        };
        if step == Step::Advance {
            self.cursors[lane].pc += 1;
        }
        Ok(())
    }

    fn pop(&mut self, lane: usize, memory: &mut Memory) {
        self.mark_waiting(lane);
        self.diverge(lane);
        let Some(frame) = self.lanes[lane].frames.pop() else {
            return;
        };
        let cursor = &mut self.cursors[lane];
        cursor.depth = self.lanes[lane].frames.len();
        if let Some(caller) = self.lanes[lane].frames.last() {
            (cursor.function, cursor.pc) = (caller.function, caller.resume_pc);
        }

        if !self.lanes[lane].frames.is_empty() {
            for address in frame.owned {
                memory.release(address);
            }

            memory.release_execution(self.grid, frame.charge);
            return;
        }

        // The entry frame's storage stays reserved for the lane the slot's next CTA puts here.
        for address in frame.owned {
            memory.recycle(address);
        }

        self.request_async(lane, self.lanes[lane].asynchronous.issued);
        self.report.completed_lanes += 1;
        let slot = self.slot(lane);
        self.slots[slot].remaining_lanes -= 1;
        if self.slots[slot].remaining_lanes == 0 {
            self.report.completed_ctas += 1;
            self.retire(slot, memory);
        }
    }

    fn retire(&mut self, slot: usize, memory: &mut Memory) {
        if self.slots[slot].cta.is_none()
            || self.slots[slot].remaining_lanes != 0
            || !self.lanes[self.slot_lanes(slot)]
                .iter()
                .all(|lane| lane.asynchronous.is_idle())
        {
            return;
        }

        let mut allocations = mem::take(&mut self.slots[slot].allocations);
        for &address in &allocations {
            let size = memory.recycle(address);
            self.forget_barriers(address..address + size as u64, memory);
        }

        allocations.clear();
        self.slots[slot].allocations = allocations;
        self.slots[slot].cta = None;
        self.free_slots.push(slot);
    }

    fn wait_warp(&mut self, lane: usize, mask: u32, operation: WarpOperation) -> Result<()> {
        if mask & self.lanes[lane].lane_bit() == 0 {
            return Err(ExecutionError::Invalid(
                "executing lane is absent from warp membership mask".into(),
            ));
        }

        self.park(lane, Waiting::Warp { mask, operation });
        self.mark_waiting(lane);
        Ok(())
    }

    /// Schedules the lane's slot and warp for waiter resolution after its state changes.
    fn mark_waiting(&mut self, lane: usize) {
        let slot = self.slot(lane);
        let warp = self.lanes[lane].warp;
        self.dirty_slots.mark(slot);
        self.dirty_warps.mark(warp);
    }

    fn park(&mut self, lane: usize, waiting: Waiting) {
        self.diverge(lane);
        self.lanes[lane].waiting = Some(waiting);
        self.cursors[lane].waiting = true;
    }

    fn release_waiter(&mut self, lane: usize) {
        if let Some(Waiting::Cta { count, .. }) = self.lanes[lane].waiting.take() {
            let slot = self.slot(lane);
            let slot = &mut self.slots[slot];
            slot.barrier_waiters -= 1;
            slot.counted_waiters -= usize::from(count.is_some());
        }

        self.diverge(lane);
        self.cursors[lane].waiting = false;
        self.cursors[lane].pc += 1;
    }

    fn diverge(&mut self, lane: usize) {
        let warp = self.lanes[lane].warp;
        self.warps[warp].converged = None;
    }

    /// Resolves waiters in the slots and warps whose state changed since the last turn.
    fn resolve_waiters(&mut self, cancellation: &AtomicBool) -> Result<()> {
        let slots = self.dirty_slots.take();
        let warps = self.dirty_warps.take();
        let result = self.resolve_marked(&slots, &warps, cancellation);
        self.dirty_slots.restore(slots);
        self.dirty_warps.restore(warps);
        result
    }

    fn resolve_marked(
        &mut self,
        slots: &[usize],
        warps: &[usize],
        cancellation: &AtomicBool,
    ) -> Result<()> {
        self.resolve_matrices(warps, cancellation)?;
        for &slot in slots {
            cancel(cancellation)?;
            self.resolve_cta_barriers(slot)?;
        }
        self.resolve_warp_collectives(warps, cancellation)
    }

    /// Releases every named barrier of the CTA in one slot whose arrival condition holds.
    fn resolve_cta_barriers(&mut self, slot: usize) -> Result<()> {
        // A barrier without a thread count waits for every live lane, so until enough lanes arrive no barrier can release.
        let state = &self.slots[slot];
        if state.barrier_waiters == 0
            || (state.counted_waiters == 0 && state.barrier_waiters < state.remaining_lanes)
        {
            return Ok(());
        }

        let range = self.slot_lanes(slot);
        // One membership bit per lane, grouped into warp masks.
        let mut live = [0u32; WARPS_PER_CTA];
        let mut live_count = 0;
        let mut participants = [[0u32; WARPS_PER_CTA]; NAMED_BARRIERS];
        let mut first: [Option<(usize, Option<usize>)>; NAMED_BARRIERS] = [None; NAMED_BARRIERS];
        for lane in range.clone() {
            let local = lane - range.start;
            let (warp, bit) = (local / WARP_SIZE, 1 << (local % WARP_SIZE));
            if !self.lanes[lane].frames.is_empty() {
                live[warp] |= bit;
                live_count += 1;
            }

            let Some(Waiting::Cta {
                barrier,
                generation,
                count,
                ..
            }) = self.lanes[lane].waiting
            else {
                continue;
            };
            if generation != self.slots[slot].generations[barrier] {
                continue;
            }

            match first[barrier] {
                Some((leader, expected)) if expected != count => {
                    return Err(self.location(
                        leader,
                        ExecutionError::Invalid("inconsistent barrier counts".into()),
                    ));
                }
                Some(_) => {}
                None => first[barrier] = Some((lane, count)),
            }

            participants[barrier][warp] |= bit;
        }

        for (barrier, mut participants) in participants.into_iter().enumerate() {
            let Some((_, count)) = first[barrier] else {
                continue;
            };
            // Only warps whose live lanes have all arrived count toward the barrier.
            let mut arrived_count = 0;
            let mut arrived_warps = 0;
            for (waiting, &live) in participants.iter_mut().zip(&live) {
                if live != 0 && *waiting & live == live {
                    arrived_warps += 1;
                    arrived_count += live.count_ones() as usize;
                    *waiting = live;
                } else {
                    *waiting = 0;
                }
            }

            let ready = count.map_or(arrived_count == live_count, |count| {
                arrived_warps * WARP_SIZE >= count
            });
            if !ready {
                continue;
            }

            self.slots[slot].generations[barrier] += 1;
            let lanes = participants
                .iter()
                .enumerate()
                .flat_map(|(warp, &arrived)| {
                    warp::set_bits(arrived).map(move |bit| range.start + warp * WARP_SIZE + bit)
                })
                .collect::<Vec<_>>();
            let (mut arrived, mut set) = (0, 0);
            for &lane in &lanes {
                if let Some(Waiting::Cta {
                    reduction: Some((_, predicate)),
                    ..
                }) = self.lanes[lane].waiting
                {
                    arrived += 1;
                    set += u32::from(predicate);
                }
            }

            for lane in lanes {
                if let Some(Waiting::Cta {
                    reduction: Some((reduction, _)),
                    ..
                }) = self.lanes[lane].waiting
                {
                    let (value, ty) = match reduction.op {
                        ir::BarrierOp::Popc => (set, ScalarType::U32),
                        ir::BarrierOp::And => (u32::from(set == arrived), ScalarType::Pred),
                        ir::BarrierOp::Or => (u32::from(set != 0), ScalarType::Pred),
                    };
                    self.write(lane, reduction.destination, u128::from(value), ty);
                }

                self.release_waiter(lane);
            }
        }
        Ok(())
    }

    /// Completes every warp collective whose participants have all arrived.
    fn resolve_warp_collectives(
        &mut self,
        warps: &[usize],
        cancellation: &AtomicBool,
    ) -> Result<()> {
        for &warp in warps {
            cancel(cancellation)?;
            let range = self.warps[warp].lanes.clone();
            for leader in range.clone() {
                let Some(Waiting::Warp { mask, operation }) = &self.lanes[leader].waiting else {
                    continue;
                };
                let Some(arrivals) = self.collective_arrivals(range.clone(), *mask, operation)
                else {
                    continue;
                };
                self.complete_collective(&arrivals)?;
                for (lane, _) in arrivals {
                    self.release_waiter(lane);
                }
            }
        }
        Ok(())
    }

    /// Returns each live lane in `mask` with its operation once all of them wait at a matching collective with the same mask, or `None` while any is still missing.
    fn collective_arrivals(
        &self,
        range: Range<usize>,
        mask: u32,
        operation: &WarpOperation,
    ) -> Option<Vec<(usize, WarpOperation)>> {
        range
            .filter(|&lane| {
                mask & self.lanes[lane].lane_bit() != 0 && !self.lanes[lane].frames.is_empty()
            })
            .map(|lane| match &self.lanes[lane].waiting {
                Some(Waiting::Warp {
                    mask: waiting_mask,
                    operation: waiting,
                }) if *waiting_mask == mask && operation.matches(waiting) => {
                    Some((lane, waiting.clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// Writes every participant's result for one collective.
    fn complete_collective(&mut self, arrivals: &[(usize, WarpOperation)]) -> Result<()> {
        let live_mask = arrivals
            .iter()
            .fold(0u32, |mask, (lane, _)| mask | self.lanes[*lane].lane_bit());
        let ballot = arrivals.iter().fold(0u32, |mask, (lane, operation)| {
            if matches!(
                operation,
                WarpOperation::Vote {
                    predicate: true,
                    ..
                }
            ) {
                mask | self.lanes[*lane].lane_bit()
            } else {
                mask
            }
        });
        let reduced = arrivals
            .iter()
            .filter_map(|(_, operation)| match operation {
                WarpOperation::ReduceAdd { value, .. } => Some(*value),
                _ => None,
            })
            .fold(0u32, u32::wrapping_add);
        for (lane, operation) in arrivals {
            match operation {
                WarpOperation::Barrier => {}
                WarpOperation::ReduceAdd { destination, .. } => {
                    self.write(*lane, *destination, u128::from(reduced), ScalarType::U32);
                }
                WarpOperation::Vote {
                    mode, destination, ..
                } => {
                    let (value, ty) = match mode {
                        Vote::Ballot => (ballot, ScalarType::B32),
                        Vote::All => (u32::from(ballot == live_mask), ScalarType::Pred),
                        Vote::Any => (u32::from(ballot != 0), ScalarType::Pred),
                        Vote::Uniform => (
                            u32::from(ballot == 0 || ballot == live_mask),
                            ScalarType::Pred,
                        ),
                    };
                    self.write(*lane, *destination, u128::from(value), ty);
                }
                WarpOperation::Match {
                    mode,
                    destination,
                    all_equal,
                    value,
                } => {
                    let equal = arrivals
                        .iter()
                        .filter(|(_, other)| {
                            matches!(other, WarpOperation::Match { value: other, .. } if other == value)
                        })
                        .fold(0u32, |mask, (other, _)| mask | self.lanes[*other].lane_bit());
                    let is_uniform = equal == live_mask;
                    let result = match mode {
                        Match::Any => equal,
                        Match::All if is_uniform => live_mask,
                        Match::All => 0,
                    };
                    self.write(*lane, *destination, u128::from(result), ScalarType::B32);
                    if let Some(all_equal) = all_equal {
                        self.write(*lane, *all_equal, u128::from(is_uniform), ScalarType::Pred);
                    }
                }
                WarpOperation::Shuffle {
                    destination, valid, ..
                } => {
                    let (result, valid_value) = self.shuffle(*lane, operation, arrivals)?;
                    match result {
                        Some(result) => self.write(*lane, *destination, result, ScalarType::B32),
                        None => self.write_unspecified(*lane, *destination),
                    }
                    if let Some(valid) = valid {
                        self.write(*lane, *valid, u128::from(valid_value), ScalarType::Pred);
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the value `lane` receives from a shuffle and whether its source lane was in range; an out-of-range shuffle returns the lane's own value.
    /// A source lane that did not take part, or whose value is undefined, gives `None`.
    fn shuffle(
        &self,
        lane: usize,
        operation: &WarpOperation,
        arrivals: &[(usize, WarpOperation)],
    ) -> Result<(Option<u128>, bool)> {
        let WarpOperation::Shuffle {
            mode,
            value,
            lane: delta,
            control,
            ..
        } = operation
        else {
            return Err(ExecutionError::Invalid("expected a shuffle".into()));
        };
        let own = self.lanes[lane].warp_lane();
        let segment = (control >> 8) & 31;
        let min = own & segment;
        let max = min | (control & 31 & !segment);
        let delta = delta & 31;
        let (source, in_range) = match mode {
            Shuffle::Up => (own.wrapping_sub(delta), own >= delta && own - delta >= max),
            Shuffle::Down => (own + delta, own + delta <= max),
            Shuffle::Butterfly => (own ^ delta, own ^ delta <= max),
            Shuffle::Index => (min | (delta & !segment), (min | (delta & !segment)) <= max),
        };
        if !in_range {
            return Ok((*value, false));
        }

        let value = arrivals
            .iter()
            .find_map(|(other, operation)| match operation {
                WarpOperation::Shuffle { value, .. }
                    if self.lanes[*other].warp_lane() == source =>
                {
                    *value
                }
                _ => None,
            });
        Ok((value, true))
    }
}

fn resolve_address(base: u64, offset: i64, space: Option<StateSpace>) -> Result<u64> {
    let value = base
        .checked_add_signed(offset)
        .ok_or_else(|| ExecutionError::Memory("address overflow".into()))?;
    let value = if space.is_none() {
        canonical_address(value)
    } else {
        value
    };
    Window::of(space.unwrap_or(StateSpace::Global))
        .base()
        .checked_add(value)
        .ok_or_else(|| ExecutionError::Memory("address window overflow".into()))
}

fn combine_predicate(value: bool, combined: Option<(BooleanOp, bool)>) -> bool {
    combined.map_or(value, |(op, rhs)| op.apply(value, rhs))
}

fn actor_of(lanes: &[Lane], device: usize, grid: GridId, threads: usize, lane: usize) -> Actor {
    let Lane { cta, thread, .. } = lanes[lane];
    // A slot's next CTA reuses its lane indices, so memory names a lane by its index in the grid.
    Actor {
        device,
        grid,
        cta,
        lane: cta * threads + thread,
    }
}
