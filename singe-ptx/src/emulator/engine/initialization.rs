//! Grid construction.
//! A grid reserves the storage of its resident CTAs up front, then builds each CTA into a free slot in bounded scheduler turns so other streams keep running.
//! A slot whose CTA retired takes the next CTA in linear order, as a GPU dispatches them.

use std::sync::{Arc, atomic::AtomicBool};

use crate::{
    ast::StateSpace,
    emulator::{
        CompiledKernel,
        engine::{
            AsyncLane, Cursor, Engine, Frame, Lane, Register, Result, cancel, frame_charge, product,
        },
        execution_error::ExecutionError,
        ir::{FrameObject, FrameRole},
        layout::{ModuleVariable, StorageLayout},
        memory::{CHUNK_BYTES, Memory, Owner, validate_address_size},
        runtime::{EmulatorOptions, LaunchConfig},
        target::{NAMED_BARRIERS, WARP_SIZE},
    },
};

const TABLE_CHUNK: usize = CHUNK_BYTES / size_of::<u64>();

#[derive(Clone, Copy)]
enum Phase {
    DynamicShared,
    Globals,
    Shared,
    Lane,
    Registers,
    Objects,
    FrameAllocations,
}

struct PendingAllocation {
    address: u64,
    argument: Option<usize>,
    initialized: bool,
    offset: usize,
}

pub(crate) struct Admission {
    slot: usize,
    cta: usize,
    phase: Phase,
    dynamic_address: u64,
    function: usize,
    object: usize,
    argument: usize,
    register: usize,
    thread: usize,
    frame: Option<Frame>,
    pending: Option<PendingAllocation>,
    work_bytes: usize,
}

pub(crate) struct GridBuilder {
    engine: Engine,
}

pub(crate) struct StoragePlan {
    pub(crate) charge: usize,
    dynamic_alignment: Option<u32>,
}

fn storage_size(layout: &StorageLayout) -> Result<usize> {
    usize::try_from(layout.byte_len()).map_err(|_| ExecutionError::ExecutionStateLimit)
}

pub(crate) fn storage_plan(code: &CompiledKernel, config: LaunchConfig) -> Result<StoragePlan> {
    let mut dynamic_alignment: Option<u32> = None;
    let mut shared = code
        .artifact
        .executable
        .module
        .variables
        .iter()
        .filter(|variable| variable.space == StateSpace::Shared)
        .map(|variable| (variable.layout, variable.dynamic))
        .chain(
            code.artifact
                .executable
                .functions
                .iter()
                .flat_map(|function| function.objects.iter())
                .filter(|object| {
                    object.space == StateSpace::Shared || object.role == FrameRole::KernelInput
                })
                .map(|object| (object.layout, object.dynamic)),
        )
        .try_fold(0usize, |sum, (layout, dynamic)| {
            if dynamic {
                dynamic_alignment = Some(dynamic_alignment.unwrap_or(1).max(layout.alignment()));
                Ok(sum)
            } else {
                sum.checked_add(
                    Memory::charge(storage_size(&layout)?)
                        .ok_or(ExecutionError::ExecutionStateLimit)?,
                )
                .ok_or(ExecutionError::ExecutionStateLimit)
            }
        })?;
    if dynamic_alignment.is_some() {
        shared = shared
            .checked_add(
                Memory::charge(config.shared_bytes).ok_or(ExecutionError::ExecutionStateLimit)?,
            )
            .ok_or(ExecutionError::ExecutionStateLimit)?;
    }

    let local = code
        .artifact
        .executable
        .entry_function()
        .objects
        .iter()
        .filter(|object| {
            object.space != StateSpace::Shared && object.role != FrameRole::KernelInput
        })
        .try_fold(0usize, |sum, object| {
            sum.checked_add(
                Memory::charge(storage_size(&object.layout)?)
                    .ok_or(ExecutionError::ExecutionStateLimit)?,
            )
            .ok_or(ExecutionError::ExecutionStateLimit)
        })?;
    let charge = product(config.block)?
        .checked_mul(local)
        .and_then(|local| local.checked_add(shared))
        .ok_or(ExecutionError::ExecutionStateLimit)?;
    Ok(StoragePlan {
        charge,
        dynamic_alignment,
    })
}

impl GridBuilder {
    pub(crate) fn create(
        code: &CompiledKernel,
        globals: &[u64],
        args: Arc<[Vec<u8>]>,
        config: LaunchConfig,
        cooperative: bool,
        options: &EmulatorOptions,
        memory: &mut Memory,
        device: usize,
    ) -> Result<Option<Self>> {
        let charge = Engine::grid_charge(code, globals.len(), config, options)?;
        if memory.has_grids() && !memory.can_reserve_grid(charge.total(charge.resident)?) {
            return Ok(None);
        }

        let grid = memory.begin_grid()?;
        match Engine::reserve_grid(
            code,
            globals,
            args,
            config,
            cooperative,
            options,
            memory,
            device,
            grid,
            charge,
        ) {
            Ok(engine) => Ok(Some(Self { engine })),
            Err(error) => {
                memory.release_grid(grid);
                Err(error)
            }
        }
    }

    pub(crate) fn release(&self, memory: &mut Memory) {
        self.engine.release(memory);
    }

    pub(crate) fn finish(self) -> Engine {
        self.engine
    }

    pub(crate) fn advance(
        &mut self,
        cancellation: &AtomicBool,
        memory: &mut Memory,
    ) -> Result<bool> {
        self.engine.admit(cancellation, memory)?;
        Ok(!self.engine.is_admitting())
    }
}

impl Engine {
    pub(crate) fn is_admitting(&self) -> bool {
        self.admission.is_some() || (!self.free_slots.is_empty() && self.next_cta < self.ctas)
    }

    pub(crate) fn admit(&mut self, cancellation: &AtomicBool, memory: &mut Memory) -> Result<()> {
        let mut admission = if let Some(admission) = self.admission.take() {
            admission
        } else {
            let Some(slot) = self.free_slots.pop() else {
                return Ok(());
            };
            let cta = self.next_cta;
            self.next_cta += 1;
            self.begin_cta(slot, cta)
        };
        admission.work_bytes = 0;
        for _ in 0..64 {
            if admission.advance_one(self, cancellation, memory)? {
                self.order.admit(self.slot_warps(admission.slot));
                return Ok(());
            }
            if admission.work_bytes >= CHUNK_BYTES {
                break;
            }
        }

        self.admission = Some(admission);
        Ok(())
    }

    fn begin_cta(&mut self, slot: usize, cta: usize) -> Admission {
        let state = &mut self.slots[slot];
        state.cta = Some(cta);
        state.globals.clear();
        for objects in &mut state.shared {
            objects.clear();
        }

        state.generations = [0; NAMED_BARRIERS];
        state.remaining_lanes = self.threads;
        state.barrier_waiters = 0;
        state.counted_waiters = 0;
        state.allocations.clear();
        Admission {
            slot,
            cta,
            phase: Phase::DynamicShared,
            dynamic_address: 0,
            function: 0,
            object: 0,
            argument: 0,
            register: 0,
            thread: 0,
            frame: None,
            pending: None,
            work_bytes: 0,
        }
    }
}

impl Admission {
    /// Performs one bounded unit of construction, returning whether the CTA is ready.
    fn advance_one(
        &mut self,
        engine: &mut Engine,
        cancellation: &AtomicBool,
        memory: &mut Memory,
    ) -> Result<bool> {
        cancel(cancellation)?;
        if self.pending.is_some() {
            self.initialize_pending(engine, memory)?;
            return Ok(false);
        }

        match self.phase {
            Phase::DynamicShared => self.reserve_dynamic_shared(engine, memory)?,
            Phase::Globals => self.bind_globals(engine, memory)?,
            Phase::Shared => self.bind_shared(engine, memory)?,
            Phase::Lane => return self.begin_lane(engine),
            Phase::Registers => self.clear_registers(engine),
            Phase::Objects => self.bind_frame_objects(engine)?,
            Phase::FrameAllocations => self.allocate_frame_object(engine, memory)?,
        }
        Ok(false)
    }

    /// Zero-initializes the pending allocation, then copies its kernel argument, one chunk per turn.
    fn initialize_pending(&mut self, engine: &Engine, memory: &mut Memory) -> Result<()> {
        let Some(pending) = &mut self.pending else {
            return Ok(());
        };
        if !pending.initialized {
            pending.initialized = memory.initialize_chunk(pending.address, false)?;
            self.work_bytes += CHUNK_BYTES;
            return Ok(());
        }

        if let Some(argument) = pending.argument {
            let value = &engine.args[argument];
            let end = pending.offset.saturating_add(CHUNK_BYTES).min(value.len());
            memory.initialize(pending.address, pending.offset, &value[pending.offset..end])?;
            self.work_bytes += end - pending.offset;
            pending.offset = end;
            if end != value.len() {
                return Ok(());
            }

            memory.protect(pending.address);
        }

        self.pending = None;
        Ok(())
    }

    /// Reserves storage for one object and schedules its initialization.
    fn reserve(
        &mut self,
        engine: &Engine,
        layout: &StorageLayout,
        space: StateSpace,
        owner: Owner,
        argument: Option<usize>,
        memory: &mut Memory,
    ) -> Result<u64> {
        let size = storage_size(layout)?;
        self.reserve_bytes(
            engine,
            size,
            layout.alignment(),
            space,
            owner,
            argument,
            memory,
        )
    }

    fn reserve_bytes(
        &mut self,
        engine: &Engine,
        size: usize,
        alignment: u32,
        space: StateSpace,
        owner: Owner,
        argument: Option<usize>,
        memory: &mut Memory,
    ) -> Result<u64> {
        let address = memory.reserve(size, alignment, space, owner)?;
        validate_address_size(address, size, engine.code.module.address_size)?;
        self.pending = Some(PendingAllocation {
            address,
            argument,
            initialized: false,
            offset: 0,
        });
        Ok(address)
    }

    fn reserve_shared(
        &mut self,
        engine: &mut Engine,
        size: usize,
        alignment: u32,
        memory: &mut Memory,
    ) -> Result<u64> {
        let owner = Owner::Cta(engine.grid, self.cta);
        let address = self.reserve_bytes(
            engine,
            size,
            alignment,
            StateSpace::Shared,
            owner,
            None,
            memory,
        )?;
        engine.slots[self.slot].allocations.push(address);
        Ok(address)
    }

    /// Reserves the CTA's dynamic shared region, which every dynamic declaration aliases.
    fn reserve_dynamic_shared(&mut self, engine: &mut Engine, memory: &mut Memory) -> Result<()> {
        if let Some(alignment) = engine.storage.dynamic_alignment {
            let size = engine.config.shared_bytes;
            self.dynamic_address = self.reserve_shared(engine, size, alignment, memory)?;
        }

        self.phase = Phase::Globals;
        Ok(())
    }

    /// Copies the module global addresses for this CTA, then binds its shared module variables one per turn.
    fn bind_globals(&mut self, engine: &mut Engine, memory: &mut Memory) -> Result<()> {
        let addresses = &mut engine.slots[self.slot].globals;
        let globals = &engine.module_globals;
        if addresses.len() < globals.len() {
            let end = addresses
                .len()
                .saturating_add(TABLE_CHUNK)
                .min(globals.len());
            self.work_bytes += (end - addresses.len()) * size_of::<u64>();
            addresses.extend_from_slice(&globals[addresses.len()..end]);
            return Ok(());
        }

        let variables = &engine.code.module.variables;
        if self.object == variables.len() {
            self.object = 0;
            self.function = 0;
            self.phase = Phase::Shared;
            return Ok(());
        }

        let id = self.object;
        self.object += 1;
        let ModuleVariable {
            dynamic,
            space,
            layout,
            ..
        } = variables[id];
        let address = if dynamic {
            self.dynamic_address
        } else if space == StateSpace::Shared {
            self.reserve_shared(engine, storage_size(&layout)?, layout.alignment(), memory)?
        } else {
            return Ok(());
        };
        engine.slots[self.slot].globals[id] = address;
        Ok(())
    }

    /// Builds each function's table of CTA-shared objects, one object per turn.
    fn bind_shared(&mut self, engine: &mut Engine, memory: &mut Memory) -> Result<()> {
        if self.function == engine.code.functions.len() {
            self.phase = Phase::Lane;
            return Ok(());
        }

        let function = &engine.code.functions[self.function];
        let tables = &mut engine.slots[self.slot].shared;
        if tables.len() == self.function {
            let mut objects = Vec::new();
            objects
                .try_reserve_exact(function.objects.len())
                .map_err(|_| ExecutionError::ExecutionStateLimit)?;
            tables.push(objects);
        }

        let objects = &mut tables[self.function];
        if objects.len() < function.objects.len() {
            let end = objects
                .len()
                .saturating_add(TABLE_CHUNK)
                .min(function.objects.len());
            self.work_bytes += (end - objects.len()) * size_of::<u64>();
            objects.resize(end, 0);
            return Ok(());
        }

        if self.object == function.objects.len() {
            self.object = 0;
            self.function += 1;
            return Ok(());
        }

        let id = self.object;
        self.object += 1;
        let FrameObject {
            dynamic,
            space,
            layout,
            role,
        } = function.objects[id];
        let address = if dynamic {
            self.dynamic_address
        } else if space == StateSpace::Shared {
            self.reserve_shared(engine, storage_size(&layout)?, layout.alignment(), memory)?
        } else if role == FrameRole::KernelInput && self.function == engine.code.entry.0 {
            // Kernel arguments are read-only and the same for every thread, so the CTA's lanes share one copy.
            self.argument += 1;
            let owner = Owner::Cta(engine.grid, self.cta);
            let argument = Some(self.argument - 1);
            let address = self.reserve(engine, &layout, space, owner, argument, memory)?;
            engine.slots[self.slot].allocations.push(address);
            address
        } else {
            return Ok(());
        };
        engine.slots[self.slot].shared[self.function][id] = address;
        Ok(())
    }

    /// Starts the next lane's entry frame, returning whether the CTA's last lane is in place.
    fn begin_lane(&mut self, engine: &Engine) -> Result<bool> {
        if self.thread == engine.threads {
            return Ok(true);
        }

        let function = engine.code.entry_function();
        let mut objects = Vec::new();
        objects
            .try_reserve_exact(function.objects.len())
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(function.objects.len())
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        self.frame = Some(Frame {
            function: engine.code.entry,
            resume_pc: 0,
            registers: Vec::new(),
            objects,
            owned,
            returns: Vec::new(),
            charge: frame_charge(function)?,
        });
        self.object = 0;
        self.argument = 0;
        self.register = 0;
        self.phase = Phase::Registers;
        Ok(false)
    }

    fn frame(&mut self) -> Result<&mut Frame> {
        self.frame
            .as_mut()
            .ok_or_else(|| ExecutionError::Invalid("missing initial frame".into()))
    }

    fn clear_registers(&mut self, engine: &mut Engine) {
        let count = engine.registers.count;
        let lane = &engine.lanes[self.slot * engine.threads + self.thread];
        // A warp's rows are contiguous, so its first lane clears them for every lane at once.
        if lane.warp_lane() != 0 {
            self.phase = Phase::Objects;
            return;
        }

        let row_bytes = size_of::<Register>() * WARP_SIZE;
        let end = self
            .register
            .saturating_add(CHUNK_BYTES / row_bytes)
            .max(self.register + 1)
            .min(count);
        engine.registers.clear_rows(lane.warp, self.register..end);
        self.work_bytes += (end - self.register) * row_bytes;
        self.register = end;
        if end == count {
            self.phase = Phase::Objects;
        }
    }

    /// Copies the CTA-shared object addresses into the entry frame.
    fn bind_frame_objects(&mut self, engine: &Engine) -> Result<()> {
        let frame = self
            .frame
            .as_mut()
            .ok_or_else(|| ExecutionError::Invalid("missing initial frame".into()))?;
        let objects = &engine.slots[self.slot].shared[frame.function.0];
        let end = frame
            .objects
            .len()
            .saturating_add(TABLE_CHUNK)
            .min(objects.len());
        self.work_bytes += (end - frame.objects.len()) * size_of::<u64>();
        frame
            .objects
            .extend_from_slice(&objects[frame.objects.len()..end]);
        if end == objects.len() {
            self.phase = Phase::FrameAllocations;
        }
        Ok(())
    }

    /// Allocates one lane-owned frame object per turn, then puts the finished lane in its slot.
    fn allocate_frame_object(&mut self, engine: &mut Engine, memory: &mut Memory) -> Result<()> {
        let function = self.frame()?.function;
        if self.object == engine.code.function(function).objects.len() {
            let frame = self
                .frame
                .take()
                .ok_or_else(|| ExecutionError::Invalid("missing initial frame".into()))?;
            engine.lanes[self.slot * engine.threads + self.thread] = Lane {
                cta: self.cta,
                thread: self.thread,
                warp: engine.lanes[self.slot * engine.threads + self.thread].warp,
                frames: vec![frame],
                waiting: None,
                carry: None,
                asynchronous: AsyncLane::default(),
            };
            engine.cursors[self.slot * engine.threads + self.thread] = Cursor {
                function: engine.code.entry,
                pc: 0,
                depth: 1,
                waiting: false,
            };
            engine.diverge(self.slot * engine.threads + self.thread);
            self.thread += 1;
            self.phase = Phase::Lane;
            return Ok(());
        }

        let id = self.object;
        self.object += 1;
        let object = engine.code.function(function).objects[id].clone();
        if object.space == StateSpace::Shared || object.role == FrameRole::KernelInput {
            return Ok(());
        }

        let argument = if object.role == FrameRole::Input {
            self.argument += 1;
            Some(self.argument - 1)
        } else {
            None
        };
        let owner = Owner::Lane(engine.grid, self.cta * engine.threads + self.thread);
        let address = self.reserve(
            engine,
            &object.layout,
            object.space,
            owner,
            argument,
            memory,
        )?;
        let frame = self.frame()?;
        frame.objects[id] = address;
        frame.owned.push(address);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::emulator::{ParsedModule, budget::Budget, runtime::Topology};

    #[test]
    fn test_dynamic_shared_aliases_charge_one_aligned_region_per_cta() {
        let code = ParsedModule::parse(
            ".version 9.3 .target sm_80 .address_size 64
            .extern .shared .align 4 .b8 a[];
            .extern .shared .align 16 .b8 b[];
            .entry k() { .extern .shared .align 64 .b8 c[]; ret; }",
        )
        .unwrap()
        .compile("k")
        .unwrap();
        for size in [0, CHUNK_BYTES + 1] {
            let config = LaunchConfig::create([2, 1, 1], [1; 3], size).unwrap();
            let storage = storage_plan(&code, config).unwrap();
            assert_eq!(storage.charge, Memory::charge(size).unwrap());
            assert_eq!(storage.dynamic_alignment, Some(64));
            let options = EmulatorOptions::default();
            let budget = Arc::new(Budget::new(options.execution_storage_bytes));
            let mut memory = Memory::new(0, Topology::default(), Arc::clone(&budget));
            let flag = AtomicBool::new(false);
            let builder = GridBuilder::create(
                &code,
                &[0, 0],
                Arc::new([]),
                config,
                false,
                &options,
                &mut memory,
                0,
            )
            .unwrap()
            .unwrap();
            let reserved = budget.used();
            builder.release(&mut memory);
            assert_eq!(budget.used(), 0);
            let mut engine =
                Engine::create(&code, &[0, 0], config, &[], &options, &flag, &mut memory).unwrap();
            assert_eq!(budget.used(), reserved);
            for slot in &engine.slots {
                let address = slot.globals[0];
                assert!(address.is_multiple_of(64));
                assert_eq!(slot.globals[1], address);
                assert_eq!(slot.shared[0][0], address);
                if size == 0 {
                    assert!(memory.read(address, 0, 1, None, None).unwrap().is_empty());
                } else {
                    assert!(matches!(
                        memory.read(address, 1, 1, None, None),
                        Err(ExecutionError::Indeterminate(_))
                    ));
                }
            }
            assert_ne!(engine.slots[0].globals[0], engine.slots[1].globals[0]);
            while engine.step(&mut memory, &flag).unwrap().is_none() {}
            engine.release(&mut memory);
            assert_eq!(budget.used(), 0);

            let limited = Arc::new(Budget::new(reserved - 1));
            let mut memory = Memory::new(0, Topology::default(), Arc::clone(&limited));
            assert!(matches!(
                GridBuilder::create(
                    &code,
                    &[0, 0],
                    Arc::new([]),
                    config,
                    false,
                    &options,
                    &mut memory,
                    0
                ),
                Err(ExecutionError::ExecutionStateLimit)
            ));
            assert_eq!(limited.used(), 0);
        }
        let no_shared =
            ParsedModule::parse(".version 9.3 .target sm_80 .address_size 64 .entry k() {ret;}")
                .unwrap()
                .compile("k")
                .unwrap();
        assert_eq!(
            storage_plan(
                &no_shared,
                LaunchConfig::create([1; 3], [1; 3], usize::MAX).unwrap()
            )
            .unwrap()
            .charge,
            0
        );
    }

    #[test]
    fn test_grid_id_reads_keep_the_native_width_and_truncate_only_defined_legacy_reads() {
        let parsed = ParsedModule::parse(
            ".version 9.3 .target sm_80 .address_size 64
            .global .align 8 .u64 output[3]; .entry k() {
                .reg .u64 d; .reg .u32 r;
                mov.u64 d,%gridid; st.global.u64 [output],d;
                mov.u32 r,%gridid; cvt.u64.u32 d,r; st.global.u64 [output+8],d;
                cvt.u64.u16 d,%gridid; st.global.u64 [output+16],d; ret;
            }",
        )
        .unwrap();
        let code = parsed.compile("k").unwrap();
        let options = EmulatorOptions::default();
        let cancellation = AtomicBool::new(false);
        let mut memory = Memory::new(
            4096,
            Topology::default(),
            Arc::new(Budget::new(options.execution_storage_bytes)),
        );
        let address = memory
            .allocate(
                24,
                8,
                StateSpace::Global,
                Owner::Device(0),
                true,
                &cancellation,
            )
            .unwrap();
        let mut engine = Engine::create(
            &code,
            &[address],
            LaunchConfig::create([1; 3], [1; 3], 0).unwrap(),
            &[],
            &options,
            &cancellation,
            &mut memory,
        )
        .unwrap();
        let id = 0x1234_5678_abcd_ef05;
        engine.identify(id, 9);
        while engine.step(&mut memory, &cancellation).unwrap().is_none() {}
        let expected: Vec<_> = [id, id & 0xffff_ffff, id & 0xffff]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        assert_eq!(memory.read(address, 24, 8, None, None).unwrap(), expected);
        engine.release(&mut memory);
    }

    #[test]
    fn test_initial_storage_is_precharged_and_every_construction_checkpoint_can_cancel() {
        let parsed = ParsedModule::parse(
            ".version 9.3 .target sm_80 .address_size 64
            .extern .shared .align 16 .b8 dynamic_a[];
            .entry k(.param .align 16 .b8 input[131073]) {
                .extern .shared .align 64 .b8 dynamic_b[];
                .shared .b8 shared[131073]; .local .b8 local[131073];
                .reg .b32 r<4097>; ret;
            }",
        )
        .unwrap();
        let code = parsed.compile("k").unwrap();
        let config = LaunchConfig::create([2, 1, 1], [2, 1, 1], 131_073).unwrap();
        let options = EmulatorOptions::default();
        let arguments: Arc<[Vec<u8>]> = Arc::new([vec![19; 131_073]]);
        let mut checkpoints = 0;
        loop {
            let budget = Arc::new(Budget::new(options.execution_storage_bytes));
            let mut memory = Memory::new(0, Topology::default(), Arc::clone(&budget));
            let cancellation = AtomicBool::new(false);
            let mut builder = GridBuilder::create(
                &code,
                &[0],
                Arc::clone(&arguments),
                config,
                false,
                &options,
                &mut memory,
                0,
            )
            .unwrap()
            .unwrap();
            let reserved = budget.used();
            let mut complete = false;
            for _ in 0..checkpoints {
                complete = builder.advance(&cancellation, &mut memory).unwrap();
                assert_eq!(budget.used(), reserved);
                if complete {
                    break;
                }
            }
            if complete {
                let mut engine = builder.finish();
                assert!(engine.trace.is_empty());
                while engine.step(&mut memory, &cancellation).unwrap().is_none() {}
                engine.release(&mut memory);
                assert_eq!(budget.used(), 0);
                break;
            }
            cancellation.store(true, Ordering::Release);
            assert!(matches!(
                builder.advance(&cancellation, &mut memory),
                Err(ExecutionError::Cancelled)
            ));
            builder.release(&mut memory);
            assert_eq!(budget.used(), 0);
            checkpoints += 1;
        }
        assert!(checkpoints > 16);
    }
}
