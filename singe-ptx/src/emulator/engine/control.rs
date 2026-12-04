//! Branches, calls, returns, and lane termination.

use std::sync::atomic::AtomicBool;

use crate::{
    ast::ScalarType,
    emulator::{
        engine::{Engine, PausedAt, Result, Step, frame_charge},
        execution_error::ExecutionError,
        ir::{ControlOperation, FrameRole, FunctionId, MemoryRef},
        layout::ParameterLayout,
        memory::Memory,
        numeric,
    },
};

impl Engine {
    pub(crate) fn execute_control(
        &mut self,
        global: &mut Memory,
        lane: usize,
        operation: &ControlOperation,
        cancellation: &AtomicBool,
    ) -> Result<Step> {
        match operation {
            ControlOperation::Branch { target } => {
                self.cursors[lane].pc = target.0;
                return Ok(Step::Hold);
            }
            ControlOperation::Call {
                function,
                arguments,
                returns,
                ..
            } => {
                self.enter(global, lane, *function, arguments, returns, cancellation)?;
                return Ok(Step::Hold);
            }
            ControlOperation::IndirectCall {
                target,
                parameters,
                results,
                arguments,
                returns,
            } => {
                let address = numeric::low_u64(self.source(lane, target, ScalarType::U64)?);
                let function = *self.code.function_addresses.get(&address).ok_or_else(|| {
                    ExecutionError::Invalid(
                        "indirect call to an address that is not a function".into(),
                    )
                })?;
                let callee = self.code.function(function);
                if !is_same_signature(&callee.parameters, parameters)
                    || !is_same_signature(&callee.returns, results)
                {
                    return Err(ExecutionError::Invalid(
                        "indirect call target does not match its prototype".into(),
                    ));
                }

                self.enter(global, lane, function, arguments, returns, cancellation)?;
                return Ok(Step::Hold);
            }
            ControlOperation::Return => {
                if self.function(lane).noreturn {
                    return Err(ExecutionError::Invalid(
                        "noreturn function returned to its caller".into(),
                    ));
                }

                self.lanes[lane].carry = None;
                let frame = self.current(lane);
                let function = &self.code.function(frame.function);
                let mut copies = Vec::new();
                for ((id, _), address) in function
                    .objects
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.role == FrameRole::Return)
                    .zip(&frame.returns)
                {
                    copies.push((
                        frame.objects[id],
                        *address,
                        usize::try_from(function.objects[id].layout.byte_len())
                            .map_err(|_| ExecutionError::ExecutionStateLimit)?,
                    ));
                }

                for (source, destination, size) in copies {
                    global.copy_parameter(
                        source,
                        destination,
                        size,
                        self.actor(lane),
                        cancellation,
                    )?;
                }

                self.pop(lane, global);
                return Ok(Step::Hold);
            }
            ControlOperation::Exit => {
                while !self.lanes[lane].frames.is_empty() {
                    self.pop(lane, global);
                }
                return Ok(Step::Hold);
            }
            ControlOperation::Builtin {
                builtin,
                arguments,
                returns,
            } => self.execute_builtin(global, lane, *builtin, arguments, returns)?,
            ControlOperation::Trap => return Err(ExecutionError::Trap),
            ControlOperation::Sleep { duration } => {
                self.source(lane, duration, ScalarType::U32)?;
            }
            ControlOperation::Breakpoint => {
                if self.breakpoint.is_none() {
                    self.breakpoint = Some(PausedAt {
                        lane,
                        pc: self.cursors[lane].pc,
                    });
                }
            }
        }
        Ok(Step::Advance)
    }

    fn enter(
        &mut self,
        global: &mut Memory,
        lane: usize,
        function: FunctionId,
        arguments: &[MemoryRef],
        returns: &[MemoryRef],
        cancellation: &AtomicBool,
    ) -> Result<()> {
        if self.lanes[lane].frames.len() >= self.options.call_depth {
            return Err(ExecutionError::CallDepth);
        }

        let charge = frame_charge(self.code.function(function))?;
        global.reserve_execution(self.grid, charge)?;
        let values: Vec<_> = arguments
            .iter()
            .map(|argument| self.object(lane, *argument))
            .collect();
        let returns = returns
            .iter()
            .map(|result| self.object(lane, *result))
            .collect();
        let frame = self.frame(function, lane, &values, returns, cancellation, global)?;
        self.lanes[lane]
            .frames
            .try_reserve_exact(1)
            .map_err(|_| ExecutionError::ExecutionStateLimit)?;
        let cursor = &mut self.cursors[lane];
        let item = &mut self.lanes[lane];
        if let Some(caller) = item.frames.last_mut() {
            caller.resume_pc = cursor.pc + 1;
        }

        item.carry = None;
        item.frames.push(frame);
        (cursor.function, cursor.pc, cursor.depth) = (function, 0, item.frames.len());
        Ok(())
    }
}

fn is_same_signature(a: &[ParameterLayout], b: &[ParameterLayout]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a.layout, a.offset) == (b.layout, b.offset))
}
