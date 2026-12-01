use crate::{
    ast::StateSpace,
    emulator::{
        engine::{Engine, Result},
        execution_error::ExecutionError,
        ir::{Builtin, MemoryRef},
        memory::{Actor, Memory, Window, canonical_address, generic_address, specific},
        printf::{self, Arguments},
    },
};

const STRING_LIMIT: usize = 1 << 16;

const HEAP_ALIGNMENT: u32 = 16;

impl Engine {
    pub(crate) fn execute_builtin(
        &self,
        global: &mut Memory,
        lane: usize,
        builtin: Builtin,
        arguments: &[MemoryRef],
        returns: &[MemoryRef],
    ) -> Result<()> {
        let actor = self.actor(lane);
        let parameter = |global: &Memory, index: usize, size: usize| {
            let address = self.parameter_address(lane, arguments[index])?;
            read_integer(global, address, size, Some(StateSpace::Param), actor)
        };
        match builtin {
            Builtin::Printf => {
                let format = parameter(global, 0, 8)?;
                let buffer = parameter(global, 1, 8)?;
                let format = read_string(global, format, None, actor)?;
                let (text, count) = printf::format(
                    &format,
                    &mut Buffer {
                        global: &*global,
                        actor,
                        address: buffer,
                        offset: 0,
                    },
                )?;
                global.print(&text);
                let count = i32::try_from(count).unwrap_or(i32::MAX);
                self.store_result(global, lane, returns[0], &count.to_le_bytes())
            }
            Builtin::AssertFail => {
                let message = parameter(global, 0, 8)?;
                let file = parameter(global, 1, 8)?;
                let line = parameter(global, 2, 4)?;
                let function = parameter(global, 3, 8)?;
                let text = |address| -> Result<String> {
                    Ok(
                        String::from_utf8_lossy(&read_string(global, address, None, actor)?)
                            .into_owned(),
                    )
                };
                Err(ExecutionError::Assertion {
                    message: text(message)?,
                    file: text(file)?,
                    line: u32::try_from(line).unwrap_or(u32::MAX),
                    function: text(function)?,
                })
            }
            Builtin::Malloc => {
                let size = usize::try_from(parameter(global, 0, 8)?)
                    .map_err(|_| ExecutionError::MemoryLimit)?;
                // A device heap that runs out returns null, as CUDA's does, rather than faulting.
                let address =
                    match global.allocate_device(self.device, size.max(1), HEAP_ALIGNMENT, false) {
                        Ok(address) => generic_address(address),
                        Err(
                            ExecutionError::MemoryLimit | ExecutionError::AddressSpaceExhausted(_),
                        ) => 0,
                        Err(error) => return Err(error),
                    };
                self.store_result(global, lane, returns[0], &address.to_le_bytes())
            }
            Builtin::Free => {
                let pointer = parameter(global, 0, 8)?;
                if pointer == 0 {
                    return Ok(());
                }

                let address = generic_target(pointer)?;
                if !global.is_allocation_start(address)
                    || global.device_of(address) != Some(self.device)
                {
                    return Err(ExecutionError::Memory(
                        "free of a pointer that device malloc did not return".into(),
                    ));
                }

                global.release(address);
                Ok(())
            }
        }
    }

    fn parameter_address(&self, lane: usize, object: MemoryRef) -> Result<u64> {
        Window::of(StateSpace::Param)
            .base()
            .checked_add(specific(self.object(lane, object)))
            .ok_or_else(|| ExecutionError::Memory("address window overflow".into()))
    }

    fn store_result(
        &self,
        global: &mut Memory,
        lane: usize,
        result: MemoryRef,
        bytes: &[u8],
    ) -> Result<()> {
        global.write(
            self.parameter_address(lane, result)?,
            bytes,
            bytes.len(),
            Some(StateSpace::Param),
            Some(self.actor(lane)),
        )
    }
}

struct Buffer<'a> {
    global: &'a Memory,
    actor: Actor,
    address: u64,
    offset: u64,
}

impl Arguments for Buffer<'_> {
    fn next(&mut self, size: usize) -> Result<u64> {
        let size_bytes = size as u64;
        self.offset = self.offset.next_multiple_of(size_bytes);
        let address = self
            .address
            .checked_add(self.offset)
            .ok_or_else(|| ExecutionError::Memory("printf argument address".into()))?;
        self.offset += size_bytes;
        read_integer(
            self.global,
            generic_target(address)?,
            size,
            None,
            self.actor,
        )
    }

    fn string(&mut self, address: u64, limit: Option<usize>) -> Result<Vec<u8>> {
        read_string(self.global, address, limit, self.actor)
    }
}

fn generic_target(pointer: u64) -> Result<u64> {
    Window::of(StateSpace::Global)
        .base()
        .checked_add(canonical_address(pointer))
        .ok_or_else(|| ExecutionError::Memory("address window overflow".into()))
}

fn read_integer(
    global: &Memory,
    address: u64,
    size: usize,
    space: Option<StateSpace>,
    actor: Actor,
) -> Result<u64> {
    let bytes = global.read(address, size, size, space, Some(actor))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}

fn read_string(
    global: &Memory,
    address: u64,
    limit: Option<usize>,
    actor: Actor,
) -> Result<Vec<u8>> {
    let limit = limit.unwrap_or(STRING_LIMIT).min(STRING_LIMIT);
    let mut text = Vec::new();
    while text.len() < limit {
        let next = address
            .checked_add(text.len() as u64)
            .ok_or_else(|| ExecutionError::Memory("string address".into()))?;
        let byte = global.read(generic_target(next)?, 1, 1, None, Some(actor))?[0];
        if byte == 0 {
            break;
        }

        text.push(byte);
    }
    Ok(text)
}
