//! Loads, stores, atomics, and fences.

use crate::{
    ast::{FloatRoundingMode, ScalarType},
    emulator::{
        engine::{Engine, Result},
        execution_error::ExecutionError,
        integer,
        ir::{self, AddressConversion, Atomic, MemoryOperation, MulticastAccess, StoreOrder},
        memory::{
            ACCESS_BYTES, Memory, MulticastTarget, WINDOW_BYTES, Window, canonical_address,
            generic_address,
        },
        numeric::{self, mask},
    },
};

impl Engine {
    pub(crate) fn execute_memory(
        &mut self,
        global: &mut Memory,
        lane: usize,
        operation: &MemoryOperation,
    ) -> Result<()> {
        match operation {
            MemoryOperation::Load {
                ty,
                space,
                destinations,
                address,
                ..
            } => {
                let address = self.address(lane, *address, *space)?;
                let bytes = (ty.bit_width() / 8) as usize;
                let size = bytes * destinations.len();
                let mut buffer = [0; ACCESS_BYTES];
                let data = buffer
                    .get_mut(..size)
                    .ok_or_else(|| ExecutionError::Invalid("access wider than 64 bytes".into()))?;
                match self.read_memory(global, lane, address, size, size, *space) {
                    Ok(read) => {
                        data.copy_from_slice(&read);
                        for (destination, chunk) in
                            destinations.iter().zip(data.chunks_exact(bytes))
                        {
                            self.write(lane, *destination, numeric::little_endian(chunk), *ty);
                        }
                    }
                    // Bytes never written load as an undefined value, element by element, which faults only where it is used.
                    Err(ExecutionError::Indeterminate(_)) => {
                        for (destination, element) in
                            destinations.iter().zip((address..).step_by(bytes))
                        {
                            match self.read_memory(global, lane, element, bytes, bytes, *space) {
                                Ok(read) => {
                                    self.write(
                                        lane,
                                        *destination,
                                        numeric::little_endian(&read),
                                        *ty,
                                    );
                                }
                                Err(ExecutionError::Indeterminate(_)) => {
                                    self.write_unspecified(lane, *destination);
                                }
                                Err(error) => return Err(error),
                            }
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
            MemoryOperation::Store {
                ty,
                space,
                address,
                sources,
                order,
            } => {
                let address = self.address(lane, *address, *space)?;
                let bytes = (ty.bit_width() / 8) as usize;
                let mut buffer = [0; ACCESS_BYTES];
                let data = buffer
                    .get_mut(..bytes * sources.len())
                    .ok_or_else(|| ExecutionError::Invalid("access wider than 64 bytes".into()))?;
                let mut undefined = Vec::new();
                for ((source, chunk), element) in sources
                    .iter()
                    .zip(data.chunks_exact_mut(bytes))
                    .zip((address..).step_by(bytes))
                {
                    match self.defined_source(lane, source, *ty)? {
                        Some(value) => chunk.copy_from_slice(&value.to_le_bytes()[..bytes]),
                        None => undefined.push(element),
                    }
                }

                let data = &*data;
                if let StoreOrder::Release(scope) = order {
                    global.publish(self.actor(lane), *scope);
                }

                // A store of an undefined value becomes visible at once, which the weak model allows, so no pending store holds undefined bytes.
                if *order == StoreOrder::Weak && undefined.is_empty() {
                    global.write_weak(address, data, data.len(), *space, self.actor(lane))?;
                } else {
                    self.store_memory(global, lane, address, data, data.len(), *space)?;
                    for element in undefined {
                        global.mark_undefined(element, bytes, *space, self.actor(lane))?;
                    }
                }
            }
            MemoryOperation::ConvertAddress {
                ty,
                space,
                conversion,
                destination,
                source,
            } => {
                let value = numeric::low_u64(self.source(lane, source, *ty)?);
                let base = Window::of(*space).base();
                let value = if *conversion == AddressConversion::ToGeneric {
                    base.checked_add(value)
                        .filter(|v| *v < base + WINDOW_BYTES)
                        .map(generic_address)
                        .filter(|v| u128::from(*v) <= mask(ty.bit_width()))
                        .ok_or_else(|| {
                            ExecutionError::Memory("address outside state-space window".into())
                        })?
                } else {
                    // PTX leaves converting an address of another space undefined, and compilers convert before testing the space with `isspacep`, so only an access through the result faults.
                    let converted = canonical_address(value).wrapping_sub(base);
                    (u128::from(converted) & mask(ty.bit_width())) as u64
                };
                self.write(lane, *destination, u128::from(value), *ty);
            }
            MemoryOperation::Atomic {
                op,
                ty,
                space,
                destination,
                address,
                value,
                release,
            } => {
                let address = self.address(lane, *address, *space)?;
                if let Some(scope) = release {
                    global.publish(self.actor(lane), *scope);
                }

                let size = (ty.bit_width() / 8) as usize;
                let old = match self.read_memory(global, lane, address, size, size, *space) {
                    Ok(read) => {
                        let mut bytes = [0; 16];
                        bytes[..size].copy_from_slice(&read);
                        Some(u128::from_le_bytes(bytes))
                    }
                    // A GPU returns whatever bytes never written hold, so the old value is undefined; only an exchange stores a defined value over them.
                    Err(ExecutionError::Indeterminate(_)) => None,
                    Err(error) => return Err(error),
                };
                let value = self.source(lane, value, *ty)?;
                let compare = match op {
                    Atomic::CompareSwap { compare } => Some(self.source(lane, compare, *ty)?),
                    _ => None,
                };
                let new = old.map_or_else(
                    || (*op == Atomic::Exchange).then_some(value),
                    |old| Some(atomic_update(op, *ty, old, value, compare)),
                );
                if let Some(new) = new {
                    self.store_memory(
                        global,
                        lane,
                        address,
                        &new.to_le_bytes()[..size],
                        size,
                        *space,
                    )?;
                }

                match old {
                    Some(old) => self.write(lane, *destination, old, *ty),
                    None => self.write_unspecified(lane, *destination),
                }
            }
            MemoryOperation::Multicast {
                access,
                ty,
                space,
                address,
                destinations,
                sources,
            } => {
                let address = self.address(lane, *address, *space)?;
                let bytes = (ty.bit_width() / 8) as usize;
                let count = destinations.len().max(sources.len());
                let targets = global.multicast_targets(
                    address,
                    bytes * count,
                    bytes * count,
                    Some(self.actor(lane)),
                )?;
                let element = |target: &MulticastTarget, index: usize| MulticastTarget {
                    base: target.base,
                    offset: target.offset + index * bytes,
                };
                let read = |global: &Memory, location: &MulticastTarget| -> Result<u128> {
                    Ok(numeric::little_endian(global.read_target(location, bytes)?))
                };
                if let MulticastAccess::LoadReduce(op) = access {
                    for (index, destination) in destinations.iter().enumerate() {
                        let mut combined = None;
                        for target in &targets {
                            let value = read(global, &element(target, index))?;
                            combined = Some(
                                combined
                                    .map_or(value, |old| atomic_update(op, *ty, old, value, None)),
                            );
                        }

                        self.write(lane, *destination, combined.unwrap_or(0), *ty);
                    }
                } else {
                    let values = sources
                        .iter()
                        .map(|source| self.source(lane, source, *ty))
                        .collect::<Result<Vec<_>>>()?;
                    for target in &targets {
                        for (index, value) in values.iter().enumerate() {
                            let location = element(target, index);
                            let new = if let MulticastAccess::Reduce(op) = access {
                                atomic_update(op, *ty, read(global, &location)?, *value, None)
                            } else {
                                *value
                            };
                            global.write_target(&location, &new.to_le_bytes()[..bytes]);
                        }
                    }
                }
            }
            MemoryOperation::Fence(scope) => global.publish(self.actor(lane), *scope),
            MemoryOperation::Prefetch => {}
        }
        Ok(())
    }
}

/// Returns the value an atomic operation stores, given the old memory value and its operand; `compare` is the resolved comparand of a compare-and-swap.
fn atomic_update(
    op: &Atomic,
    ty: ScalarType,
    old: u128,
    value: u128,
    compare: Option<u128>,
) -> u128 {
    match op {
        // `atom.add.f32` flushes subnormal inputs and results to zero; `atom.add.f64` keeps them.
        Atomic::Add if matches!(ty, ScalarType::F32 | ScalarType::F64) => {
            let is_single = ty == ScalarType::F32;
            numeric::float_binary(
                ir::FloatBinary::Add,
                if is_single {
                    ir::FloatFormat::F32
                } else {
                    ir::FloatFormat::F64
                },
                old,
                value,
                ir::FloatControl {
                    rounding: FloatRoundingMode::Rn,
                    ftz: is_single,
                    clamp: ir::Clamp::None,
                    nan: false,
                },
            )
        }
        Atomic::Add => old.wrapping_add(value),
        Atomic::Min => integer::binary(ir::IntegerBinary::Min, ty, old, value)
            .expect("min is defined for every input"),
        Atomic::Max => integer::binary(ir::IntegerBinary::Max, ty, old, value)
            .expect("max is defined for every input"),
        Atomic::And => old & value,
        Atomic::Or => old | value,
        Atomic::Xor => old ^ value,
        Atomic::Exchange => value,
        Atomic::CompareSwap { .. } => {
            if compare == Some(old) {
                value
            } else {
                old
            }
        }
        Atomic::Increment => {
            if old >= value {
                0
            } else {
                old + 1
            }
        }
        Atomic::Decrement => {
            if old == 0 || old > value {
                value
            } else {
                old - 1
            }
        }
    }
}
