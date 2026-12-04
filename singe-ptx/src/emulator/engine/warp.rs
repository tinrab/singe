use std::{array, iter};

use crate::{
    ast::{ScalarType, StateSpace},
    emulator::{
        decoded::{Base, Decoded, FloatOp, IntegerOp, Operand, Target, VECTOR_ELEMENTS},
        engine::{Engine, RegisterFile, Result, actor_of, combine_predicate, resolve_address},
        execution_error::ExecutionError,
        ir::{AddressConversion, MemoryOperation, Operation, Predicate, StoreOrder},
        memory::{
            ACCESS_BYTES, Memory, WINDOW_BYTES, Window, canonical_address, generic_address,
            specific,
        },
        numeric::{self, mask},
        target::WARP_SIZE,
    },
};

impl Engine {
    pub(crate) fn warp_guard(&self, warp: usize, matched: u32, guard: Predicate) -> Option<u32> {
        match guard {
            Predicate::Constant(value) => Some(if value { matched } else { 0 }),
            Predicate::Register { register, negated } => {
                let (defined, low) = self.registers.row(warp, register.0);
                if matched & !defined != 0 && !self.options.zero_uninitialized_registers {
                    return None;
                }

                Some(
                    set_bits(matched)
                        .filter(|&bit| (low[bit] != 0) != negated)
                        .fold(0, |set, bit| set | 1 << bit),
                )
            }
        }
    }

    pub(crate) fn execute_decoded(
        &mut self,
        global: &mut Memory,
        warp: usize,
        active: u32,
        decoded: &Decoded,
        operation: &Operation,
    ) -> Result<bool> {
        let rows = warp * self.registers.count;
        let mut defined = active;
        if !self.options.zero_uninitialized_registers {
            let file = &self.registers;
            decoded.sources(|operand| {
                if let Operand::Register(id) = operand {
                    defined &= file.defined[rows + id];
                }
            });
        }

        match decoded {
            Decoded::Load { .. } | Decoded::Store { .. } => {
                // An address or a stored value some lane has not defined faults or leaves bytes undefined, which the lanes do one at a time.
                if defined != active {
                    return Ok(false);
                }

                let Operation::Memory(operation) = operation else {
                    return Ok(false);
                };
                self.execute_access(global, warp, active, decoded, operation)
            }
            _ => Ok(execute_registers(
                &mut self.registers,
                rows,
                active,
                defined,
                decoded,
            )),
        }
    }

    fn execute_access(
        &mut self,
        global: &mut Memory,
        warp: usize,
        active: u32,
        decoded: &Decoded,
        operation: &MemoryOperation,
    ) -> Result<bool> {
        // Accesses stay one lane at a time, in lane order, as the per-lane path makes them, so a fault names the same lane and memory sees the same order.
        let start = self.warps[warp].lanes.start;
        let rows = warp * self.registers.count;
        match decoded {
            Decoded::Load {
                ty,
                space,
                destinations,
                base,
                offset,
            } => {
                let mut slots = [(0, 0); WARP_SIZE];
                let Some(addresses) =
                    self.addresses(warp, active, *base, *offset, *space, &mut slots)
                else {
                    return Ok(false);
                };
                let bytes = (ty.bit_width() / 8) as usize;
                let size = bytes * destinations.len();
                let actor =
                    |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                if let Some((origin, span)) = global.warp_span(addresses, size, *space, actor) {
                    let mut offsets = [0; WARP_SIZE];
                    for &(lane, address) in addresses {
                        offsets[lane - start] = (address - origin) as usize;
                    }

                    for (index, destination) in destinations.iter().enumerate() {
                        if let Some(destination) = destination {
                            write_row(
                                &mut self.registers,
                                rows,
                                *destination,
                                active,
                                active,
                                |_, bit| {
                                    let offset = offsets[bit] + index * bytes;
                                    numeric::little_endian(&span[offset..][..bytes])
                                },
                            );
                        }
                    }
                    return Ok(true);
                }

                let mut buffer = [0; WARP_SIZE * ACCESS_BYTES];
                let mut delivered = 0;
                let read = global.read_lanes(addresses, size, *space, actor, |lane, data| {
                    copy_bytes(&mut buffer[(lane - start) * size..][..size], data);
                    delivered += 1;
                });
                // The lanes read before a faulting lane keep their values, as they would one lane at a time.
                let done = addresses[..delivered]
                    .iter()
                    .fold(0, |done, &(lane, _)| done | 1 << (lane - start));
                for (index, destination) in destinations.iter().enumerate() {
                    if let Some(destination) = destination {
                        write_row(
                            &mut self.registers,
                            rows,
                            *destination,
                            done,
                            done,
                            |_, bit| {
                                let offset = bit * size + index * bytes;
                                numeric::little_endian(&buffer[offset..][..bytes])
                            },
                        );
                    }
                }

                match read {
                    Ok(()) => {}
                    // The lane that read bytes never written, and the lanes after it, load one lane at a time, which leaves their destinations undefined where the bytes were.
                    Err((_, ExecutionError::Indeterminate(_))) => {
                        for &(lane, _) in &addresses[delivered..] {
                            self.execute_memory(global, lane, operation)
                                .map_err(|error| self.fault(active, start, lane, error))?;
                        }
                    }
                    Err((lane, error)) => return Err(self.fault(active, start, lane, error)),
                }
            }
            Decoded::Store {
                ty,
                space,
                order,
                base,
                offset,
                sources,
            } => {
                let mut slots = [(0, 0); WARP_SIZE];
                let Some(addresses) =
                    self.addresses(warp, active, *base, *offset, *space, &mut slots)
                else {
                    return Ok(false);
                };
                let bytes = (ty.bit_width() / 8) as usize;
                let size = bytes * sources.len();
                let mut values = [[0; WARP_SIZE]; VECTOR_ELEMENTS];
                for (values, source) in values.iter_mut().zip(sources.iter()) {
                    for bit in set_bits(active) {
                        values[bit] = read_wide(&self.registers, rows, *source, bit);
                    }
                }

                let encode = |lane: usize, data: &mut [u8]| {
                    for (chunk, values) in data.chunks_exact_mut(bytes).zip(&values) {
                        chunk.copy_from_slice(&values[lane - start].to_le_bytes()[..bytes]);
                    }
                };
                // Without the weak memory model every store order is a plain write.
                if !global.is_weakly_ordered() {
                    let actor =
                        |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                    global
                        .write_lanes(addresses, size, *space, actor, encode)
                        .map_err(|(lane, error)| self.fault(active, start, lane, error))?;
                    return Ok(true);
                }

                for &(lane, location) in addresses {
                    let mut buffer = [0; ACCESS_BYTES];
                    let data = &mut buffer[..size];
                    encode(lane, data);
                    let actor = self.actor(lane);
                    match order {
                        StoreOrder::Weak => global.write_weak(location, data, size, *space, actor),
                        StoreOrder::Strong => {
                            global.write(location, data, size, *space, Some(actor))
                        }
                        StoreOrder::Release(scope) => {
                            global.publish(actor, *scope);
                            global.write(location, data, size, *space, Some(actor))
                        }
                    }
                    .map_err(|error| self.fault(active, start, lane, error))?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn addresses<'a>(
        &self,
        warp: usize,
        active: u32,
        base: Base,
        offset: i64,
        space: Option<StateSpace>,
        addresses: &'a mut [(usize, u64); WARP_SIZE],
    ) -> Option<&'a [(usize, u64)]> {
        let start = self.warps[warp].lanes.start;
        let rows = warp * self.registers.count;
        for (slot, bit) in addresses.iter_mut().zip(set_bits(active)) {
            let lane = start + bit;
            let base = match base {
                Base::Register(id) => read(&self.registers, rows, Operand::Register(id), bit),
                Base::Object(object) => {
                    let address = self.object(lane, object);
                    if space.is_some() {
                        specific(address)
                    } else {
                        address
                    }
                }
            };
            // An address that overflows faults, which the lanes report one at a time.
            *slot = (lane, resolve_address(base, offset, space).ok()?);
        }
        Some(&addresses[..active.count_ones() as usize])
    }

    fn fault(
        &mut self,
        active: u32,
        start: usize,
        lane: usize,
        error: ExecutionError,
    ) -> ExecutionError {
        // The lanes before the faulting one ran, and the faulting lane counts as issued, as they would one lane at a time.
        let earlier = active & ((1 << (lane - start)) - 1);
        self.report.instructions += u64::from(earlier.count_ones()) + 1;
        self.location(lane, error)
    }
}

fn execute_registers(
    file: &mut RegisterFile,
    rows: usize,
    active: u32,
    defined: u32,
    decoded: &Decoded,
) -> bool {
    match *decoded {
        Decoded::Integer {
            op,
            ty,
            destination,
            a,
            b,
        } => {
            let width = ty.bit_width();
            let kept = numeric::low_u64(mask(width));
            let is_signed = ty.is_signed();
            let amount_kept = if matches!(op, IntegerOp::ShiftLeft | IntegerOp::ShiftRight) {
                u64::from(u32::MAX)
            } else {
                kept
            };
            write_row(file, rows, destination, active, defined, |file, bit| {
                let a = read(file, rows, a, bit) & kept;
                let b = read(file, rows, b, bit) & amount_kept;
                u128::from(integer_lane(op, width, is_signed, a, b))
            });
        }
        Decoded::MultiplyAdd {
            ty,
            result,
            destination,
            a,
            b,
            c,
        } => {
            let width = ty.bit_width();
            let kept = numeric::low_u64(mask(width));
            let result_kept = numeric::low_u64(mask(result.bit_width()));
            let is_signed = ty.is_signed();
            let extend = |value: u64| {
                if is_signed {
                    sign_extend(value, width).cast_unsigned()
                } else {
                    value
                }
            };
            write_row(file, rows, destination, active, defined, |file, bit| {
                let a = extend(read(file, rows, a, bit) & kept);
                let b = extend(read(file, rows, b, bit) & kept);
                let c = read(file, rows, c, bit) & result_kept;
                u128::from(a.wrapping_mul(b).wrapping_add(c))
            });
        }
        Decoded::Float {
            op,
            format,
            control,
            destination,
            a,
            b,
            c,
        } => {
            let kept = numeric::low_u64(mask(format.storage().bit_width()));
            write_row(file, rows, destination, active, defined, |file, bit| {
                let a = u128::from(read(file, rows, a, bit) & kept);
                let b = u128::from(read(file, rows, b, bit) & kept);
                let c = u128::from(read(file, rows, c, bit) & kept);
                match op {
                    FloatOp::Binary(op) => numeric::float_binary(op, format, a, b, control),
                    FloatOp::Fma => numeric::fma(format, a, b, c, control),
                }
            });
        }
        Decoded::Convert {
            from,
            to,
            control,
            destination,
            source,
        } => {
            let kept = numeric::low_u64(mask(from.bit_width()));
            write_row(file, rows, destination, active, defined, |file, bit| {
                let value = u128::from(read(file, rows, source, bit) & kept);
                numeric::convert(value, from, to, control)
            });
        }
        Decoded::Compare {
            op,
            ty,
            ftz,
            destination,
            inverse,
            a,
            b,
            combine,
        } => {
            let kept = numeric::low_u64(mask(ty.bit_width()));
            let is_packed = ty == ScalarType::F16x2;
            let compared = if is_packed { ScalarType::F16 } else { ty };
            let half = if is_packed { 0xffff } else { u128::MAX };
            let (mut set, mut second) = (0u32, 0u32);
            for bit in set_bits(active & defined) {
                let a = u128::from(read(file, rows, a, bit) & kept);
                let b = u128::from(read(file, rows, b, bit) & kept);
                let combined = combine.map(|(op, predicate, is_negated)| {
                    (op, (read(file, rows, predicate, bit) != 0) != is_negated)
                });
                let result = numeric::compare(op, compared, a & half, b & half, ftz);
                let other = if is_packed {
                    numeric::compare(op, compared, a >> 16, b >> 16, ftz)
                } else {
                    !result
                };
                set |= u32::from(combine_predicate(result, combined)) << bit;
                second |= u32::from(combine_predicate(other, combined)) << bit;
            }

            write_row(file, rows, destination, active, defined, |_, bit| {
                u128::from((set >> bit) & 1)
            });
            if let Some(inverse) = inverse {
                write_row(file, rows, inverse, active, defined, |_, bit| {
                    u128::from((second >> bit) & 1)
                });
            }
        }
        Decoded::Select {
            destination,
            a,
            b,
            predicate,
            is_negated,
        } => {
            write_row(file, rows, destination, active, defined, |file, bit| {
                let is_set = (read(file, rows, predicate, bit) != 0) != is_negated;
                u128::from(read(file, rows, if is_set { a } else { b }, bit))
            });
        }
        Decoded::Move {
            destination,
            source,
        } => {
            write_row(file, rows, destination, active, defined, |file, bit| {
                u128::from(read(file, rows, source, bit))
            });
        }
        Decoded::Lanes {
            op,
            destination,
            sources,
            widths,
        } => {
            // A lane whose result PTX leaves unspecified, such as a division by zero, gets an undefined destination.
            let mut values = [0; WARP_SIZE];
            let mut specified = defined;
            for bit in set_bits(active & defined) {
                let operands = array::from_fn(|index| {
                    read_wide(file, rows, sources[index], bit) & mask(widths[index])
                });
                match op.evaluate(operands) {
                    Some(value) => values[bit] = value,
                    None => specified &= !(1 << bit),
                }
            }

            write_row(file, rows, destination, active, specified, |_, bit| {
                values[bit]
            });
        }
        Decoded::Unpack {
            width,
            part,
            ref destinations,
            source,
        } => {
            // Every part is read before any is written, since a destination may be the source.
            let mut values = [0; WARP_SIZE];
            for bit in set_bits(active & defined) {
                values[bit] = read_wide(file, rows, source, bit) & mask(width);
            }

            for (index, destination) in (0..).zip(destinations.iter()) {
                if let Some(destination) = *destination {
                    write_row(file, rows, destination, active, defined, |_, bit| {
                        (values[bit] >> (index * part)) & mask(part)
                    });
                }
            }
        }
        Decoded::ConvertAddress {
            ty,
            space,
            conversion,
            destination,
            source,
        } => {
            let base = Window::of(space).base();
            let bits = mask(ty.bit_width());
            let mut values = [0; WARP_SIZE];
            for bit in set_bits(active & defined) {
                let value = numeric::low_u64(read_wide(file, rows, source, bit) & bits);
                values[bit] = if conversion == AddressConversion::ToGeneric {
                    // An address outside the window faults, which the lanes report one at a time.
                    let Some(value) = base
                        .checked_add(value)
                        .filter(|value| *value < base + WINDOW_BYTES)
                        .map(generic_address)
                        .filter(|value| u128::from(*value) <= bits)
                    else {
                        return false;
                    };
                    u128::from(value)
                } else {
                    u128::from(canonical_address(value).wrapping_sub(base)) & bits
                };
            }

            write_row(file, rows, destination, active, defined, |_, bit| {
                values[bit]
            });
        }
        Decoded::Load { .. } | Decoded::Store { .. } => return false,
    }
    true
}

fn read(file: &RegisterFile, rows: usize, operand: Operand, bit: usize) -> u64 {
    match operand {
        Operand::Register(id) => file.values[(rows + id) * WARP_SIZE + bit],
        Operand::Constant(value) => value,
    }
}

fn read_wide(file: &RegisterFile, rows: usize, operand: Operand, bit: usize) -> u128 {
    match operand {
        Operand::Register(id) => {
            let cell = (rows + id) * WARP_SIZE + bit;
            let high = file
                .high
                .get(cell)
                .map_or(0, |&high| u128::from(high) << 64);
            u128::from(file.values[cell]) | high
        }
        Operand::Constant(value) => u128::from(value),
    }
}

fn write_row(
    file: &mut RegisterFile,
    rows: usize,
    target: Target,
    active: u32,
    defined: u32,
    mut value: impl FnMut(&RegisterFile, usize) -> u128,
) {
    // Each lane reads only its own cells, so writing one lane's result never changes what a later lane reads.
    let row = rows + target.register;
    let cells = row * WARP_SIZE;
    let has_high = !file.high.is_empty();
    let written = active & defined;
    for bit in set_bits(written) {
        let value = value(file, bit);
        if has_high {
            let stored = target.store(value);
            file.values[cells + bit] = numeric::low_u64(stored);
            file.high[cells + bit] = numeric::low_u64(stored >> 64);
        } else {
            file.values[cells + bit] = target.store_narrow(numeric::low_u64(value));
        }
    }

    // An undefined cell holds the zero `zero_uninitialized_registers` reads.
    for bit in set_bits(active & !written) {
        file.values[cells + bit] = 0;
        if has_high {
            file.high[cells + bit] = 0;
        }
    }

    file.defined[row] = (file.defined[row] & !active) | written;
}

fn copy_bytes(target: &mut [u8], source: &[u8]) {
    // A copy whose length is a constant here compiles to moves, where a run-time length calls `memcpy` for every lane.
    match source.len() {
        4 => target.copy_from_slice(&source[..4]),
        8 => target.copy_from_slice(&source[..8]),
        16 => target.copy_from_slice(&source[..16]),
        _ => target.copy_from_slice(source),
    }
}

pub(crate) fn set_bits(mut mask: u32) -> impl Iterator<Item = usize> {
    iter::from_fn(move || {
        if mask == 0 {
            return None;
        }

        let bit = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(bit)
    })
}

fn integer_lane(op: IntegerOp, width: u32, is_signed: bool, a: u64, b: u64) -> u64 {
    match op {
        IntegerOp::Add => a.wrapping_add(b),
        IntegerOp::Sub => a.wrapping_sub(b),
        IntegerOp::Min | IntegerOp::Max => {
            let is_less = if is_signed {
                sign_extend(a, width) < sign_extend(b, width)
            } else {
                a < b
            };
            if is_less == matches!(op, IntegerOp::Min) {
                a
            } else {
                b
            }
        }
        IntegerOp::And => a & b,
        IntegerOp::Or => a | b,
        IntegerOp::Xor => a ^ b,
        IntegerOp::ShiftLeft => a.checked_shl(shift_amount(b, width)).unwrap_or(0),
        IntegerOp::ShiftRight if is_signed => {
            // Shifting a sign-extended value by the width or more leaves only sign bits, as one bit less does.
            (sign_extend(a, width) >> shift_amount(b, width).min(width - 1)).cast_unsigned()
        }
        IntegerOp::ShiftRight => a.checked_shr(shift_amount(b, width)).unwrap_or(0),
    }
}

fn shift_amount(amount: u64, width: u32) -> u32 {
    // Every amount of the width or more shifts all bits out, so capping it there keeps it in `u32`.
    u32::try_from(amount.min(u64::from(width))).unwrap_or(width)
}

fn sign_extend(value: u64, width: u32) -> i64 {
    let unused = u64::BITS - width;
    (value << unused).cast_signed() >> unused
}
