use std::{array, iter};

use crate::{
    ast::{ScalarType, StateSpace},
    emulator::{
        decoded::{Decoded, FloatOp, IntegerOp, Operand},
        engine::{Engine, RegisterFile, Result, actor_of, combine_predicate, resolve_address},
        execution_error::ExecutionError,
        integer,
        ir::{
            Address, AddressBase, AddressConversion, BitUnary, BitwiseBinary, BooleanOp,
            DataOperation, Destination, FloatOperation, IntegerOperation, MemoryOperation,
            Operation, Predicate, Source, StoreOrder,
        },
        math,
        memory::{
            ACCESS_BYTES, Memory, WINDOW_BYTES, Window, canonical_address, generic_address,
            specific,
        },
        numeric::{self, mask},
        target::WARP_SIZE,
    },
};

type Values = [u128; WARP_SIZE];

const VECTOR_ELEMENTS: usize = 8;

struct Active<'a> {
    warp: usize,
    start: usize,
    mask: u32,
    lanes: &'a [usize],
}

impl<'a> Active<'a> {
    fn new(warp: usize, start: usize, lanes: &'a [usize]) -> Self {
        Self {
            warp,
            start,
            mask: lanes
                .iter()
                .fold(0, |mask, lane| mask | 1 << (lane - start)),
            lanes,
        }
    }

    fn bits(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.lanes.iter().map(|&lane| (lane, lane - self.start))
    }

    fn each(&self, mut compute: impl FnMut(usize) -> u128) -> Values {
        let mut values = [0; WARP_SIZE];
        for (_, bit) in self.bits() {
            values[bit] = compute(bit);
        }
        values
    }
}

impl Engine {
    pub(crate) fn execute_warp(
        &mut self,
        global: &mut Memory,
        warp: usize,
        lanes: &[usize],
        operation: &Operation,
    ) -> Result<bool> {
        let active = Active::new(warp, self.warps[warp].lanes.start, lanes);
        Ok(match operation {
            Operation::Integer(operation) => self.warp_integer(&active, operation),
            Operation::Float(operation) => self.warp_float(&active, operation),
            Operation::Data(operation) => self.warp_data(&active, operation),
            Operation::Memory(operation) => self.warp_memory(global, &active, operation)?,
            _ => false,
        })
    }

    pub(crate) fn execute_decoded(
        &mut self,
        global: &Memory,
        warp: usize,
        active: u32,
        decoded: &Decoded,
    ) -> bool {
        let file = &mut self.registers;
        let rows = warp * file.count;
        let is_defined = |source: Option<Operand>| match source {
            Some(Operand::Register(id)) => file.defined[rows + id] & active == active,
            _ => true,
        };
        if !decoded.sources().into_iter().all(is_defined) {
            return false;
        }

        let read = |values: &[u64], operand: Operand, bit: usize| match operand {
            Operand::Register(id) => values[(rows + id) * WARP_SIZE + bit],
            Operand::Constant(value) => value,
        };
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
                write_row(file, rows + destination, active, width, |values, bit| {
                    let (a, b) = (
                        read(values, a, bit) & kept,
                        read(values, b, bit) & amount_kept,
                    );
                    integer_lane(op, width, is_signed, a, b)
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
                write_row(
                    file,
                    rows + destination,
                    active,
                    result.bit_width(),
                    |values, bit| {
                        let a = extend(read(values, a, bit) & kept);
                        let b = extend(read(values, b, bit) & kept);
                        a.wrapping_mul(b)
                            .wrapping_add(read(values, c, bit) & result_kept)
                    },
                );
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
                let width = format.storage().bit_width();
                let kept = numeric::low_u64(mask(width));
                write_row(file, rows + destination, active, width, |values, bit| {
                    let a = u128::from(read(values, a, bit) & kept);
                    let b = u128::from(read(values, b, bit) & kept);
                    let c = u128::from(read(values, c, bit) & kept);
                    numeric::low_u64(match op {
                        FloatOp::Binary(op) => numeric::float_binary(op, format, a, b, control),
                        FloatOp::Fma => numeric::fma(format, a, b, c, control),
                    })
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
                write_row(
                    file,
                    rows + destination,
                    active,
                    to.bit_width(),
                    |values, bit| {
                        let value = u128::from(read(values, source, bit) & kept);
                        numeric::low_u64(numeric::convert(value, from, to, control))
                    },
                );
            }
            Decoded::Compare {
                op,
                ty,
                ftz,
                destination,
                inverse,
                a,
                b,
            } => {
                let kept = numeric::low_u64(mask(ty.bit_width()));
                let mut set = 0;
                for bit in set_bits(active) {
                    let a = u128::from(read(&file.values, a, bit) & kept);
                    let b = u128::from(read(&file.values, b, bit) & kept);
                    if numeric::compare(op, ty, a, b, ftz) {
                        set |= 1 << bit;
                    }
                }

                write_row(file, rows + destination, active, 1, |_, bit| {
                    u64::from(set & (1 << bit) != 0)
                });
                if let Some(inverse) = inverse {
                    write_row(file, rows + inverse, active, 1, |_, bit| {
                        u64::from(set & (1 << bit) == 0)
                    });
                }
            }
            Decoded::Select {
                ty,
                destination,
                a,
                b,
                predicate,
                is_negated,
            } => {
                write_row(
                    file,
                    rows + destination,
                    active,
                    ty.bit_width(),
                    |values, bit| {
                        let is_set =
                            (read(values, Operand::Register(predicate), bit) != 0) != is_negated;
                        read(values, if is_set { a } else { b }, bit)
                    },
                );
            }
            Decoded::Move {
                ty,
                destination,
                source,
            } => {
                write_row(
                    file,
                    rows + destination,
                    active,
                    ty.bit_width(),
                    |values, bit| read(values, source, bit),
                );
            }
            Decoded::Load {
                ty,
                space,
                destination,
                base,
                offset,
            } => {
                let start = self.warps[warp].lanes.start;
                let mut addresses = [(0, 0); WARP_SIZE];
                let mut locations = [0; WARP_SIZE];
                for (slot, bit) in addresses.iter_mut().zip(set_bits(active)) {
                    let base = read(&file.values, Operand::Register(base), bit);
                    let Ok(location) = resolve_address(base, offset, space) else {
                        return false;
                    };
                    *slot = (start + bit, location);
                    locations[bit] = location;
                }

                let size = (ty.bit_width() / 8) as usize;
                let lanes = active.count_ones() as usize;
                let actor =
                    |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                // Anything but defined bytes of one allocation every lane may access goes through the warp path, which reports faults lane by lane.
                let Some((origin, span)) =
                    global.warp_span(&addresses[..lanes], size, space, actor)
                else {
                    return false;
                };
                write_row(
                    file,
                    rows + destination,
                    active,
                    ty.bit_width(),
                    |_, bit| {
                        let offset = (locations[bit] - origin) as usize;
                        numeric::low_u64(numeric::little_endian(&span[offset..][..size]))
                    },
                );
            }
        }
        true
    }

    pub(crate) fn warp_guard(&self, warp: usize, lanes: &[usize], guard: Predicate) -> Option<u32> {
        let active = Active::new(warp, self.warps[warp].lanes.start, lanes);
        self.gather_predicate(&active, guard)
    }

    fn gather(&self, active: &Active, source: &Source, ty: ScalarType) -> Option<Values> {
        let bits = mask(ty.bit_width());
        match source {
            Source::Register(id) => {
                let (defined, low, high) = self.registers.row(active.warp, id.0);
                let undefined = active.mask & !defined;
                if undefined != 0 && !self.options.zero_uninitialized_registers {
                    return None;
                }

                // Every lane of the row is read, since a straight loop is cheaper than visiting the active lanes, and inactive lanes' values go unused.
                Some(array::from_fn(|bit| {
                    if undefined & (1 << bit) != 0 {
                        return 0;
                    }

                    let high = high.map_or(0, |high| u128::from(high[bit]) << 64);
                    (u128::from(low[bit]) | high) & bits
                }))
            }
            Source::Immediate(value) => Some([value & bits; WARP_SIZE]),
            Source::Special(_) | Source::Address { .. } => {
                let mut values = [0; WARP_SIZE];
                for (lane, bit) in active.bits() {
                    values[bit] = self.source(lane, source, ty).ok()?;
                }
                Some(values)
            }
        }
    }

    fn gather_optional(
        &self,
        active: &Active,
        source: Option<&Source>,
        ty: ScalarType,
    ) -> Option<Values> {
        source.map_or(Some([0; WARP_SIZE]), |source| {
            self.gather(active, source, ty)
        })
    }

    fn gather_predicate(&self, active: &Active, predicate: Predicate) -> Option<u32> {
        match predicate {
            Predicate::Constant(value) => Some(if value { u32::MAX } else { 0 }),
            Predicate::Register { register, negated } => {
                let values = self.gather(active, &Source::Register(register), ScalarType::Pred)?;
                let mut set = 0;
                for (_, bit) in active.bits() {
                    if (values[bit] != 0) != negated {
                        set |= 1 << bit;
                    }
                }
                Some(set)
            }
        }
    }

    fn gather_base(
        &self,
        active: &Active,
        address: Address,
        space: Option<StateSpace>,
    ) -> Option<Values> {
        match address.base {
            AddressBase::Register(id) => {
                let ty = self.code.entry_function().registers[id.0].ty;
                self.gather(active, &Source::Register(id), ty)
            }
            AddressBase::Object(object) => Some(active.each(|bit| {
                let address = self.object(active.start + bit, object);
                u128::from(if space.is_some() {
                    specific(address)
                } else {
                    address
                })
            })),
        }
    }

    fn scatter(
        &mut self,
        active: &Active,
        destination: Destination,
        values: &Values,
        ty: ScalarType,
        unspecified: u32,
    ) {
        self.scatter_with(active, destination, ty, unspecified, |bit| values[bit]);
    }

    fn scatter_with(
        &mut self,
        active: &Active,
        destination: Destination,
        ty: ScalarType,
        unspecified: u32,
        mut value: impl FnMut(usize) -> u128,
    ) {
        let Destination::Register(id) = destination else {
            return;
        };
        let declared = mask(self.code.entry_function().registers[id.0].ty.bit_width());
        let (width, is_signed) = (ty.bit_width(), ty.is_signed());
        let kept = mask(width) & declared;
        let (defined, low, mut high) = self.registers.row_mut(active.warp, id.0);
        *defined = (*defined | active.mask) & !unspecified;
        for bit in set_bits(active.mask) {
            // This is `extend` with the type's width and sign read once for the warp.
            let value = if is_signed {
                numeric::sign(value(bit), width).cast_unsigned() & declared
            } else {
                value(bit) & kept
            };
            low[bit] = numeric::low_u64(value);
            if let Some(high) = high.as_deref_mut() {
                high[bit] = numeric::low_u64(value >> 64);
            }
        }
    }

    fn warp_integer(&mut self, active: &Active, operation: &IntegerOperation) -> bool {
        match operation {
            IntegerOperation::Binary {
                op,
                ty,
                saturate,
                destination,
                a,
                b,
            } => {
                let (Some(a), Some(b)) = (self.gather(active, a, *ty), self.gather(active, b, *ty))
                else {
                    return false;
                };
                let mut unspecified = 0;
                let values = active.each(|bit| match integer::binary(*op, *ty, a[bit], b[bit]) {
                    Some(value) if *saturate => integer::saturate_s32(value.cast_signed()),
                    Some(value) => value,
                    None => {
                        unspecified |= 1 << bit;
                        0
                    }
                });
                self.scatter(active, *destination, &values, *ty, unspecified);
            }
            IntegerOperation::Multiply {
                saturate,
                ty,
                mode,
                destination,
                a,
                b,
                c,
            } => {
                let result_ty = integer::product_type(*ty, *mode);
                let (Some(a), Some(b), Some(c)) = (
                    self.gather(active, a, *ty),
                    self.gather(active, b, *ty),
                    self.gather_optional(active, c.as_ref(), result_ty),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, result_ty, 0, |bit| {
                    integer::multiply(a[bit], b[bit], c[bit], *ty, *mode, *saturate)
                });
            }
            IntegerOperation::Bitwise {
                op,
                ty,
                destination,
                a,
                b,
            } => {
                let (Some(a), Some(b)) = (self.gather(active, a, *ty), self.gather(active, b, *ty))
                else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| match op {
                    BitwiseBinary::And => a[bit] & b[bit],
                    BitwiseBinary::Or => a[bit] | b[bit],
                    BitwiseBinary::Xor => a[bit] ^ b[bit],
                });
            }
            IntegerOperation::Not {
                ty,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| !source[bit]);
            }
            IntegerOperation::Shift {
                direction,
                ty,
                destination,
                value,
                amount,
            } => {
                let (Some(value), Some(amount)) = (
                    self.gather(active, value, *ty),
                    self.gather(active, amount, ScalarType::U32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    integer::shift(value[bit], amount[bit], *ty, *direction)
                });
            }
            IntegerOperation::Unary {
                op,
                ty,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    integer::unary(*op, *ty, source[bit])
                });
            }
            IntegerOperation::BitUnary {
                op,
                ty,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                let result_ty = if matches!(op, BitUnary::Brev | BitUnary::Cnot) {
                    *ty
                } else {
                    ScalarType::U32
                };
                self.scatter_with(active, *destination, result_ty, 0, |bit| {
                    integer::bit_unary(*op, *ty, source[bit])
                });
            }
            IntegerOperation::Extract {
                ty,
                destination,
                value,
                position,
                length,
            } => {
                let (Some(value), Some(position), Some(length)) = (
                    self.gather(active, value, *ty),
                    self.gather(active, position, ScalarType::U32),
                    self.gather(active, length, ScalarType::U32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    integer::extract(
                        value[bit],
                        numeric::low_u32(position[bit]),
                        numeric::low_u32(length[bit]),
                        *ty,
                    )
                });
            }
            IntegerOperation::Insert {
                ty,
                destination,
                value,
                base,
                position,
                length,
            } => {
                let (Some(value), Some(base), Some(position), Some(length)) = (
                    self.gather(active, value, *ty),
                    self.gather(active, base, *ty),
                    self.gather(active, position, ScalarType::U32),
                    self.gather(active, length, ScalarType::U32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    integer::insert(
                        value[bit],
                        base[bit],
                        numeric::low_u32(position[bit]),
                        numeric::low_u32(length[bit]),
                        ty.bit_width(),
                    )
                });
            }
            IntegerOperation::Lop3 {
                destination,
                a,
                b,
                c,
                lut,
                predicate: None,
            } => {
                let (Some(a), Some(b), Some(c)) = (
                    self.gather(active, a, ScalarType::B32),
                    self.gather(active, b, ScalarType::B32),
                    self.gather(active, c, ScalarType::B32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, ScalarType::B32, 0, |bit| {
                    u128::from(integer::lop3(
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(c[bit]),
                        *lut,
                    ))
                });
            }
            IntegerOperation::Funnel {
                direction,
                range,
                destination,
                a,
                b,
                amount,
            } => {
                let (Some(a), Some(b), Some(amount)) = (
                    self.gather(active, a, ScalarType::B32),
                    self.gather(active, b, ScalarType::B32),
                    self.gather(active, amount, ScalarType::U32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, ScalarType::B32, 0, |bit| {
                    u128::from(integer::funnel(
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(amount[bit]),
                        *direction,
                        *range,
                    ))
                });
            }
            IntegerOperation::Permute {
                mode,
                destination,
                a,
                b,
                control,
            } => {
                let (Some(a), Some(b), Some(control)) = (
                    self.gather(active, a, ScalarType::B32),
                    self.gather(active, b, ScalarType::B32),
                    self.gather(active, control, ScalarType::U32),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, ScalarType::B32, 0, |bit| {
                    u128::from(integer::permute(
                        *mode,
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(control[bit]),
                    ))
                });
            }
            _ => return false,
        }
        true
    }

    fn warp_float(&mut self, active: &Active, operation: &FloatOperation) -> bool {
        match operation {
            FloatOperation::Unary {
                op,
                format,
                ftz,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, format.storage()) else {
                    return false;
                };
                self.scatter_with(active, *destination, format.storage(), 0, |bit| {
                    numeric::float_unary(*op, *format, source[bit], *ftz)
                });
            }
            FloatOperation::Binary {
                op,
                format,
                control,
                destination,
                a,
                b,
            } => {
                let ty = format.storage();
                let (Some(a), Some(b)) = (self.gather(active, a, ty), self.gather(active, b, ty))
                else {
                    return false;
                };
                self.scatter_with(active, *destination, ty, 0, |bit| {
                    numeric::float_binary(*op, *format, a[bit], b[bit], *control)
                });
            }
            FloatOperation::Fma {
                format,
                control,
                destination,
                a,
                b,
                c,
            } => {
                let ty = format.storage();
                let (Some(a), Some(b), Some(c)) = (
                    self.gather(active, a, ty),
                    self.gather(active, b, ty),
                    self.gather(active, c, ty),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, ty, 0, |bit| {
                    numeric::fma(*format, a[bit], b[bit], c[bit], *control)
                });
            }
            FloatOperation::Exponential {
                ftz,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, ScalarType::F32) else {
                    return false;
                };
                self.scatter_with(active, *destination, ScalarType::F32, 0, |bit| {
                    math::exponential(source[bit], *ftz)
                });
            }
            FloatOperation::Math {
                op,
                ty,
                control,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    math::evaluate(*op, *ty, source[bit], *control)
                });
            }
            FloatOperation::Test {
                property,
                ty,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                self.scatter_with(active, *destination, ScalarType::Pred, 0, |bit| {
                    u128::from(numeric::test_float(*property, *ty, source[bit]))
                });
            }
            FloatOperation::CopySign {
                ty,
                destination,
                sign,
                magnitude,
            } => {
                let (Some(sign), Some(magnitude)) = (
                    self.gather(active, sign, *ty),
                    self.gather(active, magnitude, *ty),
                ) else {
                    return false;
                };
                let sign_bit = 1 << (ty.bit_width() - 1);
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    (magnitude[bit] & !sign_bit) | (sign[bit] & sign_bit)
                });
            }
            FloatOperation::PackedConvert { .. } => return false,
        }
        true
    }

    fn warp_data(&mut self, active: &Active, operation: &DataOperation) -> bool {
        match operation {
            DataOperation::Move {
                ty,
                destination,
                source,
            } => {
                let Some(values) = self.gather(active, source, *ty) else {
                    return false;
                };
                self.scatter(active, *destination, &values, *ty, 0);
            }
            DataOperation::Convert {
                from,
                to,
                control,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *from) else {
                    return false;
                };
                self.scatter_with(active, *destination, *to, 0, |bit| {
                    numeric::convert(source[bit], *from, *to, *control)
                });
            }
            DataOperation::Compare {
                comparison,
                ty,
                ftz,
                destination,
                inverse,
                a,
                b,
                combine,
            } => {
                let (Some(a), Some(b)) = (self.gather(active, a, *ty), self.gather(active, b, *ty))
                else {
                    return false;
                };
                let combine = match combine {
                    Some(combine) => {
                        let Some(set) = self.gather_predicate(active, combine.predicate) else {
                            return false;
                        };
                        Some((combine.op, set))
                    }
                    None => None,
                };
                let combined = |bit: usize| -> Option<(BooleanOp, bool)> {
                    combine.map(|(op, set)| (op, set & (1 << bit) != 0))
                };
                let packed = *ty == ScalarType::F16x2;
                let compare_ty = if packed { ScalarType::F16 } else { *ty };
                let mut seconds = [0; WARP_SIZE];
                self.scatter_with(active, *destination, ScalarType::Pred, 0, |bit| {
                    let (a, b) = (a[bit], b[bit]);
                    let result = numeric::compare(
                        *comparison,
                        compare_ty,
                        if packed { a & 0xffff } else { a },
                        if packed { b & 0xffff } else { b },
                        *ftz,
                    );
                    let second = if packed {
                        numeric::compare(*comparison, compare_ty, a >> 16, b >> 16, *ftz)
                    } else {
                        !result
                    };
                    seconds[bit] = u128::from(combine_predicate(second, combined(bit)));
                    u128::from(combine_predicate(result, combined(bit)))
                });
                if let Some(inverse) = inverse {
                    self.scatter(active, *inverse, &seconds, ScalarType::Pred, 0);
                }
            }
            DataOperation::Select {
                ty,
                destination,
                a,
                b,
                predicate,
            } => {
                let (Some(a), Some(b), Some(set)) = (
                    self.gather(active, a, *ty),
                    self.gather(active, b, *ty),
                    self.gather_predicate(active, *predicate),
                ) else {
                    return false;
                };
                self.scatter_with(active, *destination, *ty, 0, |bit| {
                    if set & (1 << bit) != 0 {
                        a[bit]
                    } else {
                        b[bit]
                    }
                });
            }
            DataOperation::Pack {
                ty,
                part,
                destination,
                parts,
            } => {
                let width = part.bit_width();
                let mut values = [0; WARP_SIZE];
                for (index, source) in parts.iter().enumerate() {
                    let Some(part) = self.gather(active, source, *part) else {
                        return false;
                    };
                    for (_, bit) in active.bits() {
                        values[bit] |= part[bit] << (index as u32 * width);
                    }
                }

                self.scatter(active, *destination, &values, *ty, 0);
            }
            DataOperation::Unpack {
                ty,
                part,
                destinations,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                let width = part.bit_width();
                for (index, destination) in destinations.iter().enumerate() {
                    self.scatter_with(active, *destination, *part, 0, |bit| {
                        (source[bit] >> (index as u32 * width)) & mask(width)
                    });
                }
            }
            _ => return false,
        }
        true
    }

    fn warp_memory(
        &mut self,
        global: &mut Memory,
        active: &Active,
        operation: &MemoryOperation,
    ) -> Result<bool> {
        // Accesses stay one lane at a time, in lane order, as the per-lane path makes them, so a fault names the same lane and memory sees the same order.
        match operation {
            MemoryOperation::Load {
                ty,
                space,
                destinations,
                address,
            } => {
                let bytes = (ty.bit_width() / 8) as usize;
                let size = bytes * destinations.len();
                if size > ACCESS_BYTES || destinations.len() > VECTOR_ELEMENTS {
                    return Ok(false);
                }

                let Some(addresses) = self.warp_addresses(active, *address, *space) else {
                    return Ok(false);
                };
                let addresses = &addresses[..active.lanes.len()];
                let actor =
                    |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                if let Some((base, span)) = global.warp_span(addresses, size, *space, actor) {
                    let mut offsets = [0; WARP_SIZE];
                    for &(lane, address) in addresses {
                        offsets[lane - active.start] = (address - base) as usize;
                    }

                    for (index, destination) in destinations.iter().enumerate() {
                        self.scatter_with(active, *destination, *ty, 0, |bit| {
                            numeric::little_endian(&span[offsets[bit] + index * bytes..][..bytes])
                        });
                    }
                    return Ok(true);
                }

                let mut buffer = [0; WARP_SIZE * ACCESS_BYTES];
                let mut delivered = 0;
                let read = global.read_lanes(addresses, size, *space, actor, |lane, data| {
                    copy_bytes(&mut buffer[(lane - active.start) * size..][..size], data);
                    delivered += 1;
                });
                // The lanes read before a faulting lane keep their values, as they would one lane at a time.
                let done = Active::new(active.warp, active.start, &active.lanes[..delivered]);
                for (index, destination) in destinations.iter().enumerate() {
                    self.scatter_with(&done, *destination, *ty, 0, |bit| {
                        numeric::little_endian(&buffer[bit * size + index * bytes..][..bytes])
                    });
                }

                match read {
                    Ok(()) => {}
                    // The lane that read bytes never written, and the lanes after it, load one lane at a time, which leaves their destinations undefined where the bytes were.
                    Err((_, ExecutionError::Indeterminate(_))) => {
                        for &lane in &active.lanes[delivered..] {
                            self.execute_memory(global, lane, operation)
                                .map_err(|error| self.fault(active, lane, error))?;
                        }
                    }
                    Err((lane, error)) => return Err(self.fault(active, lane, error)),
                }
            }
            MemoryOperation::Store {
                ty,
                space,
                address,
                sources,
                order,
            } => {
                let bytes = (ty.bit_width() / 8) as usize;
                let size = bytes * sources.len();
                if size > ACCESS_BYTES || sources.len() > VECTOR_ELEMENTS {
                    return Ok(false);
                }

                let Some(addresses) = self.warp_addresses(active, *address, *space) else {
                    return Ok(false);
                };
                let addresses = &addresses[..active.lanes.len()];
                let mut values = [[0; WARP_SIZE]; VECTOR_ELEMENTS];
                for (values, source) in values.iter_mut().zip(sources) {
                    let Some(gathered) = self.gather(active, source, *ty) else {
                        return Ok(false);
                    };
                    *values = gathered;
                }

                let encode = |lane: usize, data: &mut [u8]| {
                    for (chunk, values) in data.chunks_exact_mut(bytes).zip(&values) {
                        chunk.copy_from_slice(&values[lane - active.start].to_le_bytes()[..bytes]);
                    }
                };
                // Without the weak memory model every store order is a plain write.
                if !global.is_weakly_ordered() {
                    let actor =
                        |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                    global
                        .write_lanes(addresses, size, *space, actor, encode)
                        .map_err(|(lane, error)| self.fault(active, lane, error))?;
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
                    .map_err(|error| self.fault(active, lane, error))?;
                }
            }
            MemoryOperation::ConvertAddress {
                ty,
                space,
                conversion,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return Ok(false);
                };
                let base = Window::of(*space).base();
                let mut values = [0; WARP_SIZE];
                for (_, bit) in active.bits() {
                    let value = numeric::low_u64(source[bit]);
                    values[bit] = if *conversion == AddressConversion::ToGeneric {
                        // An address outside the window faults, which the lanes report one at a time.
                        let Some(value) = base
                            .checked_add(value)
                            .filter(|v| *v < base + WINDOW_BYTES)
                            .map(generic_address)
                            .filter(|v| u128::from(*v) <= mask(ty.bit_width()))
                        else {
                            return Ok(false);
                        };
                        u128::from(value)
                    } else {
                        u128::from(canonical_address(value).wrapping_sub(base))
                            & mask(ty.bit_width())
                    };
                }

                self.scatter(active, *destination, &values, *ty, 0);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn warp_addresses(
        &self,
        active: &Active,
        address: Address,
        space: Option<StateSpace>,
    ) -> Option<[(usize, u64); WARP_SIZE]> {
        let mut addresses = [(0, 0); WARP_SIZE];
        if let AddressBase::Register(id) = address.base {
            // A defined base register is read in place; an undefined one goes through `gather_base`, which knows what an undefined lane reads.
            let (defined, low, high) = self.registers.row(active.warp, id.0);
            if defined & active.mask == active.mask && high.is_none() {
                for ((lane, bit), slot) in active.bits().zip(&mut addresses) {
                    *slot = (lane, resolve_address(low[bit], address.offset, space).ok()?);
                }
                return Some(addresses);
            }
        }

        let bases = self.gather_base(active, address, space)?;
        for ((lane, bit), slot) in active.bits().zip(&mut addresses) {
            let location =
                resolve_address(numeric::low_u64(bases[bit]), address.offset, space).ok()?;
            *slot = (lane, location);
        }
        Some(addresses)
    }

    fn fault(&mut self, active: &Active, lane: usize, error: ExecutionError) -> ExecutionError {
        // The lanes before the faulting one ran, and the faulting lane counts as issued, as they would one lane at a time.
        self.report.instructions += active.lanes.partition_point(|&other| other < lane) as u64 + 1;
        self.location(lane, error)
    }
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

fn write_row(
    file: &mut RegisterFile,
    row: usize,
    active: u32,
    width: u32,
    mut value: impl FnMut(&[u64], usize) -> u64,
) {
    // Each lane reads only its own cells, so writing one lane's result never changes what a later lane reads.
    let kept = numeric::low_u64(mask(width));
    let cells = row * WARP_SIZE;
    for bit in set_bits(active) {
        let value = value(&file.values, bit) & kept;
        file.values[cells + bit] = value;
    }

    file.defined[row] |= active;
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
