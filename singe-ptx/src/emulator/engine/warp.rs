use crate::{
    ast::{ScalarType, StateSpace},
    emulator::{
        engine::{Engine, Result, actor_of, combine_predicate, resolve_address},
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
        numeric::{self, extend, mask},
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

    pub(crate) fn warp_guard(&self, warp: usize, lanes: &[usize], guard: Predicate) -> Option<u32> {
        let active = Active::new(warp, self.warps[warp].lanes.start, lanes);
        self.gather_predicate(&active, guard)
    }

    fn gather(&self, active: &Active, source: &Source, ty: ScalarType) -> Option<Values> {
        let bits = mask(ty.bit_width());
        let mut values = [0; WARP_SIZE];
        match source {
            Source::Register(id) => {
                let (defined, low, high) = self.registers.row(active.warp, id.0);
                if defined & active.mask != active.mask
                    && !self.options.zero_uninitialized_registers
                {
                    return None;
                }

                for (_, bit) in active.bits() {
                    if defined & (1 << bit) != 0 {
                        let high = high.map_or(0, |high| u128::from(high[bit]) << 64);
                        values[bit] = (u128::from(low[bit]) | high) & bits;
                    }
                }
            }
            Source::Immediate(value) => values = [value & bits; WARP_SIZE],
            Source::Special(_) | Source::Address { .. } => {
                for (lane, bit) in active.bits() {
                    values[bit] = self.source(lane, source, ty).ok()?;
                }
            }
        }
        Some(values)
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
        let Destination::Register(id) = destination else {
            return;
        };
        let declared = mask(self.code.entry_function().registers[id.0].ty.bit_width());
        let (defined, low, mut high) = self.registers.row_mut(active.warp, id.0);
        *defined = (*defined | active.mask) & !unspecified;
        for (_, bit) in active.bits() {
            let value = extend(values[bit], ty) & declared;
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
                let values = active
                    .each(|bit| integer::multiply(a[bit], b[bit], c[bit], *ty, *mode, *saturate));
                self.scatter(active, *destination, &values, result_ty, 0);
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
                let values = active.each(|bit| match op {
                    BitwiseBinary::And => a[bit] & b[bit],
                    BitwiseBinary::Or => a[bit] | b[bit],
                    BitwiseBinary::Xor => a[bit] ^ b[bit],
                });
                self.scatter(active, *destination, &values, *ty, 0);
            }
            IntegerOperation::Not {
                ty,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, *ty) else {
                    return false;
                };
                let values = active.each(|bit| !source[bit]);
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values =
                    active.each(|bit| integer::shift(value[bit], amount[bit], *ty, *direction));
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values = active.each(|bit| integer::unary(*op, *ty, source[bit]));
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values = active.each(|bit| integer::bit_unary(*op, *ty, source[bit]));
                self.scatter(active, *destination, &values, result_ty, 0);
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
                let values = active.each(|bit| {
                    integer::extract(
                        value[bit],
                        numeric::low_u32(position[bit]),
                        numeric::low_u32(length[bit]),
                        *ty,
                    )
                });
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values = active.each(|bit| {
                    integer::insert(
                        value[bit],
                        base[bit],
                        numeric::low_u32(position[bit]),
                        numeric::low_u32(length[bit]),
                        ty.bit_width(),
                    )
                });
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values = active.each(|bit| {
                    u128::from(integer::lop3(
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(c[bit]),
                        *lut,
                    ))
                });
                self.scatter(active, *destination, &values, ScalarType::B32, 0);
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
                let values = active.each(|bit| {
                    u128::from(integer::funnel(
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(amount[bit]),
                        *direction,
                        *range,
                    ))
                });
                self.scatter(active, *destination, &values, ScalarType::B32, 0);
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
                let values = active.each(|bit| {
                    u128::from(integer::permute(
                        *mode,
                        numeric::low_u32(a[bit]),
                        numeric::low_u32(b[bit]),
                        numeric::low_u32(control[bit]),
                    ))
                });
                self.scatter(active, *destination, &values, ScalarType::B32, 0);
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
                let values =
                    active.each(|bit| numeric::float_unary(*op, *format, source[bit], *ftz));
                self.scatter(active, *destination, &values, format.storage(), 0);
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
                let values = active
                    .each(|bit| numeric::float_binary(*op, *format, a[bit], b[bit], *control));
                self.scatter(active, *destination, &values, ty, 0);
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
                let values =
                    active.each(|bit| numeric::fma(*format, a[bit], b[bit], c[bit], *control));
                self.scatter(active, *destination, &values, ty, 0);
            }
            FloatOperation::Exponential {
                ftz,
                destination,
                source,
            } => {
                let Some(source) = self.gather(active, source, ScalarType::F32) else {
                    return false;
                };
                let values = active.each(|bit| math::exponential(source[bit], *ftz));
                self.scatter(active, *destination, &values, ScalarType::F32, 0);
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
                let values = active.each(|bit| math::evaluate(*op, *ty, source[bit], *control));
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values =
                    active.each(|bit| u128::from(numeric::test_float(*property, *ty, source[bit])));
                self.scatter(active, *destination, &values, ScalarType::Pred, 0);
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
                let values =
                    active.each(|bit| (magnitude[bit] & !sign_bit) | (sign[bit] & sign_bit));
                self.scatter(active, *destination, &values, *ty, 0);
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
                let values = active.each(|bit| numeric::convert(source[bit], *from, *to, *control));
                self.scatter(active, *destination, &values, *to, 0);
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
                let values = active.each(|bit| {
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
                self.scatter(active, *destination, &values, ScalarType::Pred, 0);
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
                let values = active.each(|bit| {
                    if set & (1 << bit) != 0 {
                        a[bit]
                    } else {
                        b[bit]
                    }
                });
                self.scatter(active, *destination, &values, *ty, 0);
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
                    let values =
                        active.each(|bit| (source[bit] >> (index as u32 * width)) & mask(width));
                    self.scatter(active, *destination, &values, *part, 0);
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
                let mut loaded = [[0; WARP_SIZE]; VECTOR_ELEMENTS];
                let mut delivered = 0;
                let actor =
                    |lane| actor_of(&self.lanes, self.device, self.grid, self.threads, lane);
                let read = global.read_lanes(addresses, size, *space, actor, |lane, data| {
                    for (index, values) in loaded[..destinations.len()].iter_mut().enumerate() {
                        values[lane - active.start] =
                            numeric::little_endian(&data[index * bytes..][..bytes]);
                    }

                    delivered += 1;
                });
                // The lanes read before a faulting lane keep their values, as they would one lane at a time.
                let done = Active::new(active.warp, active.start, &active.lanes[..delivered]);
                for (destination, values) in destinations.iter().zip(&loaded) {
                    self.scatter(&done, *destination, values, *ty, 0);
                }

                read.map_err(|(lane, error)| self.fault(active, lane, error))?;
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
        let bases = self.gather_base(active, address, space)?;
        let mut addresses = [(0, 0); WARP_SIZE];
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
