use crate::{
    ast::{CompareOp, MulMode, ScalarType, StateSpace},
    emulator::{
        integer,
        ir::{
            Address, AddressBase, AddressConversion, BitUnary, BitwiseBinary, BooleanOp,
            ConversionControl, DataOperation, Destination, FloatBinary, FloatControl, FloatFormat,
            FloatMath, FloatOperation, FloatProperty, Instruction, IntegerBinary, IntegerOperation,
            MathControl, MemoryOperation, MemoryRef, Operation, Permute, Predicate, RangeMode,
            RegisterLayout, ShiftDirection, Source, StoreOrder, Unary,
        },
        math,
        memory::ACCESS_BYTES,
        numeric::{self, mask},
    },
};

const WIDEST: u32 = 64;

pub(crate) const VECTOR_ELEMENTS: usize = 8;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Operand {
    Register(usize),
    Constant(u64),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Target {
    pub(crate) register: usize,
    kept: u128,
    extension: u32,
}

impl Target {
    fn new(register: usize, ty: ScalarType, declared: ScalarType) -> Self {
        let width = ty.bit_width().min(declared.bit_width());
        let is_extended = ty.is_signed() && declared.bit_width() > width;
        Self {
            register,
            kept: mask(if is_extended {
                declared.bit_width()
            } else {
                width
            }),
            extension: if is_extended { u128::BITS - width } else { 0 },
        }
    }

    pub(crate) fn store(self, value: u128) -> u128 {
        // Most targets take the value as it is, which skips two 128-bit shifts.
        if self.extension == 0 {
            return value & self.kept;
        }

        // A signed value into a wider register is shifted to the top and back, which copies its sign bit into the bits above it.
        ((value << self.extension).cast_signed() >> self.extension).cast_unsigned() & self.kept
    }

    pub(crate) fn store_narrow(self, value: u64) -> u64 {
        // Without registers wider than 64 bits the same store fits 64-bit arithmetic, where the extension shifts by 64 less.
        let kept = numeric::low_u64(self.kept);
        if self.extension == 0 {
            return value & kept;
        }

        let shift = self.extension - u64::BITS;
        ((value << shift).cast_signed() >> shift).cast_unsigned() & kept
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Base {
    Register(usize),
    Object(MemoryRef),
}

impl Base {
    fn register(self) -> Option<Operand> {
        match self {
            Self::Register(id) => Some(Operand::Register(id)),
            Self::Object(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum IntegerOp {
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    ShiftLeft,
    ShiftRight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum FloatOp {
    Binary(FloatBinary),
    Fma,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum LaneOp {
    Move,
    Binary {
        op: IntegerBinary,
        ty: ScalarType,
        saturate: bool,
    },
    Multiply {
        ty: ScalarType,
        mode: MulMode,
        saturate: bool,
    },
    Bitwise(BitwiseBinary),
    Not,
    Shift {
        direction: ShiftDirection,
        ty: ScalarType,
    },
    Unary {
        op: Unary,
        ty: ScalarType,
    },
    BitUnary {
        op: BitUnary,
        ty: ScalarType,
    },
    Extract(ScalarType),
    Insert(ScalarType),
    Lop3(u8),
    Funnel {
        direction: ShiftDirection,
        range: RangeMode,
    },
    Permute(Permute),
    FloatUnary {
        op: Unary,
        format: FloatFormat,
        ftz: bool,
    },
    Exponential {
        ftz: bool,
    },
    Math {
        op: FloatMath,
        ty: ScalarType,
        control: MathControl,
    },
    Test {
        property: FloatProperty,
        ty: ScalarType,
    },
    CopySign(ScalarType),
    Pack(u32),
}

impl LaneOp {
    pub(crate) fn evaluate(self, [a, b, c, d]: [u128; 4]) -> Option<u128> {
        Some(match self {
            Self::Move => a,
            Self::Binary { op, ty, saturate } => {
                let value = integer::binary(op, ty, a, b)?;
                if saturate {
                    integer::saturate_s32(value.cast_signed())
                } else {
                    value
                }
            }
            Self::Multiply { ty, mode, saturate } => integer::multiply(a, b, c, ty, mode, saturate),
            Self::Bitwise(BitwiseBinary::And) => a & b,
            Self::Bitwise(BitwiseBinary::Or) => a | b,
            Self::Bitwise(BitwiseBinary::Xor) => a ^ b,
            Self::Not => !a,
            Self::Shift { direction, ty } => integer::shift(a, b, ty, direction),
            Self::Unary { op, ty } => integer::unary(op, ty, a),
            Self::BitUnary { op, ty } => integer::bit_unary(op, ty, a),
            Self::Extract(ty) => integer::extract(a, numeric::low_u32(b), numeric::low_u32(c), ty),
            Self::Insert(ty) => integer::insert(
                a,
                b,
                numeric::low_u32(c),
                numeric::low_u32(d),
                ty.bit_width(),
            ),
            Self::Lop3(lut) => u128::from(integer::lop3(
                numeric::low_u32(a),
                numeric::low_u32(b),
                numeric::low_u32(c),
                lut,
            )),
            Self::Funnel { direction, range } => u128::from(integer::funnel(
                numeric::low_u32(a),
                numeric::low_u32(b),
                numeric::low_u32(c),
                direction,
                range,
            )),
            Self::Permute(mode) => u128::from(integer::permute(
                mode,
                numeric::low_u32(a),
                numeric::low_u32(b),
                numeric::low_u32(c),
            )),
            Self::FloatUnary { op, format, ftz } => numeric::float_unary(op, format, a, ftz),
            Self::Exponential { ftz } => math::exponential(a, ftz),
            Self::Math { op, ty, control } => math::evaluate(op, ty, a, control),
            Self::Test { property, ty } => u128::from(numeric::test_float(property, ty, a)),
            Self::CopySign(ty) => {
                let sign = 1 << (ty.bit_width() - 1);
                (b & !sign) | (a & sign)
            }
            Self::Pack(width) => [a, b, c, d]
                .into_iter()
                .zip(0..)
                .fold(0, |packed, (part, index)| {
                    packed | part.checked_shl(index * width).unwrap_or(0)
                }),
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Decoded {
    Integer {
        op: IntegerOp,
        ty: ScalarType,
        destination: Target,
        a: Operand,
        b: Operand,
    },
    MultiplyAdd {
        ty: ScalarType,
        result: ScalarType,
        destination: Target,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Float {
        op: FloatOp,
        format: FloatFormat,
        control: FloatControl,
        destination: Target,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Convert {
        from: ScalarType,
        to: ScalarType,
        control: ConversionControl,
        destination: Target,
        source: Operand,
    },
    Compare {
        op: CompareOp,
        ty: ScalarType,
        ftz: bool,
        destination: Target,
        inverse: Option<Target>,
        a: Operand,
        b: Operand,
        combine: Option<(BooleanOp, Operand, bool)>,
    },
    Select {
        destination: Target,
        a: Operand,
        b: Operand,
        predicate: Operand,
        is_negated: bool,
    },
    Move {
        destination: Target,
        source: Operand,
    },
    Lanes {
        op: LaneOp,
        destination: Target,
        sources: [Operand; 4],
        widths: [u32; 4],
    },
    Unpack {
        width: u32,
        part: u32,
        destinations: Box<[Option<Target>]>,
        source: Operand,
    },
    Load {
        ty: ScalarType,
        space: Option<StateSpace>,
        destinations: Box<[Option<Target>]>,
        base: Base,
        offset: i64,
    },
    Store {
        ty: ScalarType,
        space: Option<StateSpace>,
        order: StoreOrder,
        base: Base,
        offset: i64,
        sources: Box<[Operand]>,
    },
    ConvertAddress {
        ty: ScalarType,
        space: StateSpace,
        conversion: AddressConversion,
        destination: Target,
        source: Operand,
    },
}

impl Decoded {
    pub(crate) fn sources(&self, mut visit: impl FnMut(Operand)) {
        match self {
            Self::Integer { a, b, .. } => [*a, *b].into_iter().for_each(visit),
            Self::Compare { a, b, combine, .. } => [*a, *b]
                .into_iter()
                .chain(combine.map(|(_, predicate, _)| predicate))
                .for_each(visit),
            Self::MultiplyAdd { a, b, c, .. } | Self::Float { a, b, c, .. } => {
                [*a, *b, *c].into_iter().for_each(visit);
            }
            Self::Select {
                a, b, predicate, ..
            } => [*a, *b, *predicate].into_iter().for_each(visit),
            Self::Convert { source, .. }
            | Self::Move { source, .. }
            | Self::Unpack { source, .. }
            | Self::ConvertAddress { source, .. } => visit(*source),
            Self::Lanes { sources, .. } => sources.iter().copied().for_each(visit),
            Self::Load { base, .. } => base.register().into_iter().for_each(visit),
            Self::Store { base, sources, .. } => base
                .register()
                .into_iter()
                .chain(sources.iter().copied())
                .for_each(visit),
        }
    }
}

pub(crate) fn decode_function(
    registers: &[RegisterLayout],
    instructions: &[Instruction],
) -> Vec<Option<Decoded>> {
    instructions
        .iter()
        .map(|instruction| decode(registers, &instruction.operation))
        .collect()
}

fn decode(registers: &[RegisterLayout], operation: &Operation) -> Option<Decoded> {
    let target = |destination: &Destination, ty: ScalarType| match *destination {
        Destination::Register(id) => Some(Target::new(id.0, ty, registers[id.0].ty)),
        Destination::Discard => None,
    };
    match operation {
        Operation::Integer(operation) => decode_integer(operation, target),
        Operation::Float(operation) => decode_float(operation, target),
        Operation::Data(operation) => decode_data(operation, target),
        Operation::Memory(operation) => decode_memory(operation, target),
        _ => None,
    }
}

fn lanes(
    op: LaneOp,
    destination: Option<Target>,
    sources: &[(&Source, ScalarType)],
) -> Option<Decoded> {
    let mut operands = [Operand::Constant(0); 4];
    let mut widths = [128; 4];
    for ((slot, width), &(source, ty)) in operands.iter_mut().zip(&mut widths).zip(sources) {
        *slot = operand(source, ty)?;
        *width = ty.bit_width();
    }

    Some(Decoded::Lanes {
        op,
        destination: destination?,
        sources: operands,
        widths,
    })
}

fn decode_integer(
    operation: &IntegerOperation,
    target: impl Fn(&Destination, ScalarType) -> Option<Target>,
) -> Option<Decoded> {
    let integer = |op, ty: ScalarType, destination: &Destination, a, b, b_ty| {
        Some(Decoded::Integer {
            op,
            ty,
            destination: target(destination, ty)?,
            a: operand(a, ty)?,
            b: operand(b, b_ty)?,
        })
    };
    match operation {
        IntegerOperation::Binary {
            op,
            ty,
            saturate,
            destination,
            a,
            b,
        } => {
            let fast = match op {
                IntegerBinary::Add => Some(IntegerOp::Add),
                IntegerBinary::Sub => Some(IntegerOp::Sub),
                IntegerBinary::Min => Some(IntegerOp::Min),
                IntegerBinary::Max => Some(IntegerOp::Max),
                IntegerBinary::Div | IntegerBinary::Rem => None,
            };
            if let Some(fast) = fast
                && !saturate
                && is_narrow(*ty)
            {
                return integer(fast, *ty, destination, a, b, *ty);
            }

            lanes(
                LaneOp::Binary {
                    op: *op,
                    ty: *ty,
                    saturate: *saturate,
                },
                target(destination, *ty),
                &[(a, *ty), (b, *ty)],
            )
        }
        IntegerOperation::Bitwise {
            op,
            ty,
            destination,
            a,
            b,
        } => {
            if is_narrow(*ty) {
                let fast = match op {
                    BitwiseBinary::And => IntegerOp::And,
                    BitwiseBinary::Or => IntegerOp::Or,
                    BitwiseBinary::Xor => IntegerOp::Xor,
                };
                return integer(fast, *ty, destination, a, b, *ty);
            }

            lanes(
                LaneOp::Bitwise(*op),
                target(destination, *ty),
                &[(a, *ty), (b, *ty)],
            )
        }
        IntegerOperation::Shift {
            direction,
            ty,
            destination,
            value,
            amount,
        } => {
            if is_narrow(*ty) {
                let fast = match direction {
                    ShiftDirection::Left => IntegerOp::ShiftLeft,
                    ShiftDirection::Right => IntegerOp::ShiftRight,
                };
                return integer(fast, *ty, destination, value, amount, ScalarType::U32);
            }

            lanes(
                LaneOp::Shift {
                    direction: *direction,
                    ty: *ty,
                },
                target(destination, *ty),
                &[(value, *ty), (amount, ScalarType::U32)],
            )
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
            let result = integer::product_type(*ty, *mode);
            if !saturate && matches!(mode, MulMode::Lo | MulMode::Wide) && is_narrow(result) {
                return Some(Decoded::MultiplyAdd {
                    ty: *ty,
                    result,
                    destination: target(destination, result)?,
                    a: operand(a, *ty)?,
                    b: operand(b, *ty)?,
                    c: c.as_ref()
                        .map_or(Some(Operand::Constant(0)), |c| operand(c, result))?,
                });
            }

            let zero = Source::Immediate(0);
            lanes(
                LaneOp::Multiply {
                    ty: *ty,
                    mode: *mode,
                    saturate: *saturate,
                },
                target(destination, result),
                &[(a, *ty), (b, *ty), (c.as_ref().unwrap_or(&zero), result)],
            )
        }
        IntegerOperation::Not {
            ty,
            destination,
            source,
        } => lanes(LaneOp::Not, target(destination, *ty), &[(source, *ty)]),
        IntegerOperation::Unary {
            op,
            ty,
            destination,
            source,
        } => lanes(
            LaneOp::Unary { op: *op, ty: *ty },
            target(destination, *ty),
            &[(source, *ty)],
        ),
        IntegerOperation::BitUnary {
            op,
            ty,
            destination,
            source,
        } => {
            let result = if matches!(op, BitUnary::Brev | BitUnary::Cnot) {
                *ty
            } else {
                ScalarType::U32
            };
            lanes(
                LaneOp::BitUnary { op: *op, ty: *ty },
                target(destination, result),
                &[(source, *ty)],
            )
        }
        IntegerOperation::Extract {
            ty,
            destination,
            value,
            position,
            length,
        } => lanes(
            LaneOp::Extract(*ty),
            target(destination, *ty),
            &[
                (value, *ty),
                (position, ScalarType::U32),
                (length, ScalarType::U32),
            ],
        ),
        IntegerOperation::Insert {
            ty,
            destination,
            value,
            base,
            position,
            length,
        } => lanes(
            LaneOp::Insert(*ty),
            target(destination, *ty),
            &[
                (value, *ty),
                (base, *ty),
                (position, ScalarType::U32),
                (length, ScalarType::U32),
            ],
        ),
        IntegerOperation::Lop3 {
            destination,
            a,
            b,
            c,
            lut,
            predicate: None,
        } => lanes(
            LaneOp::Lop3(*lut),
            target(destination, ScalarType::B32),
            &[
                (a, ScalarType::B32),
                (b, ScalarType::B32),
                (c, ScalarType::B32),
            ],
        ),
        IntegerOperation::Funnel {
            direction,
            range,
            destination,
            a,
            b,
            amount,
        } => lanes(
            LaneOp::Funnel {
                direction: *direction,
                range: *range,
            },
            target(destination, ScalarType::B32),
            &[
                (a, ScalarType::B32),
                (b, ScalarType::B32),
                (amount, ScalarType::U32),
            ],
        ),
        IntegerOperation::Permute {
            mode,
            destination,
            a,
            b,
            control,
        } => lanes(
            LaneOp::Permute(*mode),
            target(destination, ScalarType::B32),
            &[
                (a, ScalarType::B32),
                (b, ScalarType::B32),
                (control, ScalarType::U32),
            ],
        ),
        _ => None,
    }
}

fn decode_float(
    operation: &FloatOperation,
    target: impl Fn(&Destination, ScalarType) -> Option<Target>,
) -> Option<Decoded> {
    let (op, format, control, destination, a, b, c) = match operation {
        FloatOperation::Binary {
            op,
            format,
            control,
            destination,
            a,
            b,
        } => (
            FloatOp::Binary(*op),
            format,
            control,
            destination,
            a,
            b,
            None,
        ),
        FloatOperation::Fma {
            format,
            control,
            destination,
            a,
            b,
            c,
        } => (FloatOp::Fma, format, control, destination, a, b, Some(c)),
        FloatOperation::Unary {
            op,
            format,
            ftz,
            destination,
            source,
        } => {
            return lanes(
                LaneOp::FloatUnary {
                    op: *op,
                    format: *format,
                    ftz: *ftz,
                },
                target(destination, format.storage()),
                &[(source, format.storage())],
            );
        }
        FloatOperation::Exponential {
            ftz,
            destination,
            source,
        } => {
            return lanes(
                LaneOp::Exponential { ftz: *ftz },
                target(destination, ScalarType::F32),
                &[(source, ScalarType::F32)],
            );
        }
        FloatOperation::Math {
            op,
            ty,
            control,
            destination,
            source,
        } => {
            return lanes(
                LaneOp::Math {
                    op: *op,
                    ty: *ty,
                    control: *control,
                },
                target(destination, *ty),
                &[(source, *ty)],
            );
        }
        FloatOperation::Test {
            property,
            ty,
            destination,
            source,
        } => {
            return lanes(
                LaneOp::Test {
                    property: *property,
                    ty: *ty,
                },
                target(destination, ScalarType::Pred),
                &[(source, *ty)],
            );
        }
        FloatOperation::CopySign {
            ty,
            destination,
            sign,
            magnitude,
        } => {
            return lanes(
                LaneOp::CopySign(*ty),
                target(destination, *ty),
                &[(sign, *ty), (magnitude, *ty)],
            );
        }
        FloatOperation::PackedConvert { .. } => return None,
    };
    let ty = format.storage();
    Some(Decoded::Float {
        op,
        format: *format,
        control: *control,
        destination: target(destination, ty)?,
        a: operand(a, ty)?,
        b: operand(b, ty)?,
        c: c.map_or(Some(Operand::Constant(0)), |c| operand(c, ty))?,
    })
}

fn decode_data(
    operation: &DataOperation,
    target: impl Fn(&Destination, ScalarType) -> Option<Target>,
) -> Option<Decoded> {
    match operation {
        DataOperation::Move {
            ty,
            destination,
            source,
        } => {
            if is_narrow(*ty) {
                return Some(Decoded::Move {
                    destination: target(destination, *ty)?,
                    source: operand(source, *ty)?,
                });
            }

            lanes(LaneOp::Move, target(destination, *ty), &[(source, *ty)])
        }
        DataOperation::Convert {
            from,
            to,
            control,
            destination,
            source,
        } => Some(Decoded::Convert {
            from: *from,
            to: *to,
            control: *control,
            destination: target(destination, *to)?,
            source: operand(source, *from)?,
        }),
        DataOperation::Compare {
            comparison,
            ty,
            ftz,
            destination,
            inverse,
            a,
            b,
            combine,
        } => Some(Decoded::Compare {
            op: *comparison,
            ty: *ty,
            ftz: *ftz,
            destination: target(destination, ScalarType::Pred)?,
            inverse: inverse
                .as_ref()
                .and_then(|inverse| target(inverse, ScalarType::Pred)),
            a: operand(a, *ty)?,
            b: operand(b, *ty)?,
            combine: combine.as_ref().map(|combine| {
                let (predicate, is_negated) = predicate_operand(combine.predicate);
                (combine.op, predicate, is_negated)
            }),
        }),
        DataOperation::Select {
            ty,
            destination,
            a,
            b,
            predicate,
        } if is_narrow(*ty) => {
            let (predicate, is_negated) = predicate_operand(*predicate);
            Some(Decoded::Select {
                destination: target(destination, *ty)?,
                a: operand(a, *ty)?,
                b: operand(b, *ty)?,
                predicate,
                is_negated,
            })
        }
        DataOperation::Pack {
            ty,
            part,
            destination,
            parts,
        } if parts.len() <= 4 => {
            let sources: Vec<_> = parts.iter().map(|source| (source, *part)).collect();
            lanes(
                LaneOp::Pack(part.bit_width()),
                target(destination, *ty),
                &sources,
            )
        }
        DataOperation::Unpack {
            ty,
            part,
            destinations,
            source,
        } => Some(Decoded::Unpack {
            width: ty.bit_width(),
            part: part.bit_width(),
            destinations: destinations
                .iter()
                .map(|destination| target(destination, *part))
                .collect(),
            source: operand(source, *ty)?,
        }),
        _ => None,
    }
}

fn decode_memory(
    operation: &MemoryOperation,
    target: impl Fn(&Destination, ScalarType) -> Option<Target>,
) -> Option<Decoded> {
    let fits_access = |ty: ScalarType, elements: usize| {
        let bytes = (ty.bit_width() / 8) as usize;
        ty.bit_width().is_multiple_of(8)
            && elements <= VECTOR_ELEMENTS
            && bytes * elements <= ACCESS_BYTES
    };
    match operation {
        MemoryOperation::Load {
            ty,
            space,
            destinations,
            address,
        } if fits_access(*ty, destinations.len()) => Some(Decoded::Load {
            ty: *ty,
            space: *space,
            destinations: destinations
                .iter()
                .map(|destination| target(destination, *ty))
                .collect(),
            base: base(*address),
            offset: address.offset,
        }),
        MemoryOperation::Store {
            ty,
            space,
            address,
            sources,
            order,
        } if fits_access(*ty, sources.len()) => Some(Decoded::Store {
            ty: *ty,
            space: *space,
            order: *order,
            base: base(*address),
            offset: address.offset,
            sources: sources
                .iter()
                .map(|source| operand(source, *ty))
                .collect::<Option<_>>()?,
        }),
        MemoryOperation::ConvertAddress {
            ty,
            space,
            conversion,
            destination,
            source,
        } => Some(Decoded::ConvertAddress {
            ty: *ty,
            space: *space,
            conversion: *conversion,
            destination: target(destination, *ty)?,
            source: operand(source, *ty)?,
        }),
        _ => None,
    }
}

fn is_narrow(ty: ScalarType) -> bool {
    ty.bit_width() <= WIDEST
}

fn base(address: Address) -> Base {
    match address.base {
        AddressBase::Register(id) => Base::Register(id.0),
        AddressBase::Object(object) => Base::Object(object),
    }
}

fn predicate_operand(predicate: Predicate) -> (Operand, bool) {
    match predicate {
        Predicate::Register { register, negated } => (Operand::Register(register.0), negated),
        Predicate::Constant(value) => (Operand::Constant(u64::from(value)), false),
    }
}

fn operand(source: &Source, ty: ScalarType) -> Option<Operand> {
    match *source {
        Source::Register(id) => Some(Operand::Register(id.0)),
        Source::Immediate(value) => u64::try_from(value & mask(ty.bit_width()))
            .ok()
            .map(Operand::Constant),
        Source::Special(_) | Source::Address { .. } => None,
    }
}
