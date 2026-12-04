use crate::{
    ast::{CompareOp, MulMode, ScalarType, StateSpace},
    emulator::{
        integer,
        ir::{
            Address, AddressBase, BitwiseBinary, ConversionControl, DataOperation, Destination,
            FloatBinary, FloatControl, FloatFormat, FloatOperation, Instruction, IntegerBinary,
            IntegerOperation, MemoryOperation, Operation, Predicate, RegisterLayout,
            ShiftDirection, Source,
        },
        numeric::{self, mask},
    },
};

const WIDEST: u32 = 64;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Operand {
    Register(usize),
    Constant(u64),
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
pub(crate) enum Decoded {
    Integer {
        op: IntegerOp,
        ty: ScalarType,
        destination: usize,
        a: Operand,
        b: Operand,
    },
    MultiplyAdd {
        ty: ScalarType,
        result: ScalarType,
        destination: usize,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Float {
        op: FloatOp,
        format: FloatFormat,
        control: FloatControl,
        destination: usize,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Convert {
        from: ScalarType,
        to: ScalarType,
        control: ConversionControl,
        destination: usize,
        source: Operand,
    },
    Compare {
        op: CompareOp,
        ty: ScalarType,
        ftz: bool,
        destination: usize,
        inverse: Option<usize>,
        a: Operand,
        b: Operand,
    },
    Select {
        ty: ScalarType,
        destination: usize,
        a: Operand,
        b: Operand,
        predicate: usize,
        is_negated: bool,
    },
    Move {
        ty: ScalarType,
        destination: usize,
        source: Operand,
    },
    Load {
        ty: ScalarType,
        space: Option<StateSpace>,
        destination: usize,
        base: usize,
        offset: i64,
    },
}

impl Decoded {
    pub(crate) fn sources(&self) -> [Option<Operand>; 3] {
        match *self {
            Self::Integer { a, b, .. } | Self::Compare { a, b, .. } => [Some(a), Some(b), None],
            Self::MultiplyAdd { a, b, c, .. } | Self::Float { a, b, c, .. } => {
                [Some(a), Some(b), Some(c)]
            }
            Self::Select {
                a, b, predicate, ..
            } => [Some(a), Some(b), Some(Operand::Register(predicate))],
            Self::Convert { source, .. } | Self::Move { source, .. } => [Some(source), None, None],
            Self::Load { base, .. } => [Some(Operand::Register(base)), None, None],
        }
    }
}

pub(crate) fn decode_function(
    registers: &[RegisterLayout],
    instructions: &[Instruction],
) -> Vec<Option<Decoded>> {
    // The decoded forms write one 64-bit word per lane, so a function with wider registers runs undecoded.
    let is_narrow = registers
        .iter()
        .all(|register| register.ty.bit_width() <= WIDEST);
    instructions
        .iter()
        .map(|instruction| {
            is_narrow
                .then(|| decode(registers, &instruction.operation))
                .flatten()
        })
        .collect()
}

fn decode(registers: &[RegisterLayout], operation: &Operation) -> Option<Decoded> {
    let destination = |destination: &Destination, ty: ScalarType| match *destination {
        // A register as wide as the result stores it masked to that width, whatever the types' signs.
        Destination::Register(id) if registers[id.0].ty.bit_width() == ty.bit_width() => Some(id.0),
        _ => None,
    };
    match operation {
        Operation::Integer(operation) => decode_integer(operation, destination),
        Operation::Float(operation) => decode_float(operation, destination),
        Operation::Data(operation) => decode_data(operation, destination),
        Operation::Memory(MemoryOperation::Load {
            ty,
            space,
            destinations,
            address:
                Address {
                    base: AddressBase::Register(base),
                    offset,
                },
        }) if ty.bit_width().is_multiple_of(8) && ty.bit_width() <= WIDEST => {
            match **destinations {
                [target] => Some(Decoded::Load {
                    ty: *ty,
                    space: *space,
                    destination: destination(&target, *ty)?,
                    base: base.0,
                    offset: *offset,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

fn decode_integer(
    operation: &IntegerOperation,
    destination: impl Fn(&Destination, ScalarType) -> Option<usize>,
) -> Option<Decoded> {
    let integer = |op, ty: ScalarType, target: &Destination, a: &Source, b: &Source, b_ty| {
        Some(Decoded::Integer {
            op,
            ty,
            destination: destination(target, ty)?,
            a: operand(a, ty)?,
            b: operand(b, b_ty)?,
        })
    };
    match operation {
        IntegerOperation::Binary {
            op,
            ty,
            saturate: false,
            destination,
            a,
            b,
        } => {
            let op = match op {
                IntegerBinary::Add => IntegerOp::Add,
                IntegerBinary::Sub => IntegerOp::Sub,
                IntegerBinary::Min => IntegerOp::Min,
                IntegerBinary::Max => IntegerOp::Max,
                IntegerBinary::Div | IntegerBinary::Rem => return None,
            };
            integer(op, *ty, destination, a, b, *ty)
        }
        IntegerOperation::Bitwise {
            op,
            ty,
            destination,
            a,
            b,
        } => {
            let op = match op {
                BitwiseBinary::And => IntegerOp::And,
                BitwiseBinary::Or => IntegerOp::Or,
                BitwiseBinary::Xor => IntegerOp::Xor,
            };
            integer(op, *ty, destination, a, b, *ty)
        }
        IntegerOperation::Shift {
            direction,
            ty,
            destination,
            value,
            amount,
        } => {
            let op = match direction {
                ShiftDirection::Left => IntegerOp::ShiftLeft,
                ShiftDirection::Right => IntegerOp::ShiftRight,
            };
            integer(op, *ty, destination, value, amount, ScalarType::U32)
        }
        IntegerOperation::Multiply {
            saturate: false,
            ty,
            mode: mode @ (MulMode::Lo | MulMode::Wide),
            destination: target,
            a,
            b,
            c,
        } => {
            let result = integer::product_type(*ty, *mode);
            Some(Decoded::MultiplyAdd {
                ty: *ty,
                result,
                destination: destination(target, result)?,
                a: operand(a, *ty)?,
                b: operand(b, *ty)?,
                c: c.as_ref()
                    .map_or(Some(Operand::Constant(0)), |c| operand(c, result))?,
            })
        }
        _ => None,
    }
}

fn decode_float(
    operation: &FloatOperation,
    destination: impl Fn(&Destination, ScalarType) -> Option<usize>,
) -> Option<Decoded> {
    let (op, format, control, target, a, b, c) = match operation {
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
        _ => return None,
    };
    let ty = format.storage();
    Some(Decoded::Float {
        op,
        format: *format,
        control: *control,
        destination: destination(target, ty)?,
        a: operand(a, ty)?,
        b: operand(b, ty)?,
        c: c.map_or(Some(Operand::Constant(0)), |c| operand(c, ty))?,
    })
}

fn decode_data(
    operation: &DataOperation,
    destination: impl Fn(&Destination, ScalarType) -> Option<usize>,
) -> Option<Decoded> {
    match operation {
        DataOperation::Move {
            ty,
            destination: target,
            source,
        } => Some(Decoded::Move {
            ty: *ty,
            destination: destination(target, *ty)?,
            source: operand(source, *ty)?,
        }),
        DataOperation::Convert {
            from,
            to,
            control,
            destination: target,
            source,
        } => Some(Decoded::Convert {
            from: *from,
            to: *to,
            control: *control,
            destination: destination(target, *to)?,
            source: operand(source, *from)?,
        }),
        DataOperation::Compare {
            comparison,
            ty,
            ftz,
            destination: target,
            inverse,
            a,
            b,
            combine: None,
        } if *ty != ScalarType::F16x2 => Some(Decoded::Compare {
            op: *comparison,
            ty: *ty,
            ftz: *ftz,
            destination: destination(target, ScalarType::Pred)?,
            inverse: match inverse {
                Some(inverse) => Some(destination(inverse, ScalarType::Pred)?),
                None => None,
            },
            a: operand(a, *ty)?,
            b: operand(b, *ty)?,
        }),
        DataOperation::Select {
            ty,
            destination: target,
            a,
            b,
            predicate: Predicate::Register { register, negated },
        } => Some(Decoded::Select {
            ty: *ty,
            destination: destination(target, *ty)?,
            a: operand(a, *ty)?,
            b: operand(b, *ty)?,
            predicate: register.0,
            is_negated: *negated,
        }),
        _ => None,
    }
}

fn operand(source: &Source, ty: ScalarType) -> Option<Operand> {
    if ty.bit_width() > WIDEST {
        return None;
    }

    match *source {
        Source::Register(id) => Some(Operand::Register(id.0)),
        Source::Immediate(value) => Some(Operand::Constant(numeric::low_u64(
            value & mask(ty.bit_width()),
        ))),
        Source::Special(_) | Source::Address { .. } => None,
    }
}
