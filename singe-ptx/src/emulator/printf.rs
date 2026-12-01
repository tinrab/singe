use crate::emulator::execution_error::ExecutionError;

pub(crate) trait Arguments {
    fn next(&mut self, size: usize) -> Result<u64, ExecutionError>;

    fn string(&mut self, address: u64, limit: Option<usize>) -> Result<Vec<u8>, ExecutionError>;
}

#[derive(Default)]
struct Spec {
    sign: Sign,
    padding: Padding,
    alternate: bool,
    width: usize,
    precision: Option<usize>,
    length: Length,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Sign {
    #[default]
    Negative,
    Space,
    Plus,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Padding {
    #[default]
    Spaces,
    Zeros,
    Left,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Length {
    Char,
    Short,
    #[default]
    Int,
    Long,
}

pub(crate) fn format(
    format: &[u8],
    arguments: &mut impl Arguments,
) -> Result<(Vec<u8>, usize), ExecutionError> {
    let mut out = Vec::with_capacity(format.len());
    let mut count = 0;
    let mut index = 0;
    while index < format.len() {
        let byte = format[index];
        index += 1;
        if byte != b'%' {
            out.push(byte);
            continue;
        }

        let start = index - 1;
        let mut spec = Spec::default();
        while let Some(&flag) = format.get(index) {
            match flag {
                b'-' => spec.padding = Padding::Left,
                b'+' => spec.sign = Sign::Plus,
                b' ' if spec.sign == Sign::Negative => spec.sign = Sign::Space,
                b'#' => spec.alternate = true,
                b'0' if spec.padding == Padding::Spaces => spec.padding = Padding::Zeros,
                b' ' | b'0' => {}
                _ => break,
            }

            index += 1;
        }

        if format.get(index) == Some(&b'*') {
            index += 1;
            count += 1;
            let width = (arguments.next(4)? as u32).cast_signed();
            if width < 0 {
                spec.padding = Padding::Left;
            }

            spec.width = width.unsigned_abs() as usize;
        } else {
            spec.width = digits(format, &mut index);
        }

        if format.get(index) == Some(&b'.') {
            index += 1;
            if format.get(index) == Some(&b'*') {
                index += 1;
                count += 1;
                let precision = (arguments.next(4)? as u32).cast_signed();
                spec.precision = usize::try_from(precision).ok();
            } else {
                spec.precision = Some(digits(format, &mut index));
            }
        }

        loop {
            match format.get(index) {
                Some(b'h') if spec.length == Length::Short => spec.length = Length::Char,
                Some(b'h') => spec.length = Length::Short,
                Some(b'l' | b'j' | b'z' | b't' | b'L') => spec.length = Length::Long,
                _ => break,
            }

            index += 1;
        }

        let Some(&conversion) = format.get(index) else {
            out.extend_from_slice(&format[start..]);
            break;
        };
        index += 1;
        match conversion {
            b'%' => out.push(b'%'),
            b'd' | b'i' => {
                count += 1;
                let value = signed(arguments.next(spec.size())?, spec.length);
                let sign = spec.sign(value < 0);
                let digits = integer_digits(u128::from(value.unsigned_abs()), 10, false, &spec);
                pad(&mut out, &spec, sign, &digits, spec.precision.is_none());
            }
            b'u' | b'o' | b'x' | b'X' => {
                count += 1;
                let value = unsigned(arguments.next(spec.size())?, spec.length);
                let (base, upper) = match conversion {
                    b'u' => (10, false),
                    b'o' => (8, false),
                    b'x' => (16, false),
                    _ => (16, true),
                };
                let mut digits = integer_digits(u128::from(value), base, upper, &spec);
                let prefix = match conversion {
                    b'o' if spec.alternate && !digits.starts_with('0') => {
                        digits.insert(0, '0');
                        ""
                    }
                    b'x' if spec.alternate && value != 0 => "0x",
                    b'X' if spec.alternate && value != 0 => "0X",
                    _ => "",
                };
                pad(&mut out, &spec, prefix, &digits, spec.precision.is_none());
            }
            b'c' => {
                count += 1;
                let value = arguments.next(4)? as u8;
                pad_bytes(&mut out, &spec, &[value]);
            }
            b's' => {
                count += 1;
                let address = arguments.next(8)?;
                let text = if address == 0 {
                    b"(null)".to_vec()
                } else {
                    arguments.string(address, spec.precision)?
                };
                pad_bytes(&mut out, &spec, &text);
            }
            b'p' => {
                count += 1;
                let address = arguments.next(8)?;
                let text = if address == 0 {
                    "(nil)".to_owned()
                } else {
                    format!("0x{address:x}")
                };
                pad_bytes(&mut out, &spec, text.as_bytes());
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                count += 1;
                let value = f64::from_bits(arguments.next(8)?);
                let sign = spec.sign(value.is_sign_negative());
                let upper = conversion.is_ascii_uppercase();
                let body = if value.is_finite() {
                    float(value.abs(), conversion.to_ascii_lowercase(), &spec)
                } else if value.is_nan() {
                    "nan".to_owned()
                } else {
                    "inf".to_owned()
                };
                let body = if upper {
                    body.to_ascii_uppercase()
                } else {
                    body
                };
                pad(&mut out, &spec, sign, &body, value.is_finite());
            }
            b'n' => {
                count += 1;
                arguments.next(8)?;
            }
            _ => out.extend_from_slice(&format[start..index]),
        }
    }
    Ok((out, count))
}

impl Spec {
    fn size(&self) -> usize {
        if self.length == Length::Long { 8 } else { 4 }
    }

    const fn sign(&self, negative: bool) -> &'static str {
        match (negative, self.sign) {
            (true, _) => "-",
            (false, Sign::Plus) => "+",
            (false, Sign::Space) => " ",
            (false, Sign::Negative) => "",
        }
    }
}

fn digits(format: &[u8], index: &mut usize) -> usize {
    let mut value = 0usize;
    while let Some(digit) = format.get(*index).filter(|byte| byte.is_ascii_digit()) {
        value = value
            .saturating_mul(10)
            .saturating_add(usize::from(digit - b'0'));
        *index += 1;
    }
    value
}

const fn signed(bits: u64, length: Length) -> i64 {
    match length {
        Length::Char => bits as i8 as i64,
        Length::Short => bits as i16 as i64,
        Length::Int => bits as i32 as i64,
        Length::Long => bits.cast_signed(),
    }
}

const fn unsigned(bits: u64, length: Length) -> u64 {
    match length {
        Length::Char => bits as u8 as u64,
        Length::Short => bits as u16 as u64,
        Length::Int => bits as u32 as u64,
        Length::Long => bits,
    }
}

fn integer_digits(value: u128, base: u32, upper: bool, spec: &Spec) -> String {
    let mut digits = if value == 0 && spec.precision == Some(0) {
        String::new()
    } else {
        match (base, upper) {
            (8, _) => format!("{value:o}"),
            (16, false) => format!("{value:x}"),
            (16, true) => format!("{value:X}"),
            _ => value.to_string(),
        }
    };
    if let Some(precision) = spec.precision
        && digits.len() < precision
    {
        digits.insert_str(0, &"0".repeat(precision - digits.len()));
    }
    digits
}

fn pad(out: &mut Vec<u8>, spec: &Spec, prefix: &str, body: &str, zero_fill: bool) {
    let fill = spec.width.saturating_sub(prefix.len() + body.len());
    if spec.padding == Padding::Left {
        out.extend_from_slice(prefix.as_bytes());
        out.extend_from_slice(body.as_bytes());
        out.resize(out.len() + fill, b' ');
    } else if zero_fill && spec.padding == Padding::Zeros {
        out.extend_from_slice(prefix.as_bytes());
        out.resize(out.len() + fill, b'0');
        out.extend_from_slice(body.as_bytes());
    } else {
        out.resize(out.len() + fill, b' ');
        out.extend_from_slice(prefix.as_bytes());
        out.extend_from_slice(body.as_bytes());
    }
}

fn pad_bytes(out: &mut Vec<u8>, spec: &Spec, body: &[u8]) {
    let fill = spec.width.saturating_sub(body.len());
    if spec.padding == Padding::Left {
        out.extend_from_slice(body);
        out.resize(out.len() + fill, b' ');
    } else {
        out.resize(out.len() + fill, b' ');
        out.extend_from_slice(body);
    }
}

fn float(value: f64, conversion: u8, spec: &Spec) -> String {
    match conversion {
        b'f' => fixed(value, spec.precision.unwrap_or(6), spec.alternate),
        b'e' => scientific(value, spec.precision.unwrap_or(6), spec.alternate),
        b'g' => {
            let precision = spec.precision.unwrap_or(6).max(1);
            let exponent = decimal_exponent(value, precision);
            let significant = i32::try_from(precision).unwrap_or(i32::MAX);
            let text = if exponent < -4 || exponent >= significant {
                scientific(value, precision - 1, spec.alternate)
            } else {
                let decimals = usize::try_from(significant - 1 - exponent).unwrap_or(0);
                fixed(value, decimals, spec.alternate)
            };
            if spec.alternate {
                text
            } else {
                trim_zeros(&text)
            }
        }
        _ => hexadecimal(value, spec.precision),
    }
}

fn fixed(value: f64, decimals: usize, alternate: bool) -> String {
    let mut text = format!("{value:.decimals$}");
    if alternate && decimals == 0 {
        text.push('.');
    }
    text
}

fn scientific(value: f64, decimals: usize, alternate: bool) -> String {
    let text = format!("{value:.decimals$e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    let point = if alternate && decimals == 0 { "." } else { "" };
    format!("{mantissa}{point}e{sign}{:02}", exponent.unsigned_abs())
}

fn decimal_exponent(value: f64, precision: usize) -> i32 {
    if value == 0.0 {
        return 0;
    }

    let decimals = precision - 1;
    let text = format!("{value:.decimals$e}");
    text.split_once('e')
        .and_then(|(_, exponent)| exponent.parse().ok())
        .unwrap_or(0)
}

fn trim_zeros(text: &str) -> String {
    let (mantissa, exponent) = text
        .find('e')
        .map_or((text, ""), |position| text.split_at(position));
    let mantissa = if mantissa.contains('.') {
        mantissa.trim_end_matches('0').trim_end_matches('.')
    } else {
        mantissa
    };
    format!("{mantissa}{exponent}")
}

fn hexadecimal(value: f64, precision: Option<usize>) -> String {
    if value == 0.0 {
        return match precision {
            Some(digits) if digits > 0 => format!("0x0.{}p+0", "0".repeat(digits)),
            _ => "0x0p+0".to_owned(),
        };
    }

    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let (mut lead, mut fraction, exponent) = if biased == 0 {
        (0u64, bits & ((1 << 52) - 1), -1022)
    } else {
        (1u64, bits & ((1 << 52) - 1), biased - 1023)
    };
    let nibbles = precision
        .filter(|digits| *digits < 13)
        .map_or(13, |digits| {
            let drop = 4 * (13 - digits) as u32;
            let half = 1u64 << (drop - 1);
            let remainder = fraction & ((1 << drop) - 1);
            fraction >>= drop;
            if remainder > half || (remainder == half && fraction & 1 == 1) {
                fraction += 1;
                if fraction >> (4 * digits) != 0 {
                    fraction = 0;
                    lead += 1;
                }
            }
            digits
        });
    let mut hex = if nibbles == 0 {
        String::new()
    } else {
        format!("{fraction:0nibbles$x}")
    };
    if precision.is_none() {
        hex = hex.trim_end_matches('0').to_owned();
    }

    let point = if hex.is_empty() { "" } else { "." };
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("0x{lead}{point}{hex}p{sign}{}", exponent.unsigned_abs())
}
