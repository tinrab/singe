use singe_core::{checked_arithmetic, checked_conversions};

use crate::error::Error;

checked_conversions!(Error {
    to_usize -> usize,
    to_u32 -> u32,
    to_i16 -> i16,
    to_i32 -> i32,
});

checked_arithmetic!(Error {
    checked_add,
    checked_mul,
});
