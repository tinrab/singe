use singe::Error as SingeError;
use singe_core::checked_conversions;

checked_conversions!(SingeError {
    to_i64 -> i64,
    to_u64 -> u64,
    to_usize -> usize,
});
