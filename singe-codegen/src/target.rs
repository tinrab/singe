pub const STATIC_SHARED_BYTES: u64 = 48 * 1024;

const SHARED_GRANULE: u64 = 16 * 1024;

pub const MAX_SHARED_BYTES: u64 = max_shared_bytes((9, 0));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Target {
    pub tensor_cores: bool,
    pub multiprocessors: u32,
    pub max_shared_bytes: u64,
}

impl Target {
    // A GPU of unknown size plans as one of a single multiprocessor.
    #[must_use]
    pub fn new(capability: (u32, u32), multiprocessors: Option<u32>) -> Self {
        Self {
            tensor_cores: capability >= (8, 0),
            multiprocessors: multiprocessors.unwrap_or(1).max(1),
            max_shared_bytes: max_shared_bytes(capability),
        }
    }

    #[must_use]
    pub fn count(self, per: PerMultiprocessor) -> u64 {
        (per.count * u64::from(self.multiprocessors)).div_ceil(per.multiprocessors.max(1))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerMultiprocessor {
    count: u64,
    multiprocessors: u64,
}

impl PerMultiprocessor {
    #[must_use]
    pub const fn new(count: u64, multiprocessors: u64) -> Self {
        Self {
            count,
            multiprocessors,
        }
    }
}

// From the CUDA programming guide's table of compute capabilities, rounded down to `SHARED_GRANULE`.
const fn max_shared_bytes(capability: (u32, u32)) -> u64 {
    let kib = match capability {
        (7, 0 | 2) => 96,
        (7, 5) => 64,
        (8, 0 | 7) => 163,
        (8, 6 | 9) | (12, _) => 99,
        (9, 0) | (10 | 11, _) => 227,
        (major, _) if major < 7 => 48,
        _ => 99,
    };
    kib * 1024 / SHARED_GRANULE * SHARED_GRANULE
}
