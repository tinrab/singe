pub const STATIC_SHARED_BYTES: u64 = 48 * 1024;

// The most shared memory per block any compute capability allows, rounded down to 16 KiB.
pub const MAX_SHARED_BYTES: u64 = 224 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gpu {
    pub tensor_cores: bool,
    pub multiprocessors: u32,
    pub max_shared_bytes: u64,
}

impl Gpu {
    #[must_use]
    pub fn count(self, per: PerMultiprocessor) -> u64 {
        (per.count * u64::from(self.multiprocessors)).div_ceil(per.multiprocessors.max(1))
    }
}

// The GPU planning assumes when none is named: one multiprocessor of compute capability 8.6.
impl Default for Gpu {
    fn default() -> Self {
        Self {
            tensor_cores: true,
            multiprocessors: 1,
            max_shared_bytes: 96 * 1024,
        }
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
