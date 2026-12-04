use std::{
    alloc::{self, Layout},
    borrow::Cow,
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, HashSet},
    iter, mem,
    ops::{Deref, DerefMut, Index, Range, RangeBounds},
    ptr::NonNull,
    result::Result as StdResult,
    slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    ast::{AddressSize, StateSpace},
    emulator::{
        budget::{Budget, Reservation, allocation},
        execution_error::ExecutionError,
        ir::Scope,
        random::Random,
        runtime::Topology,
    },
};

type Result<T> = StdResult<T, ExecutionError>;

/// Bits below the window tag in a canonical address.
const WINDOW_BITS: u32 = 60;

/// Size of one canonical state-space window.
pub(crate) const WINDOW_BYTES: u64 = 1 << WINDOW_BITS;

/// Bits below the window tag in a compact generic address.
const COMPACT_BITS: u32 = 28;

const COMPACT_WINDOW: u64 = 1 << COMPACT_BITS;

/// Global allocations start after the compact generic windows of the other spaces.
const GLOBAL_WIDE_START: u64 = 5 * COMPACT_WINDOW;

/// First offset handed out in every window, so that null is never a valid address.
const FIRST_OFFSET: u64 = 65536;

/// Reserved virtual ranges start here in the global window, far above any allocation.
const RANGE_START: u64 = 1 << 56;

pub(crate) const CHUNK_BYTES: usize = 65536;

pub(crate) const ACCESS_BYTES: usize = 64;

const RECENT: usize = 8;

const PENDING_STORES: usize = 128;

const PAGE_BYTES: usize = 4096;

/// One canonical address window per addressable state space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Window {
    Global,
    Const,
    Shared,
    Local,
    Param,
}

impl Window {
    pub(crate) fn of(space: StateSpace) -> Self {
        match space {
            StateSpace::Const => Self::Const,
            StateSpace::Shared => Self::Shared,
            StateSpace::Local => Self::Local,
            StateSpace::Param => Self::Param,
            StateSpace::Global | StateSpace::Reg | StateSpace::SReg | StateSpace::Tex => {
                Self::Global
            }
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    fn space_name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Const => "const",
            Self::Shared => "shared",
            Self::Local => "local",
            Self::Param => "param",
        }
    }

    fn tag(self) -> u64 {
        self as u64
    }

    /// Returns the first canonical address of this window.
    pub(crate) fn base(self) -> u64 {
        self.tag() << WINDOW_BITS
    }

    /// Returns the exclusive upper bound of offsets inside this window.
    /// Per-CTA and per-lane spaces stay addressable through 32-bit state-space pointers.
    fn limit(self) -> u64 {
        match self {
            Self::Global | Self::Const => WINDOW_BYTES,
            Self::Shared | Self::Local | Self::Param => 1 << 32,
        }
    }

    /// Returns whether released addresses in this window may be reused after it wraps.
    /// Device-lifetime spaces never reuse addresses.
    fn is_transient(self) -> bool {
        matches!(self, Self::Shared | Self::Local | Self::Param)
    }
}

// Small state-space addresses have one generic representation in both u32 and u64.
// Global allocations skip these windows; large state-space offsets use the wide windows.
pub(crate) fn generic_address(address: u64) -> u64 {
    let tag = address >> WINDOW_BITS;
    let offset = specific(address);
    if (1..=4).contains(&tag) && offset < COMPACT_WINDOW {
        (tag << COMPACT_BITS) | offset
    } else {
        address
    }
}

pub(crate) fn canonical_address(address: u64) -> u64 {
    let tag = address >> COMPACT_BITS;
    if (1..=4).contains(&tag) {
        (tag << WINDOW_BITS) | (address & (COMPACT_WINDOW - 1))
    } else {
        address
    }
}

pub(crate) fn specific(address: u64) -> u64 {
    address & (WINDOW_BYTES - 1)
}

fn is_in_reserved_range(address: u64) -> bool {
    address >= RANGE_START && specific(address) == address
}

fn is_inside(base: u64, len: usize, address: u64, size: usize) -> bool {
    address >= base
        && address - base + size as u64 <= len as u64
        && address.is_multiple_of(size as u64)
}

fn is_shared_by_warp(allocation: &Allocation, address: u64) -> bool {
    // The lanes of one warp share a device and a CTA, so where one lane may access an allocation a device or a CTA owns, every lane may.
    !is_in_reserved_range(address)
        && matches!(
            allocation.owner,
            Owner::Device(_) | Owner::Cta(..) | Owner::Host
        )
}

pub(crate) fn validate_address_size(
    address: u64,
    size: usize,
    address_size: AddressSize,
) -> Result<()> {
    if address_size == AddressSize::Bits32 {
        let end = address
            .checked_add(size.saturating_sub(1) as u64)
            .ok_or_else(|| ExecutionError::Memory("address range overflow".into()))?;
        if u32::try_from(generic_address(address)).is_err()
            || u32::try_from(generic_address(end)).is_err()
        {
            return Err(ExecutionError::Memory(
                "allocation exceeds 32-bit module address range".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Actor {
    pub(crate) device: usize,
    pub(crate) grid: GridId,
    pub(crate) cta: usize,
    pub(crate) lane: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct GridId(u64);

impl GridId {
    pub(crate) fn sequence(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    Device(usize),
    Cta(GridId, usize),
    Lane(GridId, usize),
    Host,
}

impl Owner {
    fn grid(self) -> Option<GridId> {
        match self {
            Self::Device(_) | Self::Host => None,
            Self::Cta(grid, _) | Self::Lane(grid, _) => Some(grid),
        }
    }
}

/// One bit per allocation byte, set once the byte holds a defined value.
#[derive(Debug, Default)]
struct DefinedBytes {
    words: Vec<u64>,
    len: usize,
}

impl DefinedBytes {
    const BITS: usize = u64::BITS as usize;

    fn try_reserve_exact(&mut self, len: usize) -> Result<()> {
        self.words
            .try_reserve_exact(len.div_ceil(Self::BITS))
            .map_err(|_| ExecutionError::MemoryLimit)
    }

    fn get(&self, index: usize) -> bool {
        self.words[index / Self::BITS] & (1 << (index % Self::BITS)) != 0
    }

    fn set(&mut self, index: usize, value: bool) {
        let bit = 1 << (index % Self::BITS);
        let word = &mut self.words[index / Self::BITS];
        if value {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    /// Grows to `len` bytes, marking the new bytes as `value`.
    fn resize(&mut self, len: usize, value: bool) {
        let start = self.len;
        self.words.resize(len.div_ceil(Self::BITS), 0);
        self.len = len;
        if value {
            self.fill(start..len, true);
        }
    }

    fn word_masks(range: Range<usize>) -> impl Iterator<Item = (usize, u64)> {
        let mut index = range.start;
        iter::from_fn(move || {
            if index >= range.end {
                return None;
            }

            let (word, bit) = (index / Self::BITS, index % Self::BITS);
            let count = (Self::BITS - bit).min(range.end - index);
            index += count;
            let bits = if count == Self::BITS {
                u64::MAX
            } else {
                ((1 << count) - 1) << bit
            };
            Some((word, bits))
        })
    }

    fn fill(&mut self, range: Range<usize>, value: bool) {
        for (word, bits) in Self::word_masks(range) {
            if value {
                self.words[word] |= bits;
            } else {
                self.words[word] &= !bits;
            }
        }
    }

    fn all(&self, range: Range<usize>) -> bool {
        Self::word_masks(range).all(|(word, bits)| self.words[word] & bits == bits)
    }

    fn extract(&self, range: Range<usize>) -> Vec<bool> {
        range.into_iter().map(|index| self.get(index)).collect()
    }

    fn assign(&mut self, offset: usize, values: &[bool]) {
        for (index, value) in values.iter().enumerate() {
            self.set(offset + index, *value);
        }
    }
}

pub(crate) struct Allocation {
    bytes: Storage,
    initialized: DefinedBytes,
    writable: bool,
    space: StateSpace,
    owner: Owner,
    charge: usize,
    size: usize,
    /// Physical memory is reachable only through a mapping, never at its own address.
    physical: bool,
}

enum Storage {
    Owned(Vec<u8>),
    Host(HostPages),
}

impl Deref for Storage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // SAFETY: the pages hold `len` zeroed or written bytes while `pages` lives.
            Self::Host(pages) => unsafe { slice::from_raw_parts(pages.start.as_ptr(), pages.len) },
        }
    }
}

impl DerefMut for Storage {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // SAFETY: the pages hold `len` zeroed or written bytes while `pages` lives, and `&mut self` excludes other references to them.
            Self::Host(pages) => unsafe {
                slice::from_raw_parts_mut(pages.start.as_ptr(), pages.len)
            },
        }
    }
}

struct HostPages {
    start: NonNull<u8>,
    len: usize,
    layout: Layout,
}

impl HostPages {
    fn allocate(len: usize) -> Result<Self> {
        let layout = Layout::from_size_align(len.max(1), PAGE_BYTES)
            .map_err(|_| ExecutionError::MemoryLimit)?;
        // SAFETY: the layout has a nonzero size.
        let start = NonNull::new(unsafe { alloc::alloc_zeroed(layout) })
            .ok_or(ExecutionError::MemoryLimit)?;
        Ok(Self { start, len, layout })
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        // SAFETY: `allocate` allocated `start` with `layout`, and the allocation that owned the pages is gone.
        unsafe { alloc::dealloc(self.start.as_ptr(), self.layout) };
    }
}

// SAFETY: only this value reaches the pages from Rust; host code reaches them through their address between the kernels and copies that use them, as a program must on a device without concurrent managed access.
unsafe impl Send for HostPages {}

/// Physical memory mapped into a reserved range, with the devices allowed to access it.
struct Mapping {
    size: u64,
    physical: u64,
    offset: u64,
    access: Vec<bool>,
}

enum RangeKind {
    Reserved(BTreeMap<u64, Mapping>),
    Multicast(u64),
}

struct VirtualRange {
    size: u64,
    kind: RangeKind,
}

/// A multicast object: one address range backed by physical memory bound on each participating device.
struct Multicast {
    size: u64,
    devices: Vec<usize>,
    bindings: Vec<Binding>,
}

/// A device's physical memory bound to `size` bytes of a multicast object, from `start`.
struct Binding {
    device: usize,
    start: u64,
    size: u64,
    physical: u64,
    offset: u64,
}

/// One location a multicast access reaches: an allocation and the offset in it.
pub(crate) struct MulticastTarget {
    pub(crate) base: u64,
    pub(crate) offset: usize,
}

#[derive(Clone, Copy, Default)]
struct Recent {
    start: u64,
    end: u64,
    slot: usize,
}

struct Allocations {
    slots: Vec<Option<Allocation>>,
    free: Vec<usize>,
    index: BTreeMap<u64, usize>,
    recent: [Cell<Recent>; RECENT],
    next_recent: Cell<usize>,
}

impl Allocations {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            index: BTreeMap::new(),
            recent: Default::default(),
            next_recent: Cell::new(0),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn forget_recent(&self, base: u64) {
        // Live allocations never overlap, so only an entry for the allocation at `base` can be stale.
        for recent in &self.recent {
            if recent.get().start == base {
                recent.set(Recent::default());
            }
        }
    }

    fn insert(&mut self, base: u64, allocation: Allocation) {
        self.forget_recent(base);
        if let Some(&slot) = self.index.get(&base) {
            self.slots[slot] = Some(allocation);
            return;
        }

        let slot = if let Some(slot) = self.free.pop() {
            self.slots[slot] = Some(allocation);
            slot
        } else {
            self.slots.push(Some(allocation));
            self.slots.len() - 1
        };
        self.index.insert(base, slot);
    }

    fn remove(&mut self, base: u64) -> Option<Allocation> {
        let slot = self.index.remove(&base)?;
        self.forget_recent(base);
        self.free.push(slot);
        self.slots[slot].take()
    }

    fn slot(&self, base: u64) -> Option<usize> {
        self.recent
            .iter()
            .map(Cell::get)
            .find(|recent| recent.start == base && recent.end > base)
            .map(|recent| recent.slot)
            .or_else(|| self.index.get(&base).copied())
    }

    fn live(&self, slot: usize) -> &Allocation {
        self.slots[slot].as_ref().expect("indexed allocation slot")
    }

    fn get(&self, base: u64) -> Option<&Allocation> {
        self.slot(base).map(|slot| self.live(slot))
    }

    fn get_mut(&mut self, base: u64) -> Option<&mut Allocation> {
        let slot = self.slot(base)?;
        self.slots[slot].as_mut()
    }

    fn contains_key(&self, base: u64) -> bool {
        self.index.contains_key(&base)
    }

    fn range(
        &self,
        range: impl RangeBounds<u64>,
    ) -> impl DoubleEndedIterator<Item = (&u64, &Allocation)> {
        self.index
            .range(range)
            .map(|(base, &slot)| (base, self.live(slot)))
    }

    fn at(&self, address: u64) -> Option<(u64, &Allocation)> {
        // Accesses cluster on a few allocations, such as a CTA's shared tiles, so a handful of recent hits saves most searches of the index.
        let hit = self
            .recent
            .iter()
            .map(Cell::get)
            .find(|recent| recent.start <= address && address < recent.end);
        if let Some(recent) = hit {
            return Some((recent.start, self.live(recent.slot)));
        }

        let (&base, &slot) = self.index.range(..=address).next_back()?;
        let allocation = self.live(slot);
        let end = base.saturating_add(allocation.size as u64);
        if address < end {
            let next = self.next_recent.get();
            self.recent[next].set(Recent {
                start: base,
                end,
                slot,
            });
            self.next_recent.set((next + 1) % RECENT);
        }
        Some((base, allocation))
    }
}

impl Index<&u64> for Allocations {
    type Output = Allocation;

    fn index(&self, base: &u64) -> &Allocation {
        self.get(*base).expect("live allocation")
    }
}

pub(crate) struct Memory {
    allocations: Allocations,
    /// Next free offset of each window.
    windows: [u64; 5],
    used: Vec<usize>,
    limit: usize,
    topology: Topology,
    peers: Vec<bool>,
    faulted: Vec<bool>,
    peer_accesses: RefCell<BTreeSet<(GridId, usize)>>,
    ranges: BTreeMap<u64, VirtualRange>,
    next_range: u64,
    multicasts: BTreeMap<u64, Multicast>,
    next_multicast: u64,
    next_grid: u64,
    grids: BTreeMap<GridId, GridStorage>,
    execution_budget: Arc<Budget>,
    printed: Vec<u8>,
    pending: Option<PendingStores>,
}

struct PendingStores {
    random: Random,
    stores: BTreeMap<u64, Vec<PendingStore>>,
    count: usize,
}

struct PendingStore {
    offset: usize,
    bytes: Vec<u8>,
    writer: Actor,
    is_cta_visible: bool,
}

impl PendingStore {
    fn overlaps(&self, range: &Range<usize>) -> bool {
        self.offset < range.end && range.start < self.offset + self.bytes.len()
    }

    fn is_visible_to(&self, reader: Actor) -> bool {
        self.writer == reader
            || (self.is_cta_visible
                && self.writer.device == reader.device
                && self.writer.grid == reader.grid
                && self.writer.cta == reader.cta)
    }
}

#[derive(Default)]
struct GridStorage {
    charge: usize,
    allocation_credit: usize,
    allocations: HashSet<u64>,
}

impl Memory {
    pub(crate) fn new(limit: usize, topology: Topology, execution_budget: Arc<Budget>) -> Self {
        let devices = topology.device_count();
        Self {
            allocations: Allocations::new(),
            windows: [FIRST_OFFSET; 5],
            used: vec![0; devices],
            limit,
            topology,
            peers: vec![false; devices * devices],
            faulted: vec![false; devices],
            peer_accesses: RefCell::default(),
            ranges: BTreeMap::new(),
            next_range: RANGE_START,
            multicasts: BTreeMap::new(),
            next_multicast: 1,
            next_grid: 0,
            grids: BTreeMap::new(),
            execution_budget,
            printed: Vec::new(),
            pending: None,
        }
    }

    pub(crate) fn fault(&mut self, device: usize) {
        if let Some(faulted) = self.faulted.get_mut(device) {
            *faulted = true;
        }
    }

    pub(crate) fn hold_weak_stores(&mut self, seed: u64) {
        self.pending = Some(PendingStores {
            random: Random::derive(seed, u64::MAX),
            stores: BTreeMap::new(),
            count: 0,
        });
    }

    fn has_pending(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|pending| pending.count > 0)
    }

    pub(crate) fn write_weak(
        &mut self,
        address: u64,
        bytes: &[u8],
        alignment: usize,
        space: Option<StateSpace>,
        writer: Actor,
    ) -> Result<()> {
        let (base, offset) = self.locate(address, bytes.len(), alignment, space, Some(writer))?;
        let allocation = &self.allocations[&base];
        let is_held = self.pending.is_some()
            && matches!(allocation.space, StateSpace::Global | StateSpace::Shared);
        if !is_held {
            return self.write(address, bytes, alignment, space, Some(writer));
        }

        if !allocation.writable {
            return Err(ExecutionError::Memory("read-only storage".into()));
        }

        if let Some(pending) = self.pending.as_mut() {
            pending.stores.entry(base).or_default().push(PendingStore {
                offset,
                bytes: bytes.to_vec(),
                writer,
                is_cta_visible: false,
            });
            pending.count += 1;
            if pending.count > PENDING_STORES {
                self.drain_random();
            }
        }
        Ok(())
    }

    pub(crate) fn read_as(
        &self,
        address: u64,
        size: usize,
        alignment: usize,
        space: Option<StateSpace>,
        reader: Actor,
    ) -> Result<Cow<'_, [u8]>> {
        let Some(pending) = self.pending.as_ref().filter(|pending| pending.count > 0) else {
            return self
                .read(address, size, alignment, space, Some(reader))
                .map(Cow::Borrowed);
        };
        let (base, offset) = self.locate(address, size, alignment, space, Some(reader))?;
        let range = offset..offset + size;
        let visible = pending
            .stores
            .get(&base)
            .into_iter()
            .flatten()
            .filter(|store| store.overlaps(&range) && store.is_visible_to(reader))
            .collect::<Vec<_>>();
        if visible.is_empty() {
            return self
                .read(address, size, alignment, space, Some(reader))
                .map(Cow::Borrowed);
        }

        let allocation = &self.allocations[&base];
        let mut bytes = allocation.bytes[offset..offset + size].to_vec();
        let mut defined = vec![false; size];
        for store in visible {
            let start = store.offset.max(offset);
            let end = (store.offset + store.bytes.len()).min(offset + size);
            bytes[start - offset..end - offset]
                .copy_from_slice(&store.bytes[start - store.offset..end - store.offset]);
            defined[start - offset..end - offset].fill(true);
        }

        let is_defined = defined
            .iter()
            .enumerate()
            .all(|(index, defined)| *defined || allocation.initialized.get(offset + index));
        if !is_defined {
            return Err(ExecutionError::Indeterminate("memory bytes".into()));
        }
        Ok(Cow::Owned(bytes))
    }

    pub(crate) fn read_lanes(
        &self,
        addresses: &[(usize, u64)],
        size: usize,
        space: Option<StateSpace>,
        actor: impl Fn(usize) -> Actor,
        mut deliver: impl FnMut(usize, &[u8]),
    ) -> StdResult<(), (usize, ExecutionError)> {
        if self.has_pending() {
            for &(key, address) in addresses {
                let bytes = self
                    .read_as(address, size, size, space, actor(key))
                    .map_err(|error| (key, error))?;
                deliver(key, &bytes);
            }
            return Ok(());
        }

        let mut shared: Option<(u64, &Allocation)> = None;
        for &(key, address) in addresses {
            let hit = shared.filter(|(base, allocation)| {
                is_inside(*base, allocation.bytes.len(), address, size)
            });
            let (allocation, offset) = if let Some((base, allocation)) = hit {
                (allocation, (address - base) as usize)
            } else {
                let (base, offset) = self
                    .locate(address, size, size, space, Some(actor(key)))
                    .map_err(|error| (key, error))?;
                let allocation = &self.allocations[&base];
                if is_shared_by_warp(allocation, address) {
                    shared = Some((base, allocation));
                }

                (allocation, offset)
            };
            if !allocation.initialized.all(offset..offset + size) {
                return Err((key, ExecutionError::Indeterminate("memory bytes".into())));
            }

            deliver(key, &allocation.bytes[offset..offset + size]);
        }
        Ok(())
    }

    pub(crate) fn warp_span(
        &self,
        addresses: &[(usize, u64)],
        size: usize,
        space: Option<StateSpace>,
        actor: impl Fn(usize) -> Actor,
    ) -> Option<(u64, &[u8])> {
        // A converged warp usually reads defined bytes of one allocation every lane may access, so one lookup and one defined check cover it; anything else returns `None` and goes lane by lane.
        if self.has_pending() {
            return None;
        }

        let &(lane, first) = addresses.first()?;
        let (mut low, mut high) = (first, first);
        for &(_, address) in addresses {
            if !address.is_multiple_of(size as u64) {
                return None;
            }

            low = low.min(address);
            high = high.max(address);
        }

        let (base, _) = self
            .locate(first, size, size, space, Some(actor(lane)))
            .ok()?;
        let allocation = &self.allocations[&base];
        let end = (high - base).checked_add(size as u64)?;
        let is_covered = low >= base
            && end <= allocation.bytes.len() as u64
            && is_shared_by_warp(allocation, low)
            && is_shared_by_warp(allocation, high)
            && allocation
                .initialized
                .all((low - base) as usize..end as usize);
        is_covered.then_some((base, &*allocation.bytes))
    }

    pub(crate) fn is_weakly_ordered(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn write_lanes(
        &mut self,
        addresses: &[(usize, u64)],
        size: usize,
        space: Option<StateSpace>,
        actor: impl Fn(usize) -> Actor,
        mut fill: impl FnMut(usize, &mut [u8]),
    ) -> StdResult<(), (usize, ExecutionError)> {
        let mut buffer = [0; ACCESS_BYTES];
        if self.has_pending() {
            for &(key, address) in addresses {
                let data = &mut buffer[..size];
                fill(key, data);
                self.write(address, data, size, space, Some(actor(key)))
                    .map_err(|error| (key, error))?;
            }
            return Ok(());
        }

        let mut shared: Option<(u64, usize)> = None;
        for &(key, address) in addresses {
            let hit = shared.filter(|&(base, len)| is_inside(base, len, address, size));
            let (base, offset) = if let Some((base, _)) = hit {
                (base, (address - base) as usize)
            } else {
                let (base, offset) = self
                    .locate(address, size, size, space, Some(actor(key)))
                    .map_err(|error| (key, error))?;
                let allocation = &self.allocations[&base];
                if !allocation.writable {
                    return Err((key, ExecutionError::Memory("read-only storage".into())));
                }

                if is_shared_by_warp(allocation, address) {
                    shared = Some((base, allocation.bytes.len()));
                }

                (base, offset)
            };
            let data = &mut buffer[..size];
            fill(key, data);
            let allocation = self
                .allocations
                .get_mut(base)
                .expect("located allocation is live");
            allocation.bytes[offset..offset + size].copy_from_slice(data);
            allocation.initialized.fill(offset..offset + size, true);
        }
        Ok(())
    }

    pub(crate) fn publish(&mut self, writer: Actor, scope: Scope) {
        if !self.has_pending() {
            return;
        }

        if scope == Scope::Cta {
            let stores = self
                .pending
                .iter_mut()
                .flat_map(|pending| pending.stores.values_mut());
            for store in stores.flatten().filter(|store| store.writer == writer) {
                store.is_cta_visible = true;
            }
        } else {
            self.drain_where(|_, store| store.writer == writer);
        }
    }

    pub(crate) fn publish_grid(&mut self, grid: GridId) {
        if self.has_pending() {
            self.drain_where(|_, store| store.writer.grid == grid);
        }
    }

    pub(crate) fn drain_some(&mut self) {
        if self
            .pending
            .as_mut()
            .is_some_and(|pending| pending.count > 0 && pending.random.below(32) == 0)
        {
            self.drain_random();
        }
    }

    fn drain_random(&mut self) {
        let Some(pending) = self.pending.as_mut().filter(|pending| pending.count > 0) else {
            return;
        };
        let mut index = pending.random.below(pending.count);
        let mut chosen = None;
        for (&base, stores) in &pending.stores {
            if index < stores.len() {
                chosen = Some((base, index));
                break;
            }

            index -= stores.len();
        }

        if let Some((base, index)) = chosen {
            self.drain(base, index);
        }
    }

    fn drain_where(&mut self, mut is_drained: impl FnMut(u64, &PendingStore) -> bool) {
        loop {
            let next = self.pending.as_ref().and_then(|pending| {
                pending.stores.iter().find_map(|(&base, stores)| {
                    stores
                        .iter()
                        .position(|store| is_drained(base, store))
                        .map(|index| (base, index))
                })
            });
            let Some((base, index)) = next else {
                return;
            };
            self.drain(base, index);
        }
    }

    fn drain(&mut self, base: u64, index: usize) {
        let Some(stores) = self
            .pending
            .as_mut()
            .and_then(|pending| pending.stores.get_mut(&base))
        else {
            return;
        };
        // Older stores that overlap reach memory first, so each byte takes its stores in program order.
        let mut range = stores[index].offset..stores[index].offset + stores[index].bytes.len();
        let mut chosen = vec![index];
        for earlier in (0..index).rev() {
            if stores[earlier].overlaps(&range) {
                range.start = range.start.min(stores[earlier].offset);
                range.end = range
                    .end
                    .max(stores[earlier].offset + stores[earlier].bytes.len());
                chosen.push(earlier);
            }
        }

        let mut drained = chosen
            .into_iter()
            .map(|index| stores.remove(index))
            .collect::<Vec<_>>();
        drained.reverse();
        let is_emptied = stores.is_empty();
        if let Some(pending) = self.pending.as_mut() {
            pending.count -= drained.len();
            if is_emptied {
                pending.stores.remove(&base);
            }
        }

        if let Some(allocation) = self.allocations.get_mut(base) {
            for store in drained {
                let range = store.offset..store.offset + store.bytes.len();
                allocation.bytes[range.clone()].copy_from_slice(&store.bytes);
                allocation.initialized.fill(range, true);
            }
        }
    }

    fn forget_pending(&mut self, base: u64) {
        if let Some(pending) = self.pending.as_mut()
            && let Some(stores) = pending.stores.remove(&base)
        {
            pending.count -= stores.len();
        }
    }

    fn refuse_faulted_peer(&self, owner: usize, actor: Option<Actor>) -> Result<()> {
        if let Some(actor) = actor
            && owner != actor.device
        {
            self.peer_accesses.borrow_mut().insert((actor.grid, owner));
        }

        match actor {
            Some(actor)
                if owner != actor.device && self.faulted.get(owner).copied().unwrap_or(false) =>
            {
                Err(ExecutionError::PeerFaulted { device: owner })
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn faulted_peer(&self, grid: GridId) -> Option<usize> {
        if !self.faulted.contains(&true) {
            return None;
        }

        self.peer_accesses
            .borrow()
            .range((grid, 0)..=(grid, usize::MAX))
            .map(|&(_, device)| device)
            .find(|&device| self.faulted[device])
    }

    pub(crate) fn print(&mut self, text: &[u8]) {
        self.printed.extend_from_slice(text);
    }

    pub(crate) fn take_printed(&mut self) -> Vec<u8> {
        mem::take(&mut self.printed)
    }

    pub(crate) fn begin_grid(&mut self) -> Result<GridId> {
        let id = GridId(self.next_grid);
        self.next_grid = self
            .next_grid
            .checked_add(1)
            .ok_or(ExecutionError::ExecutionStateLimit)?;
        self.grids.insert(id, GridStorage::default());
        if let Err(error) = self.reserve_execution(id, allocation::<(GridId, GridStorage)>()) {
            self.grids.remove(&id);
            return Err(error);
        }
        Ok(id)
    }

    pub(crate) fn has_grids(&self) -> bool {
        !self.grids.is_empty()
    }

    pub(crate) fn can_reserve_grid(&self, charge: usize) -> bool {
        charge
            .checked_add(allocation::<(GridId, GridStorage)>())
            .is_some_and(|charge| charge <= self.execution_budget.available())
    }

    pub(crate) fn reserve_execution(&mut self, grid: GridId, charge: usize) -> Result<()> {
        let current = self
            .grids
            .get_mut(&grid)
            .ok_or_else(|| ExecutionError::Memory("retired grid".into()))?;
        current.charge += self.execution_budget.reserve(charge)?.commit();
        Ok(())
    }

    /// Precharges all initial allocations before construction can yield to another grid.
    pub(crate) fn reserve_grid_allocations(&mut self, grid: GridId, charge: usize) -> Result<()> {
        self.reserve_execution(grid, charge)?;
        if let Some(storage) = self.grids.get_mut(&grid) {
            storage.allocation_credit += charge;
        }
        Ok(())
    }

    pub(crate) fn release_execution(&mut self, grid: GridId, charge: usize) {
        if let Some(current) = self.grids.get_mut(&grid) {
            current.charge -= charge;
            self.execution_budget.release(charge);
        }
    }

    /// Moves a grid charge to a retained result without releasing or reserving bytes.
    pub(crate) fn retain_execution(&mut self, grid: GridId, charge: usize) -> Reservation {
        let storage = self.grids.get_mut(&grid).expect("live execution grid");
        assert!(charge <= storage.charge);
        storage.charge -= charge;
        Reservation::from_charged(Arc::clone(&self.execution_budget), charge)
    }

    pub(crate) fn release_grid(&mut self, grid: GridId) {
        self.publish_grid(grid);
        self.peer_accesses
            .get_mut()
            .retain(|&(accessor, _)| accessor != grid);
        if let Some(storage) = self.grids.remove(&grid) {
            for address in storage.allocations {
                self.forget_pending(address);
                let allocation = self
                    .allocations
                    .remove(address)
                    .expect("indexed grid allocation");
                debug_assert_eq!(allocation.owner.grid(), Some(grid));
            }

            self.execution_budget.release(storage.charge);
        }
    }

    pub(crate) fn charge(size: usize) -> Option<usize> {
        // Bytes plus one definedness bit per byte, rounded up to whole words.
        size.checked_add(size.div_ceil(64) * 8)?
            .checked_add(allocation::<Allocation>())
    }

    pub(crate) fn allocate(
        &mut self,
        size: usize,
        alignment: u32,
        space: StateSpace,
        owner: Owner,
        initialized: bool,
        cancellation: &AtomicBool,
    ) -> Result<u64> {
        if cancellation.load(Ordering::Acquire) {
            return Err(ExecutionError::Cancelled);
        }

        let address = self.reserve(size, alignment, space, owner)?;
        loop {
            if cancellation.load(Ordering::Acquire) {
                self.release(address);
                return Err(ExecutionError::Cancelled);
            }
            if self.initialize_chunk(address, initialized)? {
                return Ok(address);
            }
        }
    }

    /// Chooses a window offset at or after `start` for a new allocation.
    fn place(window: Window, start: u64, size: usize, alignment: u32) -> Option<(u64, u64)> {
        let mask = u64::from(alignment) - 1;
        let align = |offset: u64| offset.checked_add(mask).map(|value| value & !mask);
        let size = (size as u64).max(1);
        let mut offset = align(start)?;
        // Keep pointer arithmetic, including the end pointer, in one generic representation.
        if offset < COMPACT_WINDOW
            && offset
                .checked_add(size)
                .is_none_or(|end| end >= COMPACT_WINDOW)
        {
            offset = align(if window == Window::Global {
                GLOBAL_WIDE_START
            } else {
                COMPACT_WINDOW
            })?;
        } else if window == Window::Global && offset < GLOBAL_WIDE_START {
            offset = align(GLOBAL_WIDE_START)?;
        }

        let end = offset
            .checked_add(size)
            .filter(|end| *end < window.limit())?;
        Some((offset, end))
    }

    /// Chooses the next free range in a window, scanning upward from the cursor.
    ///
    /// Addresses are not reused until the cursor reaches the end of a transient window, so stale pointers from earlier launches fault.
    /// The scan then wraps once, skipping live allocations.
    /// Device-lifetime windows never wrap.
    fn next_range(&self, window: Window, size: usize, alignment: u32) -> Result<(u64, u64)> {
        let starts = [self.windows[window.index()], FIRST_OFFSET];
        let passes = if window.is_transient() { 2 } else { 1 };
        for mut start in starts.into_iter().take(passes) {
            while let Some((offset, end)) = Self::place(window, start, size, alignment) {
                let base = window.base();
                let conflict = self
                    .allocations
                    .range(base..base + end)
                    .next_back()
                    .map(|(&address, allocation)| address - base + (allocation.size as u64).max(1))
                    .filter(|&conflict_end| conflict_end > offset);
                match conflict {
                    Some(conflict_end) => start = conflict_end,
                    None => return Ok((offset, end)),
                }
            }
        }
        Err(ExecutionError::AddressSpaceExhausted(window.space_name()))
    }

    /// Reserves an allocation of `size` bytes in `space` and returns its address.
    ///
    /// The allocation stays pending, and every access to it faults, until [`initialize_chunk`](Self::initialize_chunk) reports it ready.
    pub(crate) fn reserve(
        &mut self,
        size: usize,
        alignment: u32,
        space: StateSpace,
        owner: Owner,
    ) -> Result<u64> {
        let charge = Self::charge(size).ok_or(ExecutionError::MemoryLimit)?;
        let reservation = match owner {
            Owner::Device(device) => {
                self.used
                    .get(device)
                    .ok_or_else(|| ExecutionError::Memory(format!("no device {device}")))?
                    .checked_add(charge)
                    .filter(|value| *value <= self.limit)
                    .ok_or(ExecutionError::MemoryLimit)?;
                None
            }
            Owner::Host => None,
            Owner::Cta(grid, _) | Owner::Lane(grid, _) => {
                let storage = self
                    .grids
                    .get(&grid)
                    .ok_or_else(|| ExecutionError::Memory("retired grid".into()))?;
                if storage.allocation_credit >= charge {
                    None
                } else {
                    Some(self.execution_budget.reserve(charge)?)
                }
            }
        };
        let window = Window::of(space);
        let (offset, end) = self.next_range(window, size, alignment)?;
        let address = window.base() + offset;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| ExecutionError::MemoryLimit)?;
        let mut initialized = DefinedBytes::default();
        initialized.try_reserve_exact(size)?;
        if let Some(grid) = owner.grid() {
            let current = self
                .grids
                .get_mut(&grid)
                .ok_or_else(|| ExecutionError::Memory("retired grid".into()))?;
            current
                .allocations
                .try_reserve(1)
                .map_err(|_| ExecutionError::ExecutionStateLimit)?;
            if let Some(reservation) = reservation {
                current.charge += reservation.commit();
            } else {
                current.allocation_credit -= charge;
            }

            current.allocations.insert(address);
        } else if let Owner::Device(device) = owner {
            self.used[device] += charge;
        }

        self.allocations.insert(
            address,
            Allocation {
                bytes: Storage::Owned(bytes),
                initialized,
                writable: space != StateSpace::Const,
                space,
                owner,
                charge,
                size,
                physical: false,
            },
        );
        self.windows[window.index()] = end;
        Ok(address)
    }

    /// Initializes at most one scheduler chunk and reports whether storage is ready.
    pub(crate) fn initialize_chunk(&mut self, address: u64, initialized: bool) -> Result<bool> {
        let allocation = self
            .allocations
            .get_mut(address)
            .ok_or_else(|| ExecutionError::Memory("missing allocation reservation".into()))?;
        let end = allocation
            .bytes
            .len()
            .saturating_add(CHUNK_BYTES)
            .min(allocation.size);
        if let Storage::Owned(bytes) = &mut allocation.bytes {
            bytes.resize(end, 0);
        }

        allocation.initialized.resize(end, initialized);
        Ok(end == allocation.size)
    }

    pub(crate) fn protect(&mut self, address: u64) {
        if let Some(allocation) = self.allocations.get_mut(address) {
            allocation.writable = false;
        }
    }

    pub(crate) fn release(&mut self, address: u64) {
        let Some(allocation) = self.allocations.remove(address) else {
            return;
        };
        self.forget_pending(address);
        if let Some(grid) = allocation.owner.grid() {
            self.grids
                .get_mut(&grid)
                .expect("live allocation grid")
                .allocations
                .remove(&address);
            self.release_execution(grid, allocation.charge);
        } else if let Owner::Device(device) = allocation.owner {
            self.used[device] -= allocation.charge;
        }
    }

    pub(crate) fn recycle(&mut self, address: u64) -> usize {
        let Some(allocation) = self.allocations.remove(address) else {
            return 0;
        };
        self.forget_pending(address);
        if let Some(grid) = allocation.owner.grid() {
            let storage = self.grids.get_mut(&grid).expect("live allocation grid");
            storage.allocations.remove(&address);
            storage.allocation_credit += allocation.charge;
        }
        allocation.size
    }

    fn locate(
        &self,
        address: u64,
        size: usize,
        alignment: usize,
        space: Option<StateSpace>,
        actor: Option<Actor>,
    ) -> Result<(u64, usize)> {
        if !address.is_multiple_of(alignment as u64) {
            return Err(ExecutionError::Memory("misaligned address".into()));
        }

        if is_in_reserved_range(address) {
            return self.locate_mapped(address, size, space, actor);
        }

        let (base, allocation) = self
            .allocations
            .at(address)
            .ok_or_else(|| ExecutionError::Memory("unmapped address".into()))?;
        let offset = usize::try_from(address - base)
            .map_err(|_| ExecutionError::Memory("address overflow".into()))?;
        if allocation.bytes.len() != allocation.size {
            return Err(ExecutionError::Memory("allocation is initializing".into()));
        }

        if offset
            .checked_add(size)
            .is_none_or(|end| end > allocation.bytes.len())
        {
            return Err(ExecutionError::Memory(
                "allocation bounds exceeded or stale address".into(),
            ));
        }

        if space.is_some_and(|s| s != allocation.space) {
            return Err(ExecutionError::Memory("wrong address space".into()));
        }

        if allocation.physical {
            return Err(ExecutionError::Memory(
                "physical memory is reachable only through a mapping".into(),
            ));
        }

        if let Some(actor) = actor {
            let visible = match allocation.owner {
                Owner::Device(owner) => {
                    self.refuse_faulted_peer(owner, Some(actor))?;
                    if owner != actor.device && !self.has_peer_access(actor.device, owner) {
                        return Err(ExecutionError::Memory(format!(
                            "device {} cannot access memory of device {owner} without peer access",
                            actor.device
                        )));
                    }
                    true
                }
                Owner::Cta(grid, id) => grid == actor.grid && id == actor.cta,
                Owner::Lane(grid, id) => grid == actor.grid && id == actor.lane,
                Owner::Host => true,
            };
            if !visible {
                return Err(ExecutionError::Memory(
                    "storage belongs to another lane or CTA".into(),
                ));
            }
        }
        Ok((base, offset))
    }

    fn has_peer_access(&self, accessor: usize, owner: usize) -> bool {
        let devices = self.topology.device_count();
        accessor < devices && owner < devices && self.peers[accessor * devices + owner]
    }

    /// Lets kernels on `accessor` access memory allocated on `owner`.
    pub(crate) fn enable_peer_access(&mut self, accessor: usize, owner: usize) -> Result<()> {
        if !self.topology.are_peers(accessor, owner) {
            return Err(ExecutionError::Memory(format!(
                "devices {accessor} and {owner} are not peers in one node"
            )));
        }

        let devices = self.topology.device_count();
        self.peers[accessor * devices + owner] = true;
        Ok(())
    }

    /// Stops kernels on `accessor` from accessing memory allocated on `owner`.
    pub(crate) fn disable_peer_access(&mut self, accessor: usize, owner: usize) {
        if self.topology.are_peers(accessor, owner) {
            let devices = self.topology.device_count();
            self.peers[accessor * devices + owner] = false;
        }
    }

    /// Returns whether a mapping or multicast binding still refers to the physical memory at `physical`.
    pub(crate) fn is_mapped(&self, physical: u64) -> bool {
        self.ranges.values().any(|range| match &range.kind {
            RangeKind::Reserved(mappings) => mappings
                .values()
                .any(|mapping| mapping.physical == physical),
            RangeKind::Multicast(_) => false,
        }) || self.multicasts.values().any(|object| {
            object
                .bindings
                .iter()
                .any(|binding| binding.physical == physical)
        })
    }

    /// Returns whether `device` may access the mapping that contains `address`.
    pub(crate) fn has_access(&self, address: u64, device: usize) -> Result<bool> {
        let (start, range) = self
            .range_at(address)
            .ok_or_else(|| ExecutionError::Memory("address is not in a reserved range".into()))?;
        let RangeKind::Reserved(mappings) = &range.kind else {
            return Ok(true);
        };
        let (_, mapping) = Self::mapping_at(mappings, address - start)
            .ok_or_else(|| ExecutionError::Memory("nothing is mapped at this address".into()))?;
        Ok(mapping.access.get(device).copied().unwrap_or(false))
    }

    fn range_at(&self, address: u64) -> Option<(u64, &VirtualRange)> {
        self.ranges
            .range(..=address)
            .next_back()
            .filter(|(start, range)| address - **start < range.size)
            .map(|(&start, range)| (start, range))
    }

    fn mapping_at(mappings: &BTreeMap<u64, Mapping>, offset: u64) -> Option<(u64, &Mapping)> {
        mappings
            .range(..=offset)
            .next_back()
            .filter(|(start, mapping)| offset - **start < mapping.size)
            .map(|(&start, mapping)| (start, mapping))
    }

    /// Returns whether an allocation starts exactly at `address`.
    pub(crate) fn is_allocation_start(&self, address: u64) -> bool {
        self.allocations.contains_key(address)
    }

    /// Returns the device that owns the device allocation containing `address`, if any.
    pub(crate) fn device_of(&self, address: u64) -> Option<usize> {
        let (base, allocation) = self.allocations.at(address)?;
        if address - base >= (allocation.size as u64).max(1) {
            return None;
        }
        match allocation.owner {
            Owner::Device(device) => Some(device),
            Owner::Cta(..) | Owner::Lane(..) | Owner::Host => None,
        }
    }

    /// Allocates zeroed device storage on `device`, or physical memory for mappings when `physical` is set.
    pub(crate) fn allocate_device(
        &mut self,
        device: usize,
        size: usize,
        alignment: u32,
        physical: bool,
    ) -> Result<u64> {
        let address = self.reserve(size, alignment, StateSpace::Global, Owner::Device(device))?;
        while !self.initialize_chunk(address, true)? {}
        if let Some(allocation) = self.allocations.get_mut(address) {
            allocation.physical = physical;
        }
        Ok(address)
    }

    pub(crate) fn allocate_host(&mut self, size: usize) -> Result<u64> {
        let pages = HostPages::allocate(size)?;
        let address = pages.start.as_ptr().expose_provenance() as u64;
        let end = address + (size as u64).max(1);
        let overlaps = self
            .allocations
            .range(..end)
            .next_back()
            .is_some_and(|(&base, allocation)| base + (allocation.size as u64).max(1) > address);
        if address < GLOBAL_WIDE_START || end > RANGE_START || overlaps {
            return Err(ExecutionError::Memory(format!(
                "host memory at {address:#x} lies where kernel addresses do"
            )));
        }

        let mut initialized = DefinedBytes::default();
        initialized.try_reserve_exact(size)?;
        initialized.resize(size, true);
        self.allocations.insert(
            address,
            Allocation {
                bytes: Storage::Host(pages),
                initialized,
                writable: true,
                space: StateSpace::Global,
                owner: Owner::Host,
                charge: 0,
                size,
                physical: false,
            },
        );
        Ok(address)
    }

    pub(crate) fn free_host(&mut self, address: u64) -> Result<()> {
        if self
            .allocations
            .get(address)
            .is_none_or(|allocation| allocation.owner != Owner::Host)
        {
            return Err(ExecutionError::Memory(
                "no host allocation starts at this address".into(),
            ));
        }

        self.release(address);
        Ok(())
    }

    /// Reserves `size` bytes of virtual addresses, aligned to `alignment`, with nothing mapped.
    pub(crate) fn reserve_range(&mut self, size: u64, alignment: u64) -> Result<u64> {
        let alignment = alignment.max(1);
        if !alignment.is_power_of_two() || size == 0 {
            return Err(ExecutionError::Memory("range size or alignment".into()));
        }

        let start = self
            .next_range
            .checked_add(alignment - 1)
            .map(|value| value & !(alignment - 1))
            .ok_or(ExecutionError::AddressSpaceExhausted("global"))?;
        let end = start
            .checked_add(size)
            .filter(|end| *end < WINDOW_BYTES)
            .ok_or(ExecutionError::AddressSpaceExhausted("global"))?;
        self.ranges.insert(
            start,
            VirtualRange {
                size,
                kind: RangeKind::Reserved(BTreeMap::new()),
            },
        );
        // Leave a gap so that running off the end of one range never lands in the next.
        self.next_range = end.saturating_add(1 << 32);
        Ok(start)
    }

    /// Frees a reserved range and its mappings, or a multicast mapping.
    pub(crate) fn free_range(&mut self, address: u64) -> Result<()> {
        self.ranges
            .remove(&address)
            .map(|_| ())
            .ok_or_else(|| ExecutionError::Memory("no reserved range at this address".into()))
    }

    fn range_mut(&mut self, address: u64, size: u64) -> Result<(u64, &mut BTreeMap<u64, Mapping>)> {
        let (&start, range) = self
            .ranges
            .range_mut(..=address)
            .next_back()
            .ok_or_else(|| ExecutionError::Memory("address is not in a reserved range".into()))?;
        let offset = address - start;
        if offset.checked_add(size).is_none_or(|end| end > range.size) {
            return Err(ExecutionError::Memory(
                "mapping exceeds its reserved range".into(),
            ));
        }
        match &mut range.kind {
            RangeKind::Reserved(mappings) => Ok((offset, mappings)),
            RangeKind::Multicast(_) => Err(ExecutionError::Memory(
                "address is in a multicast mapping".into(),
            )),
        }
    }

    /// Maps `size` bytes of the physical memory at `physical`, from `offset`, at `address` in a reserved range.
    pub(crate) fn map(
        &mut self,
        address: u64,
        size: u64,
        physical: u64,
        offset: u64,
    ) -> Result<()> {
        let allocation = self
            .allocations
            .get(physical)
            .filter(|allocation| allocation.physical)
            .ok_or_else(|| ExecutionError::Memory("no physical memory at this handle".into()))?;
        if offset
            .checked_add(size)
            .is_none_or(|end| end > allocation.size as u64)
        {
            return Err(ExecutionError::Memory(
                "mapping exceeds its physical memory".into(),
            ));
        }

        let devices = self.topology.device_count();
        let (start, mappings) = self.range_mut(address, size)?;
        let overlaps = mappings
            .range(..start + size)
            .next_back()
            .is_some_and(|(&other, mapping)| other + mapping.size > start);
        if overlaps {
            return Err(ExecutionError::Memory("address is already mapped".into()));
        }

        mappings.insert(
            start,
            Mapping {
                size,
                physical,
                offset,
                access: vec![false; devices],
            },
        );
        Ok(())
    }

    /// Unmaps every mapping that starts in `address..address + size`.
    pub(crate) fn unmap(&mut self, address: u64, size: u64) -> Result<()> {
        let (start, mappings) = self.range_mut(address, size)?;
        let starts: Vec<u64> = mappings
            .range(start..start + size)
            .map(|(&key, _)| key)
            .collect();
        for key in starts {
            mappings.remove(&key);
        }
        Ok(())
    }

    /// Sets whether `device` may access the mappings that start in `address..address + size`.
    pub(crate) fn set_access(
        &mut self,
        address: u64,
        size: u64,
        device: usize,
        allowed: bool,
    ) -> Result<()> {
        if device >= self.topology.device_count() {
            return Err(ExecutionError::Memory(format!("no device {device}")));
        }

        let (start, mappings) = self.range_mut(address, size)?;
        for (_, mapping) in mappings.range_mut(start..start + size) {
            mapping.access[device] = allowed;
        }
        Ok(())
    }

    fn locate_mapped(
        &self,
        address: u64,
        size: usize,
        space: Option<StateSpace>,
        actor: Option<Actor>,
    ) -> Result<(u64, usize)> {
        if space.is_some_and(|space| space != StateSpace::Global) {
            return Err(ExecutionError::Memory("wrong address space".into()));
        }

        let (start, range) = self
            .range_at(address)
            .ok_or_else(|| ExecutionError::Memory("unmapped address".into()))?;
        let RangeKind::Reserved(mappings) = &range.kind else {
            return Err(ExecutionError::Memory(
                "multicast addresses are accessed only by multimem instructions".into(),
            ));
        };
        let offset = address - start;
        let (mapped, mapping) = Self::mapping_at(mappings, offset).ok_or_else(|| {
            ExecutionError::Memory("address is reserved but nothing is mapped there".into())
        })?;
        if (offset - mapped)
            .checked_add(size as u64)
            .is_none_or(|end| end > mapping.size)
        {
            return Err(ExecutionError::Memory(
                "access crosses the end of a mapping".into(),
            ));
        }

        if let Some(actor) = actor
            && !mapping.access.get(actor.device).copied().unwrap_or(false)
        {
            return Err(ExecutionError::Memory(format!(
                "device {} has no access to this mapping",
                actor.device
            )));
        }

        if let Some(Owner::Device(owner)) = self
            .allocations
            .get(mapping.physical)
            .map(|allocation| allocation.owner)
        {
            self.refuse_faulted_peer(owner, actor)?;
        }

        let physical = mapping.offset + offset - mapped;
        let offset = usize::try_from(physical)
            .map_err(|_| ExecutionError::Memory("address overflow".into()))?;
        Ok((mapping.physical, offset))
    }

    /// Creates a multicast object of `size` bytes for `devices`, which must share a node.
    pub(crate) fn create_multicast(&mut self, devices: &[usize], size: u64) -> Result<u64> {
        let Some(&first) = devices.first() else {
            return Err(ExecutionError::Memory("multicast needs a device".into()));
        };
        if devices
            .iter()
            .any(|&device| device != first && !self.topology.are_peers(first, device))
        {
            return Err(ExecutionError::Memory(
                "multicast devices must share a node".into(),
            ));
        }

        let id = self.next_multicast;
        self.next_multicast += 1;
        self.multicasts.insert(
            id,
            Multicast {
                size,
                devices: devices.to_vec(),
                bindings: Vec::new(),
            },
        );
        Ok(id)
    }

    /// Binds `size` bytes of `device`'s physical memory at `physical`, from `offset`, to a multicast object from `start`.
    pub(crate) fn bind_multicast(
        &mut self,
        multicast: u64,
        start: u64,
        device: usize,
        physical: u64,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let allocation = self
            .allocations
            .get(physical)
            .filter(|allocation| allocation.physical)
            .ok_or_else(|| ExecutionError::Memory("no physical memory at this handle".into()))?;
        if allocation.owner != Owner::Device(device) {
            return Err(ExecutionError::Memory(
                "physical memory belongs to another device".into(),
            ));
        }

        let available = allocation.size as u64;
        let object = self
            .multicasts
            .get_mut(&multicast)
            .ok_or_else(|| ExecutionError::Memory("no such multicast object".into()))?;
        if !object.devices.contains(&device) {
            return Err(ExecutionError::Memory(
                "device does not take part in this multicast object".into(),
            ));
        }

        if offset.checked_add(size).is_none_or(|end| end > available)
            || start.checked_add(size).is_none_or(|end| end > object.size)
        {
            return Err(ExecutionError::Memory(
                "multicast binding exceeds its physical memory or the object".into(),
            ));
        }

        let overlaps = object.bindings.iter().any(|binding| {
            binding.device == device
                && binding.start < start + size
                && start < binding.start + binding.size
        });
        if overlaps {
            return Err(ExecutionError::Memory(
                "device is already bound at this part of the multicast object".into(),
            ));
        }

        object.bindings.push(Binding {
            device,
            start,
            size,
            physical,
            offset,
        });
        Ok(())
    }

    /// Removes `device`'s binding that starts at byte `start` of a multicast object.
    pub(crate) fn unbind_multicast(
        &mut self,
        multicast: u64,
        start: u64,
        device: usize,
    ) -> Result<()> {
        let object = self
            .multicasts
            .get_mut(&multicast)
            .ok_or_else(|| ExecutionError::Memory("no such multicast object".into()))?;
        let before = object.bindings.len();
        object
            .bindings
            .retain(|binding| binding.device != device || binding.start != start);
        if object.bindings.len() == before {
            return Err(ExecutionError::Memory(
                "device has no binding at this part of the multicast object".into(),
            ));
        }
        Ok(())
    }

    /// Maps a multicast object into a new range and returns its address.
    pub(crate) fn map_multicast(&mut self, multicast: u64) -> Result<u64> {
        let size = self
            .multicasts
            .get(&multicast)
            .ok_or_else(|| ExecutionError::Memory("no such multicast object".into()))?
            .size;
        let address = self.reserve_range(size, 1 << 21)?;
        if let Some(range) = self.ranges.get_mut(&address) {
            range.kind = RangeKind::Multicast(multicast);
        }
        Ok(address)
    }

    /// Destroys a multicast object; mappings of it fault afterwards.
    pub(crate) fn destroy_multicast(&mut self, multicast: u64) {
        self.multicasts.remove(&multicast);
    }

    /// Returns every location a `multimem` access of `size` bytes at `address` reaches, one per bound device.
    pub(crate) fn multicast_targets(
        &self,
        address: u64,
        size: usize,
        alignment: usize,
        actor: Option<Actor>,
    ) -> Result<Vec<MulticastTarget>> {
        if !address.is_multiple_of(alignment as u64) {
            return Err(ExecutionError::Memory("misaligned address".into()));
        }

        let (start, range) = self
            .range_at(address)
            .ok_or_else(|| ExecutionError::Memory("unmapped multicast address".into()))?;
        let RangeKind::Multicast(id) = range.kind else {
            return Err(ExecutionError::Memory(
                "multimem instructions need a multicast address".into(),
            ));
        };
        let object = self
            .multicasts
            .get(&id)
            .ok_or_else(|| ExecutionError::Memory("multicast object was destroyed".into()))?;
        let offset = address - start;
        if offset
            .checked_add(size as u64)
            .is_none_or(|end| end > object.size)
        {
            return Err(ExecutionError::Memory(
                "multicast access exceeds the object".into(),
            ));
        }

        if let Some(actor) = actor
            && !object.devices.contains(&actor.device)
        {
            return Err(ExecutionError::Memory(format!(
                "device {} does not take part in this multicast object",
                actor.device
            )));
        }
        object
            .devices
            .iter()
            .map(|&device| {
                let binding = object
                    .bindings
                    .iter()
                    .find(|binding| {
                        binding.device == device
                            && binding.start <= offset
                            && offset + size as u64 <= binding.start + binding.size
                    })
                    .ok_or_else(|| {
                        ExecutionError::Memory(format!(
                            "device {device} has no memory bound at this multicast address"
                        ))
                    })?;
                Ok(MulticastTarget {
                    base: binding.physical,
                    offset: usize::try_from(binding.offset + offset - binding.start)
                        .map_err(|_| ExecutionError::Memory("address overflow".into()))?,
                })
            })
            .collect()
    }

    /// Reads `size` bytes of one multicast target.
    pub(crate) fn read_target(&self, target: &MulticastTarget, size: usize) -> Result<&[u8]> {
        let allocation = &self.allocations[&target.base];
        if !allocation
            .initialized
            .all(target.offset..target.offset + size)
        {
            return Err(ExecutionError::Indeterminate("memory bytes".into()));
        }
        Ok(&allocation.bytes[target.offset..target.offset + size])
    }

    /// Writes `bytes` into one multicast target.
    pub(crate) fn write_target(&mut self, target: &MulticastTarget, bytes: &[u8]) {
        let allocation = self
            .allocations
            .get_mut(target.base)
            .expect("multicast targets name live allocations");
        allocation.bytes[target.offset..target.offset + bytes.len()].copy_from_slice(bytes);
        allocation
            .initialized
            .fill(target.offset..target.offset + bytes.len(), true);
    }

    pub(crate) fn read(
        &self,
        address: u64,
        size: usize,
        alignment: usize,
        space: Option<StateSpace>,
        actor: Option<Actor>,
    ) -> Result<&[u8]> {
        let (base, offset) = self.locate(address, size, alignment, space, actor)?;
        let allocation = &self.allocations[&base];
        if !allocation.initialized.all(offset..offset + size) {
            return Err(ExecutionError::Indeterminate("memory bytes".into()));
        }
        Ok(&allocation.bytes[offset..offset + size])
    }

    pub(crate) fn validate_write(
        &self,
        address: u64,
        size: usize,
        alignment: usize,
        space: Option<StateSpace>,
        actor: Option<Actor>,
    ) -> Result<()> {
        let (base, _) = self.locate(address, size, alignment, space, actor)?;
        if !self.allocations[&base].writable {
            return Err(ExecutionError::Memory("read-only storage".into()));
        }
        Ok(())
    }

    pub(crate) fn write(
        &mut self,
        address: u64,
        bytes: &[u8],
        alignment: usize,
        space: Option<StateSpace>,
        actor: Option<Actor>,
    ) -> Result<()> {
        let (base, offset) = self.locate(address, bytes.len(), alignment, space, actor)?;
        if let Some(writer) = actor
            && self.has_pending()
        {
            let range = offset..offset + bytes.len();
            self.drain_where(|stored, store| {
                stored == base && store.writer == writer && store.overlaps(&range)
            });
        }

        let allocation = self
            .allocations
            .get_mut(base)
            .ok_or_else(|| ExecutionError::Memory("unmapped allocation".into()))?;
        // The host fills constant storage, as `cudaMemcpyToSymbol` does; only kernels see it read-only.
        if !allocation.writable && actor.is_some() {
            return Err(ExecutionError::Memory("read-only storage".into()));
        }

        allocation.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
        allocation
            .initialized
            .fill(offset..offset + bytes.len(), true);
        Ok(())
    }

    pub(crate) fn mark_undefined(
        &mut self,
        address: u64,
        size: usize,
        space: Option<StateSpace>,
        actor: Actor,
    ) -> Result<()> {
        let (base, offset) = self.locate(address, size, size, space, Some(actor))?;
        if let Some(allocation) = self.allocations.get_mut(base) {
            allocation.initialized.fill(offset..offset + size, false);
        }
        Ok(())
    }

    /// Copies `size` bytes between two `.param` objects, as a call or return does.
    ///
    /// Undefined bytes, such as padding, stay undefined in the destination.
    pub(crate) fn copy_parameter(
        &mut self,
        source: u64,
        destination: u64,
        size: usize,
        actor: Actor,
        cancellation: &AtomicBool,
    ) -> Result<()> {
        let (source_base, source_offset) =
            self.locate(source, size, 1, Some(StateSpace::Param), Some(actor))?;
        let (destination_base, destination_offset) =
            self.locate(destination, size, 1, Some(StateSpace::Param), Some(actor))?;
        if !self.allocations[&destination_base].writable {
            return Err(ExecutionError::Memory("read-only parameter storage".into()));
        }

        for offset in (0..size).step_by(CHUNK_BYTES) {
            if cancellation.load(Ordering::Acquire) {
                return Err(ExecutionError::Cancelled);
            }

            let length = (size - offset).min(CHUNK_BYTES);
            let source = &self.allocations[&source_base];
            let range = source_offset + offset..source_offset + offset + length;
            let bytes = source.bytes[range.clone()].to_vec();
            let initialized = source.initialized.extract(range);
            let destination = self
                .allocations
                .get_mut(destination_base)
                .ok_or_else(|| ExecutionError::Memory("missing parameter allocation".into()))?;
            let range = destination_offset + offset..destination_offset + offset + length;
            destination.bytes[range.clone()].copy_from_slice(&bytes);
            destination.initialized.assign(range.start, &initialized);
        }
        Ok(())
    }

    pub(crate) fn initialize(&mut self, base: u64, offset: usize, bytes: &[u8]) -> Result<()> {
        let allocation = self
            .allocations
            .get_mut(base)
            .ok_or_else(|| ExecutionError::Memory("missing initializer allocation".into()))?;
        let end = offset
            .checked_add(bytes.len())
            .filter(|e| *e <= allocation.bytes.len())
            .ok_or_else(|| ExecutionError::Memory("initializer bounds".into()))?;
        allocation.bytes[offset..end].copy_from_slice(bytes);
        allocation.initialized.fill(offset..end, true);
        Ok(())
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        for storage in self.grids.values() {
            self.execution_budget.release(storage.charge);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_retirement_preserves_other_grids_and_persistent_buffers_after_early_releases() {
        for order in [[1, 2, 0], [0, 1, 2], [2, 0, 1]] {
            let budget = Arc::new(Budget::new(1 << 20));
            let mut memory = Memory::new(1 << 20, Topology::default(), Arc::clone(&budget));
            let cancellation = AtomicBool::new(false);
            let persistent: Vec<_> = (0..128)
                .map(|_| {
                    memory
                        .allocate(
                            4,
                            4,
                            StateSpace::Global,
                            Owner::Device(0),
                            true,
                            &cancellation,
                        )
                        .unwrap()
                })
                .collect();
            let device_charge = memory.used.clone();
            let first = memory.begin_grid().unwrap();
            let second = memory.begin_grid().unwrap();
            let other = memory
                .allocate(
                    4,
                    4,
                    StateSpace::Shared,
                    Owner::Cta(second, 0),
                    true,
                    &cancellation,
                )
                .unwrap();
            memory.write(other, &[7; 4], 4, None, None).unwrap();
            let owned: Vec<_> = (0..3)
                .map(|lane| {
                    memory
                        .allocate(
                            4,
                            4,
                            StateSpace::Local,
                            Owner::Lane(first, lane),
                            true,
                            &cancellation,
                        )
                        .unwrap()
                })
                .collect();
            for index in order.into_iter().take(2) {
                let before = budget.used();
                memory.release(owned[index]);
                assert_eq!(budget.used(), before - Memory::charge(4).unwrap());
                assert!(memory.read(owned[index], 4, 4, None, None).is_err());
            }
            let remaining = memory
                .allocate(
                    8,
                    4,
                    StateSpace::Shared,
                    Owner::Cta(first, 0),
                    true,
                    &cancellation,
                )
                .unwrap();
            let other_charge = memory.grids[&second].charge;
            memory.release_grid(first);
            assert_eq!(budget.used(), other_charge);
            for address in owned {
                assert!(memory.read(address, 4, 4, None, None).is_err());
            }
            assert!(memory.read(remaining, 8, 4, None, None).is_err());
            assert_eq!(memory.read(other, 4, 4, None, None).unwrap(), [7; 4]);
            for address in persistent {
                assert_eq!(memory.read(address, 4, 4, None, None).unwrap(), [0; 4]);
            }
            assert_eq!(memory.used, device_charge);
            memory.release_grid(first);
            memory.release(remaining);
            assert_eq!(budget.used(), other_charge);
            memory.release_grid(second);
            assert_eq!(budget.used(), 0);
            assert_eq!(memory.allocations.len(), 128);
        }
    }

    #[test]
    fn test_failed_grid_reservations_leave_ownership_and_precharged_storage_unchanged() {
        let budget = Arc::new(Budget::new(4096));
        let mut memory = Memory::new(4096, Topology::default(), Arc::clone(&budget));
        let grid = memory.begin_grid().unwrap();
        let first = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 0))
            .unwrap();
        let baseline = budget.used();
        let full = budget.reserve(4096 - baseline).unwrap();
        assert!(matches!(
            memory.reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 1)),
            Err(ExecutionError::ExecutionStateLimit)
        ));
        drop(full);
        assert_eq!(budget.used(), baseline);
        assert_eq!(memory.allocations.len(), 1);
        assert_eq!(memory.grids[&grid].allocations, HashSet::from([first]));

        let charge = Memory::charge(4).unwrap();
        memory.reserve_grid_allocations(grid, charge).unwrap();
        let precharged = budget.used();
        // Occupy the rest of the local window so the reservation cannot be placed.
        let blocker = first + 4;
        memory.allocations.insert(
            blocker,
            Allocation {
                bytes: Storage::Owned(Vec::new()),
                initialized: DefinedBytes::default(),
                writable: true,
                space: StateSpace::Local,
                owner: Owner::Device(0),
                charge: 0,
                size: usize::try_from((1 << 32) - specific(blocker)).unwrap(),
                physical: false,
            },
        );
        let next = memory.windows[3];
        memory.windows[3] = specific(blocker);
        assert!(matches!(
            memory.reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 1)),
            Err(ExecutionError::AddressSpaceExhausted("local"))
        ));
        assert_eq!(budget.used(), precharged);
        assert_eq!(memory.grids[&grid].allocation_credit, charge);
        assert_eq!(memory.grids[&grid].allocations, HashSet::from([first]));
        memory.allocations.remove(blocker);
        memory.windows[3] = next;
        let second = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 1))
            .unwrap();
        assert!(second > first);
        assert_eq!(budget.used(), precharged);
        assert_eq!(memory.grids[&grid].allocation_credit, 0);
        memory.release_grid(grid);
        assert_eq!(budget.used(), 0);
        assert!(memory.allocations.is_empty());
    }

    #[test]
    fn test_failed_initialization_and_cancellation_release_partial_grid_ownership() {
        let budget = Arc::new(Budget::new(1 << 20));
        let mut memory = Memory::new(4096, Topology::default(), Arc::clone(&budget));
        let grid = memory.begin_grid().unwrap();
        let size = CHUNK_BYTES + 1;
        let address = memory
            .reserve(size, 4, StateSpace::Local, Owner::Lane(grid, 0))
            .unwrap();
        assert!(!memory.initialize_chunk(address, false).unwrap());
        assert!(memory.initialize(address, size, &[1]).is_err());
        memory.release(address);
        let baseline = budget.used();
        let cancelled = AtomicBool::new(true);
        assert!(matches!(
            memory.allocate(
                4,
                4,
                StateSpace::Local,
                Owner::Lane(grid, 1),
                false,
                &cancelled
            ),
            Err(ExecutionError::Cancelled)
        ));
        assert_eq!(budget.used(), baseline);
        let pending = memory
            .reserve(size, 4, StateSpace::Shared, Owner::Cta(grid, 0))
            .unwrap();
        assert!(!memory.initialize_chunk(pending, false).unwrap());
        memory.release_grid(grid);
        assert_eq!(budget.used(), 0);
        assert!(memory.allocations.is_empty());
    }

    #[test]
    fn test_allocations_and_end_pointers_stay_in_one_generic_address_window() {
        for space in [
            StateSpace::Global,
            StateSpace::Const,
            StateSpace::Shared,
            StateSpace::Local,
            StateSpace::Param,
        ] {
            for size in [0, 1, 2, 4] {
                for alignment in [1, 16] {
                    let mut memory =
                        Memory::new(4096, Topology::default(), Arc::new(Budget::new(4096)));
                    let slot = Window::of(space).index();
                    memory.windows[slot] = (1 << 28) - 2;
                    let address = memory
                        .allocate(
                            size,
                            alignment,
                            space,
                            Owner::Device(0),
                            true,
                            &AtomicBool::new(false),
                        )
                        .unwrap();
                    assert!(address.is_multiple_of(u64::from(alignment)));
                    for offset in 0..=size as u64 {
                        assert_eq!(
                            canonical_address(generic_address(address) + offset),
                            address + offset,
                            "{space:?}, size {size}, alignment {alignment}, offset {offset}"
                        );
                    }
                    assert_eq!(
                        memory.read(address, size, 1, Some(space), None).unwrap(),
                        vec![0; size]
                    );
                    validate_address_size(address, size, AddressSize::Bits64).unwrap();
                    let compact = space == StateSpace::Global || specific(address) < 1 << 28;
                    assert_eq!(
                        validate_address_size(address, size, AddressSize::Bits32).is_ok(),
                        compact
                    );
                    memory.release(address);
                    let next = memory
                        .allocate(
                            0,
                            alignment,
                            space,
                            Owner::Device(0),
                            true,
                            &AtomicBool::new(false),
                        )
                        .unwrap();
                    assert!(next > address);
                }
            }
        }
    }

    #[test]
    fn test_local_pointer_arithmetic_crosses_the_compact_boundary_only_in_wide_modules() {
        use crate::emulator::{EmulatorOptions, LaunchConfig, ParsedModule, engine::Engine};
        for bits in [32, 64] {
            let parsed = ParsedModule::parse(&format!(
                ".version 9.3 .target sm_80 .address_size {bits}
                .global .u32 output; .entry k() {{
                    .local .b8 scratch[4]; .reg .u{bits} a; .reg .u32 r;
                    mov.u{bits} a,scratch; cvta.local.u{bits} a,a;
                    add.u{bits} a,a,3; st.u8 [a],7;
                    ld.local.u8 r,[scratch+3]; st.global.u32 [output],r; ret;
                }}"
            ))
            .unwrap();
            let code = parsed.compile("k").unwrap();
            let options = EmulatorOptions::default();
            let budget = Arc::new(Budget::new(options.execution_storage_bytes));
            let mut memory = Memory::new(4096, Topology::default(), Arc::clone(&budget));
            memory.windows[3] = (1 << 28) - 2;
            let flag = AtomicBool::new(false);
            let output = memory
                .allocate(4, 4, StateSpace::Global, Owner::Device(0), true, &flag)
                .unwrap();
            let config = LaunchConfig::create([1; 3], [1; 3], 0).unwrap();
            match Engine::create(&code, &[output], config, &[], &options, &flag, &mut memory) {
                Ok(mut engine) => {
                    assert_eq!(bits, 64);
                    while engine.step(&mut memory, &flag).unwrap().is_none() {}
                    assert_eq!(
                        memory.read(output, 4, 4, None, None).unwrap(),
                        7u32.to_le_bytes()
                    );
                    engine.release(&mut memory);
                }
                Err(error) => {
                    assert_eq!(bits, 32);
                    assert!(matches!(error, ExecutionError::Memory(_)));
                    assert_eq!(memory.read(output, 4, 4, None, None).unwrap(), [0; 4]);
                }
            }
            assert_eq!(budget.used(), 0);
            assert_eq!(memory.allocations.len(), 1);
        }
    }

    #[test]
    fn test_global_ranges_skip_compact_generic_windows() {
        let mut memory = Memory::new(4096, Topology::default(), Arc::new(Budget::new(4096)));
        memory.windows[0] = (1 << 28) - 2;
        let cancellation = AtomicBool::new(false);
        let address = memory
            .allocate(
                4,
                1,
                StateSpace::Global,
                Owner::Device(0),
                true,
                &cancellation,
            )
            .unwrap();
        assert_eq!(address, 5 << 28);
        assert_eq!(canonical_address(address), address);
        assert_eq!(memory.read(address, 4, 1, None, None).unwrap(), [0; 4]);
        for space in [
            StateSpace::Const,
            StateSpace::Shared,
            StateSpace::Local,
            StateSpace::Param,
        ] {
            let address = Window::of(space).base() + FIRST_OFFSET;
            assert_eq!(canonical_address(generic_address(address)), address);
        }
    }

    #[test]
    fn test_live_grid_addresses_and_ownership_are_distinct() {
        let mut memory = Memory::new(4096, Topology::default(), Arc::new(Budget::new(4096)));
        let flag = AtomicBool::new(false);
        let first = memory.begin_grid().unwrap();
        let second = memory.begin_grid().unwrap();
        let a = memory
            .allocate(4, 4, StateSpace::Shared, Owner::Cta(first, 0), true, &flag)
            .unwrap();
        let b = memory
            .allocate(4, 4, StateSpace::Shared, Owner::Cta(second, 0), true, &flag)
            .unwrap();
        assert_ne!(a, b);
        let other = Actor {
            device: 0,
            grid: second,
            cta: 0,
            lane: 0,
        };
        assert!(matches!(
            memory.read(a, 4, 4, None, Some(other)),
            Err(ExecutionError::Memory(_))
        ));
        memory.release_grid(first);
        assert!(memory.read(a, 4, 4, None, None).is_err());
        let third = memory.begin_grid().unwrap();
        let c = memory
            .allocate(4, 4, StateSpace::Shared, Owner::Cta(third, 0), true, &flag)
            .unwrap();
        assert!(c > b);
        assert_eq!(memory.read(b, 4, 4, None, Some(other)).unwrap(), [0; 4]);
    }

    #[test]
    fn test_execution_storage_is_aggregate_and_released_with_the_grid() {
        let mut memory = Memory::new(4096, Topology::default(), Arc::new(Budget::new(1024)));
        let flag = AtomicBool::new(false);
        let a = memory.begin_grid().unwrap();
        let b = memory.begin_grid().unwrap();
        memory.reserve_execution(a, 600).unwrap();
        assert!(matches!(
            memory.reserve_execution(b, 600),
            Err(ExecutionError::ExecutionStateLimit)
        ));
        memory.release_grid(a);
        memory.reserve_execution(b, 600).unwrap();
        memory
            .allocate(16, 8, StateSpace::Local, Owner::Lane(b, 0), false, &flag)
            .unwrap();
        memory.release_grid(b);
        assert_eq!(memory.execution_budget.used(), 0);
        assert!(memory.allocations.is_empty());
        assert!(memory.reserve_execution(a, 1).is_err());
    }

    #[test]
    fn test_pending_storage_reserves_capacity_and_rejects_access_until_initialized() {
        let mut memory = Memory::new(
            Memory::charge(CHUNK_BYTES + 1).unwrap(),
            Topology::default(),
            Arc::new(Budget::new(4096)),
        );
        let address = memory
            .reserve(CHUNK_BYTES + 1, 4, StateSpace::Global, Owner::Device(0))
            .unwrap();
        assert!(
            memory
                .reserve(1, 1, StateSpace::Global, Owner::Device(0))
                .is_err()
        );
        assert!(!memory.initialize_chunk(address, true).unwrap());
        assert!(memory.read(address, 1, 1, None, None).is_err());
        assert!(memory.initialize_chunk(address, true).unwrap());
        assert_eq!(
            memory
                .read(address + CHUNK_BYTES as u64, 1, 1, None, None)
                .unwrap(),
            [0]
        );
        memory.release(address);
        assert_eq!(memory.used, [0]);
    }

    #[test]
    fn test_transient_windows_wrap_around_live_ranges_and_device_windows_never_do() {
        let mut memory = Memory::new(1 << 20, Topology::default(), Arc::new(Budget::new(1 << 30)));
        let flag = AtomicBool::new(false);
        let grid = memory.begin_grid().unwrap();
        let first = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 0))
            .unwrap();
        memory.release_grid(grid);
        // Each round would exhaust a 4 GiB window within 64 rounds without restarting.
        let mut previous = first;
        let mut restarted = false;
        for _ in 0..256 {
            let grid = memory.begin_grid().unwrap();
            let addresses: Vec<_> = (0..4)
                .map(|lane| {
                    memory
                        .reserve(16 << 20, 16, StateSpace::Local, Owner::Lane(grid, lane))
                        .unwrap()
                })
                .collect();
            restarted |= addresses[0] < previous;
            previous = addresses[3];
            memory.release_grid(grid);
        }
        assert!(restarted);

        // Wrapping skips live ranges and fails only when no gap remains.
        let grid = memory.begin_grid().unwrap();
        memory.windows[Window::Local.index()] = FIRST_OFFSET;
        let low = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 0))
            .unwrap();
        memory.windows[Window::Local.index()] = (1 << 32) - 8;
        let high = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 1))
            .unwrap();
        let wrapped = memory
            .reserve(4, 4, StateSpace::Local, Owner::Lane(grid, 2))
            .unwrap();
        assert_eq!(specific(low), FIRST_OFFSET);
        assert_eq!(specific(high), (1 << 32) - 8);
        assert_eq!(wrapped, low + 4);
        memory.windows[Window::Local.index()] = (1 << 32) - 8;
        assert!(matches!(
            memory.next_range(
                Window::Local,
                usize::try_from((1 << 32) - FIRST_OFFSET).unwrap(),
                4
            ),
            Err(ExecutionError::AddressSpaceExhausted("local"))
        ));
        memory.release_grid(grid);

        memory.windows[Window::Global.index()] = WINDOW_BYTES - 8;
        let global = memory
            .allocate(4, 4, StateSpace::Global, Owner::Device(0), true, &flag)
            .unwrap();
        memory.release(global);
        assert!(matches!(
            memory.allocate(4, 4, StateSpace::Global, Owner::Device(0), true, &flag),
            Err(ExecutionError::AddressSpaceExhausted("global"))
        ));
    }
}
