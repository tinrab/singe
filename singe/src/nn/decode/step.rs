use std::{
    collections::{BTreeMap, HashMap},
    iter, mem,
};

use crate::{
    data_type::DataType,
    device::Device,
    distributed::Rank,
    error::{Error, Result},
    graph::capture,
    index::TensorIndex,
    nn::{CacheSize, TensorGroup},
    shape::Shape,
    tensor::{Paging, SequenceLayout, Tensor},
};

// One decode step's tokens, and where they fall in a paged cache.
//
// Everything that changes between steps is a tensor rather than an attribute, so one captured step serves every position.
// The parts are views of one `I64` tensor, `packed`, so a step reaches the device in one copy and a compiled step reads one input; `PACKED_ORDER` is their order in it.
#[derive(Debug, Clone)]
pub struct DecodeStep {
    packed: Tensor,
    tokens: Tensor,
    positions: Tensor,
    write_pages: Tensor,
    write_slots: Tensor,
    query_offsets: Tensor,
    page_offsets: Tensor,
    pages: Tensor,
    last_page_lengths: Tensor,
    last_rows: Tensor,
    real_tokens: Tensor,
    sequence_ids: Tensor,
    context: Option<ContextStep>,
}

pub const PACKED_ORDER: &[&str] = &[
    "tokens",
    "positions",
    "write_pages",
    "write_slots",
    "query_offsets",
    "page_offsets",
    "pages",
    "last_page_lengths",
    "last_rows",
    "real_tokens",
    "sequence_ids",
];

impl TensorGroup for DecodeStep {
    fn named_tensors(&self) -> Vec<(String, Tensor)> {
        vec![("step".to_owned(), self.packed.clone())]
    }
}

impl DecodeStep {
    // Returns how long a packed step of these parts is, and the shape of its context split's parts if it has them.
    fn packed_shape(
        tokens: i64,
        sequences: i64,
        table: i64,
        context: Option<ContextSplit>,
    ) -> Result<(i64, Option<ContextShape>)> {
        let shape = context
            .map(|split| ContextShape::create(split, tokens, sequences, table))
            .transpose()?;
        let length = 5 * tokens
            + 2 * (sequences + 1)
            + 3 * sequences
            + table
            + shape.as_ref().map_or(0, ContextShape::packed_length);
        Ok((length, shape))
    }

    // Unpacks a step of `tokens` rows over `sequences` sequences and a page table of `table` entries, run on a rank of `context` if the step's group splits each sequence's cache by tokens.
    pub fn unpack(
        packed: &Tensor,
        tokens: i64,
        sequences: i64,
        table: i64,
        context: Option<ContextSplit>,
    ) -> Result<Self> {
        let (length, shape) = Self::packed_shape(tokens, sequences, table, context)?;
        if packed.shape().dimensions() != [length] {
            return Err(Error::invalid_argument(
                "a packed decode step's length differs from its parts'",
            ));
        }

        let mut start = 0;
        let mut part = |length: i64| {
            let view = packed.narrow(0, start, length);
            start += length;
            view
        };
        let step = Self {
            tokens: part(tokens)?,
            positions: part(tokens)?,
            write_pages: part(tokens)?,
            write_slots: part(tokens)?,
            query_offsets: part(sequences + 1)?,
            page_offsets: part(sequences + 1)?,
            pages: part(table)?,
            last_page_lengths: part(sequences)?,
            last_rows: part(sequences)?,
            real_tokens: part(sequences)?,
            sequence_ids: part(tokens)?,
            packed: packed.clone(),
            context: None,
        };
        let context = match shape {
            Some(shape) => {
                let (pairs, gathered) = (shape.ranks * sequences, shape.ranks * shape.rows);
                Some(ContextStep {
                    split: shape.split,
                    query_offsets: part(pairs + 1)?,
                    page_offsets: part(pairs + 1)?,
                    pages: part(shape.ranks * table)?,
                    last_page_lengths: part(pairs)?,
                    keys: part(gathered)?,
                    last_owned: part(sequences)?,
                    rows: part(gathered)?,
                    returns: part(tokens)?,
                })
            }
            None => None,
        };
        Ok(Self { context, ..step })
    }

    // Returns a step of `tokens` rows over `sequences` sequences and a page table of `table` entries, run on a rank of `context` if it has one, carrying shapes and no values, for capturing a program.
    pub fn meta(
        tokens: i64,
        sequences: i64,
        table: i64,
        context: Option<ContextSplit>,
    ) -> Result<Self> {
        let (length, _) = Self::packed_shape(tokens, sequences, table, context)?;
        let packed = Tensor::zeroed_on(Device::Meta, DataType::I64, Shape::create([length])?)?;
        Self::unpack(&packed, tokens, sequences, table, context)
    }

    pub fn repacked(&self, packed: &Tensor) -> Result<Self> {
        let length = |part: &Tensor| match *part.shape().dimensions() {
            [length, ..] => Ok(length),
            [] => Err(Error::invalid_argument("decode step part")),
        };
        Self::unpack(
            packed,
            length(&self.tokens)?,
            length(&self.last_rows)?,
            length(&self.pages)?,
            self.context.as_ref().map(|context| context.split),
        )
    }

    pub fn follow(&self, previous: &Tensor) -> Result<Self> {
        // A negative token stands for the one its sequence chose in the step before, which stays on the device.
        let zero = capture::literal(self.tokens.device(), |device| {
            Tensor::from_vec(device, Shape::create([1])?, vec![0_i64])
        })?;
        let tokens = Tensor::where_select(
            &self.tokens.less(&zero)?,
            &previous.index_select(0, &self.sequence_ids)?,
            &self.tokens,
        )?;
        Ok(Self {
            tokens,
            ..self.clone()
        })
    }

    // Returns the token ids, `[T]`.
    #[must_use]
    pub const fn tokens(&self) -> &Tensor {
        &self.tokens
    }

    // Returns each token's position in its sequence, `[T]`.
    #[must_use]
    pub const fn positions(&self) -> &Tensor {
        &self.positions
    }

    // Returns the row of each sequence's last token, `[S]`.
    #[must_use]
    pub const fn last_rows(&self) -> &Tensor {
        &self.last_rows
    }

    // Returns each sequence's last row of `hidden`, `[T, W]`, as `[S, W]`.
    // On a rank that runs its own rows, only the rank that ran a sequence's last token holds its row, so the others give zeros and the group sums them, and every rank returns every row.
    pub fn last_hidden(&self, hidden: &Tensor) -> Result<Tensor> {
        let last = hidden.index_select(0, &self.last_rows)?;
        match &self.context {
            Some(context) if context.split.rows == ContextRows::Own => {
                let device = last.device();
                let zero = capture::scalar(device, 0.0_f32)?.cast(last.data_type())?;
                let owned = context
                    .last_owned
                    .greater(&capture::scalar(device, 0_i64)?)?
                    .unsqueeze(-1)?;
                Tensor::where_select(&owned, &last, &zero)?.all_reduce(context.split.rank.group)
            }
            _ => Ok(last),
        }
    }

    // Returns how many of each sequence's rows are its own tokens, `[S]`: zero for a held or idle row, and without a step's padding.
    // A layer that carries a state from step to step reads only those rows, so padding and held rows leave its state as it was.
    #[must_use]
    pub const fn real_tokens(&self) -> &Tensor {
        &self.real_tokens
    }

    // Returns the sequence each row belongs to, `[T]`, so a row can read what its sequence holds, such as the sources its prompt's placeholders take.
    #[must_use]
    pub const fn sequence_ids(&self) -> &Tensor {
        &self.sequence_ids
    }

    // Returns what a rank of a group that splits each sequence's cache by tokens needs to attend this step, which `PageTable::with_context` describes.
    #[must_use]
    pub const fn context(&self) -> Option<&ContextStep> {
        self.context.as_ref()
    }

    // Returns where this step's queries and their keys sit, as attention reads them.
    // On a rank of a context split, the keys are the rank's own tokens, and the step's queries attend through `ContextStep::paging` instead.
    #[must_use]
    pub const fn paging(&self) -> Paging<'_> {
        Paging {
            query_offsets: &self.query_offsets,
            page_offsets: &self.page_offsets,
            pages: &self.pages,
            last_page_lengths: &self.last_page_lengths,
        }
    }

    // Returns where each sequence's rows sit, as layers that carry a state per sequence read them.
    #[must_use]
    pub const fn spans(&self) -> SequenceLayout<'_> {
        SequenceLayout {
            query_offsets: &self.query_offsets,
            real_tokens: &self.real_tokens,
            positions: &self.positions,
        }
    }

    // Returns the index entries that address this step's cache slots, one page and slot per token.
    #[must_use]
    pub fn slots(&self) -> [TensorIndex; 2] {
        [
            TensorIndex::Indices(self.write_pages.clone()),
            TensorIndex::Indices(self.write_slots.clone()),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextRows {
    Own,
    Every,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextSplit {
    pub rank: Rank,
    pub rows: ContextRows,
}

#[derive(Debug, Clone)]
pub struct ContextStep {
    split: ContextSplit,
    query_offsets: Tensor,
    page_offsets: Tensor,
    pages: Tensor,
    last_page_lengths: Tensor,
    keys: Tensor,
    last_owned: Tensor,
    rows: Tensor,
    returns: Tensor,
}

impl ContextStep {
    #[must_use]
    pub const fn split(&self) -> ContextSplit {
        self.split
    }

    // Returns where every rank's rows of the step sit, gathered rank by rank, and the keys this rank caches for each: one paged sequence per rank and sequence.
    // Rank `r`'s rows of a sequence are tokens `N` apart, and this rank caches one token in every `N`, so `paged_attention`'s causal mask, which aligns a sequence's last row with its last key, shows each row the keys before it.
    #[must_use]
    pub const fn paging(&self) -> Paging<'_> {
        Paging {
            query_offsets: &self.query_offsets,
            page_offsets: &self.page_offsets,
            pages: &self.pages,
            last_page_lengths: &self.last_page_lengths,
        }
    }

    // Returns how many of this rank's keys each gathered row sees, `[N · R]`; a row that sees none, or that pads or holds, has no part in the merge.
    #[must_use]
    pub const fn keys(&self) -> &Tensor {
        &self.keys
    }

    // Returns one for each sequence whose last token this rank runs, and zero for the rest, `[S]`.
    #[must_use]
    pub const fn last_owned(&self) -> &Tensor {
        &self.last_owned
    }

    // Returns the step row each gathered row reads, `[N · R]`, when every rank runs every row.
    #[must_use]
    pub const fn rows(&self) -> &Tensor {
        &self.rows
    }

    // Returns the gathered row each step row takes its attention from, `[T]`, when every rank runs every row.
    #[must_use]
    pub const fn returns(&self) -> &Tensor {
        &self.returns
    }
}

#[derive(Debug, Clone, Copy)]
struct ContextShape {
    split: ContextSplit,
    ranks: i64,
    rows: i64,
    tokens: i64,
    sequences: i64,
    table: i64,
}

impl ContextShape {
    fn create(split: ContextSplit, tokens: i64, sequences: i64, table: i64) -> Result<Self> {
        let (_, ranks) = rank_position(split.rank)?;
        // A rank's tokens of a sequence of `t` rows take at most `⌈t / N⌉` rows, which over every sequence is at most `(T + S · (N − 1)) / N`.
        let rows = match split.rows {
            ContextRows::Own => tokens,
            ContextRows::Every => (tokens + sequences * (ranks - 1)) / ranks,
        };
        Ok(Self {
            split,
            ranks,
            rows,
            tokens,
            sequences,
            table,
        })
    }

    const fn packed_length(&self) -> i64 {
        let pairs = self.ranks * self.sequences;
        2 * (pairs + 1)
            + self.ranks * self.table
            + pairs
            + 2 * self.ranks * self.rows
            + self.sequences
            + self.tokens
    }
}

// Where a page table places a step's tokens, which a loop outside Singe needs to write the same paging tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageLayout {
    pub sequences: usize,
    // The most tokens each sequence holds.
    pub capacity: i64,
    // The slots per page.
    pub page_size: i64,
    // The page held and idle rows write to, after every page a sequence can hold.
    pub scratch_page: i64,
    // The length of a step's page table.
    pub table_length: i64,
}

// The prefix id the first page of every sequence names as its parent.
const ROOT: u64 = 0;

// Hands out cache pages to sequences, and writes each step's paging tensors.
//
// Each page counts the sequences that hold it, so sequences can share pages.
// A table that shares prefixes indexes every full page whose tokens the host knows, so a sequence that starts with the same tokens attaches the page instead of writing its own.
// A free page is empty, or indexed and evictable; empty pages are taken first, then the evictable one released longest ago, which leaves the index.
#[derive(Debug, Clone)]
pub struct PageTable {
    page_size: i64,
    capacity: i64,
    // The pages sequences can hold, and after them one scratch page, which held and idle rows and padding write to and read, and no sequence holds.
    pool: i64,
    // The most tokens a step may be padded by, which the step's page table makes room for.
    padding: i64,
    pages: PagePool,
    index: Option<PrefixIndex>,
    sequences: Vec<SequencePaging>,
    // Changes whenever the table does, so a step planned before a change can't be committed after it.
    version: u64,
    context: Option<ContextSplit>,
}

#[derive(Debug, Clone)]
struct SequencePaging {
    pages: Vec<i64>,
    // The sequence's tokens, all of which a rank of a context split counts, though it caches only its own.
    length: i64,
    // The prefix id of each full page from the start that the index names, in order.
    prefixes: Vec<u64>,
    // The tokens after the pages `prefixes` names, or `None` once one of them was chosen on the device, until the sequence is released.
    tail: Option<Vec<i64>>,
}

impl Default for SequencePaging {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            length: 0,
            prefixes: Vec::new(),
            tail: Some(Vec::new()),
        }
    }
}

impl SequencePaging {
    // Adds the step's `tokens` to the tail, indexing each page they fill.
    fn extend_tail(&mut self, index: &mut PrefixIndex, page_size: usize, tokens: &[i64]) {
        for &token in tokens {
            let Some(tail) = &mut self.tail else {
                return;
            };
            if token < 0 {
                self.tail = None;
                return;
            }

            tail.push(token);
            if tail.len() == page_size {
                let full = mem::take(tail);
                self.name_next(index, full);
            }
        }
    }

    // Indexes the first full page the index doesn't name for this sequence, which holds `tokens`.
    fn name_next(&mut self, index: &mut PrefixIndex, tokens: Vec<i64>) {
        let parent = self.prefixes.last().copied().unwrap_or(ROOT);
        let page = self.pages[self.prefixes.len()];
        self.prefixes
            .push(index.insert(PageKey { parent, tokens }, page));
    }
}

// Counts each page's holders, and keeps the pages nobody holds: empty, or indexed and evictable.
#[derive(Debug, Clone)]
struct PagePool {
    holders: Vec<u32>,
    empty: Vec<i64>,
    // Indexed pages nobody holds, by the release that freed them.
    evictable: BTreeMap<u64, i64>,
    released: Vec<Option<u64>>,
    releases: u64,
}

impl PagePool {
    fn create(pool: i64) -> Result<Self> {
        let count =
            usize::try_from(pool).map_err(|_| Error::out_of_range("decoder cache pages"))?;
        Ok(Self {
            holders: vec![0; count],
            empty: (0..pool).rev().collect(),
            evictable: BTreeMap::new(),
            released: vec![None; count],
            releases: 0,
        })
    }

    fn reset(&mut self, pool: i64) {
        self.holders.fill(0);
        self.released.fill(None);
        self.evictable.clear();
        self.empty = (0..pool).rev().collect();
    }

    fn free(&self) -> usize {
        self.empty.len() + self.evictable.len()
    }

    // Returns the `count` pages taking them would give, in order.
    fn peek(&self, count: usize) -> Result<Vec<i64>> {
        if count > self.free() {
            return Err(Error::CacheFull);
        }
        Ok(self
            .empty
            .iter()
            .rev()
            .chain(self.evictable.values())
            .take(count)
            .copied()
            .collect())
    }

    // Takes `page`, the next `peek` gave, for one holder, and returns whether it was evictable.
    fn take(&mut self, page: i64) -> Result<bool> {
        let slot = page_slot(page)?;
        let evicted = if let Some(released) = self.released[slot].take() {
            self.evictable.remove(&released);
            true
        } else if self.empty.last() == Some(&page) {
            self.empty.pop();
            false
        } else {
            return Err(Error::invalid_argument(
                "a planned decode step takes a page that is not free",
            ));
        };
        self.holders[slot] = 1;
        Ok(evicted)
    }

    // Adds a holder to an indexed page.
    fn hold(&mut self, page: i64) -> Result<()> {
        let slot = page_slot(page)?;
        if let Some(released) = self.released[slot].take() {
            self.evictable.remove(&released);
        }

        self.holders[slot] += 1;
        Ok(())
    }

    // Drops a holder, and frees the page once nobody holds it: evictable if it is indexed, else empty.
    fn drop_holder(&mut self, page: i64, indexed: bool) -> Result<()> {
        let slot = page_slot(page)?;
        self.holders[slot] = self.holders[slot]
            .checked_sub(1)
            .ok_or_else(|| Error::invalid_argument("a sequence lets go of a page nothing holds"))?;
        if self.holders[slot] > 0 {
            return Ok(());
        }

        if indexed {
            self.releases += 1;
            self.evictable.insert(self.releases, page);
            self.released[slot] = Some(self.releases);
        } else {
            self.empty.push(page);
        }
        Ok(())
    }
}

fn page_slot(page: i64) -> Result<usize> {
    usize::try_from(page).map_err(|_| Error::out_of_range("decoder cache page"))
}

// Returns how many of a sequence's first `length` tokens `rank` caches, when its group deals them out one at a time: token `t` to rank `t mod N`.
pub fn context_tokens(length: i64, rank: Rank) -> Result<i64> {
    let (index, count) = rank_position(rank)?;
    Ok(dealt(length, index, count))
}

const fn dealt(length: i64, owner: i64, count: i64) -> i64 {
    (length + count - 1 - owner) / count
}

fn rank_position(rank: Rank) -> Result<(i64, i64)> {
    Ok((
        i64::try_from(rank.index).map_err(|_| Error::out_of_range("rank"))?,
        i64::try_from(rank.count).map_err(|_| Error::out_of_range("rank count"))?,
    ))
}

// A full page's identity: the prefix id of the page before it, and its own tokens.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PageKey {
    parent: u64,
    tokens: Vec<i64>,
}

// The indexed pages, by key, each with a prefix id that no other page ever takes.
#[derive(Debug, Clone, Default)]
struct PrefixIndex {
    pages: HashMap<PageKey, (i64, u64)>,
    keys: HashMap<i64, PageKey>,
    last_id: u64,
}

impl PrefixIndex {
    fn find(&self, key: &PageKey) -> Option<(i64, u64)> {
        self.pages.get(key).copied()
    }

    // Indexes `page` under `key` unless another page has it, and returns the prefix id `key` names.
    fn insert(&mut self, key: PageKey, page: i64) -> u64 {
        if let Some(&(_, id)) = self.pages.get(&key) {
            return id;
        }

        self.last_id += 1;
        self.keys.insert(page, key.clone());
        self.pages.insert(key, (page, self.last_id));
        self.last_id
    }

    fn forget(&mut self, page: i64) {
        if let Some(key) = self.keys.remove(&page) {
            self.pages.remove(&key);
        }
    }

    fn contains(&self, page: i64) -> bool {
        self.keys.contains_key(&page)
    }
}

// A step a page table planned, which changes the table only once committed.
#[derive(Debug)]
pub struct PlannedStep {
    step: DecodeStep,
    version: u64,
    // The pages each sequence takes, in order.
    taken: Vec<Vec<i64>>,
    // The tokens each sequence adds.
    tokens: Vec<Vec<i64>>,
}

impl PlannedStep {
    #[must_use]
    pub const fn step(&self) -> &DecodeStep {
        &self.step
    }
}

impl PageTable {
    // Plans `sequences` sequences of up to `capacity` tokens over pages of `page_size` slots, with enough pages for all of them at once.
    pub fn create(sequences: usize, capacity: i64, page_size: i64) -> Result<Self> {
        if sequences == 0 || capacity <= 0 || page_size <= 0 {
            return Err(Error::invalid_argument("page table size"));
        }

        let count = i64::try_from(sequences).map_err(|_| Error::out_of_range("sequences"))?;
        let pool = count
            .checked_mul((capacity - 1) / page_size + 1)
            .ok_or_else(|| Error::out_of_range("page table size"))?;
        Self::with_pool(sequences, capacity, page_size, pool)
    }

    // Plans sequences as `create` does, over a pool of pages that hold `cache_tokens` tokens, so a cache can hold less than every sequence's capacity at once.
    pub fn create_shared(
        sequences: usize,
        capacity: i64,
        page_size: i64,
        cache_tokens: i64,
    ) -> Result<Self> {
        if sequences == 0 || capacity <= 0 || page_size <= 0 || cache_tokens <= 0 {
            return Err(Error::invalid_argument("page table size"));
        }
        Self::with_pool(
            sequences,
            capacity,
            page_size,
            (cache_tokens - 1) / page_size + 1,
        )
    }

    fn with_pool(sequences: usize, capacity: i64, page_size: i64, pool: i64) -> Result<Self> {
        Ok(Self {
            page_size,
            capacity,
            pool,
            padding: 0,
            pages: PagePool::create(pool)?,
            index: None,
            sequences: vec![SequencePaging::default(); sequences],
            version: 0,
            context: None,
        })
    }

    // Lets a step be padded by up to `padding` tokens, which lengthens every step's page table.
    pub fn with_padding(mut self, padding: usize) -> Result<Self> {
        self.padding = i64::try_from(padding).map_err(|_| Error::out_of_range("step padding"))?;
        Ok(self)
    }

    // Indexes full pages, so sequences that start with the same tokens share them.
    // Every step's page table then has room for each sequence's full capacity, since sequences may list the same pages.
    #[must_use]
    pub fn with_shared_prefixes(mut self) -> Self {
        self.index = Some(PrefixIndex::default());
        self
    }

    // Returns whether sequences share the pages of prefixes they have in common.
    #[must_use]
    pub const fn shares_prefixes(&self) -> bool {
        self.index.is_some()
    }

    // Caches only the tokens `split.rank` holds of each sequence, which its group deals out one at a time, densely and in order in the rank's own pages.
    // With `ContextRows::Own`, a step runs only those tokens; with `ContextRows::Every`, it runs every token and writes the others to the scratch page.
    // Either way, each step also pages every rank's rows of it over this rank's keys, which `ContextStep` holds.
    // The caller sizes the pool for the rank's tokens.
    #[must_use]
    pub const fn with_context(mut self, split: ContextSplit) -> Self {
        self.context = Some(split);
        self
    }

    // Returns the rank whose tokens this table caches, and which rows it runs, in a context split.
    #[must_use]
    pub const fn context(&self) -> Option<ContextSplit> {
        self.context
    }

    // Returns how many of a sequence's first `length` tokens this table caches.
    fn cached(&self, length: i64) -> Result<i64> {
        self.context
            .map_or(Ok(length), |split| context_tokens(length, split.rank))
    }

    // Returns the slot `position` takes among the tokens this table caches, or `None` if another rank caches it.
    fn cached_slot(&self, position: i64) -> Result<Option<i64>> {
        let Some(split) = self.context else {
            return Ok(Some(position));
        };
        let (index, count) = rank_position(split.rank)?;
        Ok((position % count == index).then_some(position / count))
    }

    // Returns this table's rank when it runs only the tokens it caches.
    const fn own_rows_rank(&self) -> Option<Rank> {
        match self.context {
            Some(ContextSplit {
                rank,
                rows: ContextRows::Own,
            }) => Some(rank),
            _ => None,
        }
    }

    const fn pages_for(&self, tokens: i64) -> i64 {
        if tokens == 0 {
            0
        } else {
            (tokens - 1) / self.page_size + 1
        }
    }

    // Forgets every sequence and every indexed page, so the next step starts at position zero.
    // The cache keeps its contents, which the sequences' lengths hide.
    pub fn reset(&mut self) {
        self.pages.reset(self.pool);
        if let Some(index) = &mut self.index {
            *index = PrefixIndex::default();
        }

        for sequence in &mut self.sequences {
            *sequence = SequencePaging::default();
        }

        self.version += 1;
    }

    // Takes the longest run of indexed pages that starts `tokens` and leaves at least its last token out, for a sequence that holds nothing yet, and returns how many tokens they hold.
    // The sequence then continues after them; a table that doesn't share prefixes covers nothing.
    pub fn attach(&mut self, sequence: usize, tokens: &[i64]) -> Result<usize> {
        let Some(index) = &self.index else {
            return Ok(0);
        };

        let page_size =
            usize::try_from(self.page_size).map_err(|_| Error::out_of_range("page size"))?;
        let capacity = usize::try_from(self.capacity)
            .map_err(|_| Error::out_of_range("decoder cache capacity"))?;
        let paging = self
            .sequences
            .get_mut(sequence)
            .ok_or_else(|| Error::out_of_range("decoder sequence"))?;
        if paging.length != 0 || !paging.pages.is_empty() {
            return Err(Error::invalid_argument(
                "a sequence attaches cached pages only before its first step",
            ));
        }

        let limit = tokens.len().saturating_sub(1).min(capacity) / page_size;
        let mut parent = ROOT;
        for tokens in tokens.chunks_exact(page_size).take(limit) {
            let key = PageKey {
                parent,
                tokens: tokens.to_vec(),
            };
            let Some((page, id)) = index.find(&key) else {
                break;
            };
            self.pages.hold(page)?;
            paging.pages.push(page);
            paging.prefixes.push(id);
            parent = id;
        }

        let covered = paging.pages.len() * page_size;
        paging.length =
            i64::try_from(covered).map_err(|_| Error::out_of_range("decoder sequence length"))?;
        self.version += 1;
        Ok(covered)
    }

    // Forgets one sequence and returns its pages, so its row starts over at position zero and others can take them.
    // `tokens` are the sequence's tokens from the start, as far as the host knows them; a table that shares prefixes indexes each full page they cover before letting it go.
    pub fn release(&mut self, sequence: usize, tokens: &[i64]) -> Result<()> {
        let page_size =
            usize::try_from(self.page_size).map_err(|_| Error::out_of_range("page size"))?;
        let mut paging = mem::take(
            self.sequences
                .get_mut(sequence)
                .ok_or_else(|| Error::out_of_range("decoder sequence"))?,
        );
        if let Some(index) = &mut self.index {
            let length = usize::try_from(paging.length)
                .map_err(|_| Error::out_of_range("decoder sequence length"))?;
            let full = length.min(tokens.len()) / page_size;
            while paging.prefixes.len() < full {
                let start = paging.prefixes.len() * page_size;
                let tokens = &tokens[start..start + page_size];
                if tokens.iter().any(|&token| token < 0) {
                    break;
                }

                paging.name_next(index, tokens.to_vec());
            }
        }

        for &page in paging.pages.iter().rev() {
            let indexed = self
                .index
                .as_ref()
                .is_some_and(|index| index.contains(page));
            self.pages.drop_holder(page, indexed)?;
        }

        self.version += 1;
        Ok(())
    }

    // Shortens a sequence to `length` tokens, freeing the pages past it, as speculative decoding drops the tokens it rejected.
    pub fn truncate(&mut self, sequence: usize, length: i64) -> Result<()> {
        if self.shares_prefixes() {
            return Err(Error::invalid_argument(
                "a page table that shares prefixes doesn't truncate sequences",
            ));
        }

        let current = self
            .sequences
            .get(sequence)
            .ok_or_else(|| Error::out_of_range("decoder sequence"))?
            .length;
        if length < 0 || length > current {
            return Err(Error::out_of_range("decoder sequence length"));
        }

        let kept = usize::try_from(self.pages_for(self.cached(length)?))
            .map_err(|_| Error::out_of_range("decoder cache pages"))?;
        let paging = &mut self.sequences[sequence];
        for page in paging.pages.drain(kept..).rev() {
            self.pages.drop_holder(page, false)?;
        }

        paging.length = length;
        self.version += 1;
        Ok(())
    }

    // Returns the pages to copy so that each sequence holds what `parents[sequence]` holds, as beam search continues each row from its parent's: the parents' pages, and the pages they go to, in order.
    // A sequence must be as long as its parent; one that is its own parent copies nothing.
    pub fn parent_pages(&self, parents: &[usize]) -> Result<(Vec<i64>, Vec<i64>)> {
        if self.shares_prefixes() {
            return Err(Error::invalid_argument(
                "a page table that shares prefixes doesn't copy pages between sequences",
            ));
        }

        if parents.len() != self.sequences.len() {
            return Err(Error::invalid_argument("one parent per decoder sequence"));
        }

        let (mut from, mut to) = (Vec::new(), Vec::new());
        for (sequence, &parent) in parents.iter().enumerate() {
            if parent == sequence {
                continue;
            }

            let (own, theirs) = (
                &self.sequences[sequence],
                self.sequences
                    .get(parent)
                    .ok_or_else(|| Error::out_of_range("parent sequence"))?,
            );
            if own.length != theirs.length {
                return Err(Error::invalid_argument(
                    "a decoder sequence as long as its parent",
                ));
            }

            from.extend(&theirs.pages);
            to.extend(&own.pages);
        }
        Ok((from, to))
    }

    // Returns the pages a step can take: the empty ones and the evictable ones.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.pages.free()
    }

    // Returns how many more pages `sequence` takes to hold `added` more tokens.
    pub fn pages_needed(&self, sequence: usize, added: usize) -> Result<usize> {
        let paging = self
            .sequences
            .get(sequence)
            .ok_or_else(|| Error::out_of_range("decoder sequence"))?;
        let added = i64::try_from(added).map_err(|_| Error::out_of_range("step tokens"))?;
        let pages = usize::try_from(self.pages_for(self.cached(paging.length + added)?))
            .map_err(|_| Error::out_of_range("decoder cache pages"))?;
        Ok(pages.saturating_sub(paging.pages.len()))
    }

    // Returns the number of pages a cache needs.
    #[must_use]
    pub const fn page_count(&self) -> i64 {
        self.pool + 1
    }

    // Returns what a decoder's caches hold for this table.
    pub fn cache_size(&self) -> Result<CacheSize> {
        Ok(CacheSize {
            pages: self.page_count(),
            page_size: self.page_size(),
            sequences: i64::try_from(self.sequences.len())
                .map_err(|_| Error::out_of_range("sequences"))?,
            capacity: self.capacity,
            trail: 0,
        })
    }

    // Returns the length of a step's page table, which has room for every held page, an idle row's scratch page, and the scratch pages padding reads.
    // Sequences that share prefixes can list more pages than the pool holds, so their table has room for every sequence's capacity.
    pub fn table_length(&self) -> Result<i64> {
        let padding = (self.padding + self.page_size - 1) / self.page_size;
        let sequences =
            i64::try_from(self.sequences.len()).map_err(|_| Error::out_of_range("sequences"))?;
        let held = if self.shares_prefixes() {
            sequences
                .checked_mul((self.capacity - 1) / self.page_size + 1)
                .ok_or_else(|| Error::out_of_range("page table"))?
        } else {
            self.pool
        };
        Ok(held + sequences + padding)
    }

    // Returns where this table places tokens.
    //
    // # Errors
    //
    // Returns an error if the table's length overflows.
    pub fn layout(&self) -> Result<PageLayout> {
        Ok(PageLayout {
            sequences: self.sequences.len(),
            capacity: self.capacity,
            page_size: self.page_size,
            scratch_page: self.pool,
            table_length: self.table_length()?,
        })
    }

    // Returns the slots per page.
    #[must_use]
    pub const fn page_size(&self) -> i64 {
        self.page_size
    }

    // Returns the tokens per sequence the cache holds.
    #[must_use]
    pub const fn capacity(&self) -> i64 {
        self.capacity
    }

    // Returns the number of sequences.
    #[must_use]
    pub fn sequences(&self) -> usize {
        self.sequences.len()
    }

    // Returns how many rows a step of `tokens` takes: one per token, and one for each empty slice.
    fn step_tokens(tokens: &[&[i64]]) -> usize {
        tokens.iter().map(|tokens| tokens.len().max(1)).sum()
    }

    // Returns how many rows a step of `tokens` takes on this table's rank: `step_tokens`, or on a rank that runs its own rows, the most any rank of its group takes, one per token it runs and one for each sequence it runs none of, so every rank's step has one shape.
    pub fn step_rows(&self, tokens: &[&[i64]]) -> Result<usize> {
        let Some(rank) = self.own_rows_rank() else {
            return Ok(Self::step_tokens(tokens));
        };
        let (_, count) = rank_position(rank)?;
        let mut largest = 0;
        for owner in 0..count {
            largest = largest.max(self.owner_rows(tokens, owner, count)?);
        }
        usize::try_from(largest).map_err(|_| Error::out_of_range("step rows"))
    }

    // Returns how many rows rank `owner` of `count` runs of a step of `tokens`: one per token it caches, and one for each sequence it caches none of.
    fn owner_rows(&self, tokens: &[&[i64]], owner: i64, count: i64) -> Result<i64> {
        self.sequences
            .iter()
            .zip(tokens)
            .map(|(sequence, tokens)| {
                let added =
                    i64::try_from(tokens.len()).map_err(|_| Error::out_of_range("step tokens"))?;
                let owned = dealt(sequence.length + added, owner, count)
                    - dealt(sequence.length, owner, count);
                Ok(owned.max(1))
            })
            .sum()
    }

    // Plans the step that places `tokens`, one slice per sequence, which `commit` applies to the table.
    //
    // An empty slice holds a sequence or leaves a row idle: it takes one row, as a compiled step's shape requires, written to the scratch page, so it takes no page or slot, and its logits mean nothing.
    // A step that needs more pages than are free fails with `Error::CacheFull`.
    pub fn step(&self, device: Device, tokens: &[&[i64]]) -> Result<PlannedStep> {
        self.step_padded(device, tokens, self.step_rows(tokens)?)
    }

    // Plans the step `step` would, padded to `total` rows, so it fits a step compiled for that many.
    //
    // The padding follows the last sequence with tokens, as further queries of that sequence whose keys count toward its length in this step alone.
    // Causal attention keeps the sequence's own tokens from reading them, they write the scratch page, and the sequence's last row stays its last real token, so its logits are those of the unpadded step.
    // A rank that runs its own rows takes only the tokens it caches, a placeholder row for each sequence it holds none of, and its padding before every sequence's rows, as queries that see no key.
    pub fn step_padded(
        &self,
        device: Device,
        tokens: &[&[i64]],
        total: usize,
    ) -> Result<PlannedStep> {
        if tokens.len() != self.sequences.len() || tokens.iter().all(|tokens| tokens.is_empty()) {
            return Err(Error::invalid_argument(
                "decode step needs a slice for every sequence, and tokens in one",
            ));
        }

        let own_rank = self.own_rows_rank();
        let own_rows = own_rank.is_some();
        let rows = match own_rank {
            Some(rank) => {
                let (index, count) = rank_position(rank)?;
                usize::try_from(self.owner_rows(tokens, index, count)?)
                    .map_err(|_| Error::out_of_range("step rows"))?
            }
            None => Self::step_tokens(tokens),
        };
        if total < self.step_rows(tokens)? {
            return Err(Error::invalid_argument(
                "a decode step is padded to fewer rows than it has",
            ));
        }

        let padding =
            i64::try_from(total - rows).map_err(|_| Error::out_of_range("step padding"))?;
        if padding > self.padding {
            return Err(Error::invalid_argument(format!(
                "a decode step is padded by {padding} rows, past the {} its page table allows",
                self.padding
            )));
        }

        let padded = if own_rows {
            None
        } else {
            Some(
                tokens
                    .iter()
                    .rposition(|tokens| !tokens.is_empty())
                    .ok_or_else(|| Error::invalid_argument("decode step has no tokens"))?,
            )
        };

        let mut fresh = 0;
        for (sequence, tokens) in self.sequences.iter().zip(tokens) {
            let added =
                i64::try_from(tokens.len()).map_err(|_| Error::out_of_range("step tokens"))?;
            if sequence.length + added > self.capacity {
                return Err(Error::out_of_range("decoder cache capacity"));
            }

            let held = i64::try_from(sequence.pages.len())
                .map_err(|_| Error::out_of_range("step tokens"))?;
            fresh += (self.pages_for(self.cached(sequence.length + added)?) - held).max(0);
        }

        let fresh = usize::try_from(fresh).map_err(|_| Error::out_of_range("step tokens"))?;
        let mut free = self.pages.peek(fresh)?.into_iter();
        let mut flat = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut write_pages = Vec::with_capacity(total);
        let mut write_slots = Vec::with_capacity(total);
        let mut query_offsets = vec![0_i64];
        let mut last_rows = Vec::with_capacity(tokens.len());
        let mut real_tokens = Vec::with_capacity(tokens.len());
        let mut sequence_ids = Vec::with_capacity(total);
        let mut table = Vec::new();
        let mut page_offsets = vec![0_i64];
        let mut last_page_lengths = Vec::with_capacity(tokens.len());
        let mut taken = Vec::with_capacity(tokens.len());
        let mut held = Vec::with_capacity(tokens.len());
        let mut starts = Vec::with_capacity(tokens.len());
        if own_rows {
            for _ in 0..padding {
                flat.push(0);
                positions.push(0);
                write_pages.push(self.pool);
                write_slots.push(0);
            }
        }

        for (row, (sequence, tokens)) in self.sequences.iter().zip(tokens).enumerate() {
            let mut length = sequence.length;
            let mut own = sequence.pages.clone();
            let first = flat.len();
            starts.push(i64::try_from(first).map_err(|_| Error::out_of_range("step tokens"))?);
            for &token in *tokens {
                let slot = self.cached_slot(length)?;
                if slot.is_some() || !own_rows {
                    flat.push(token);
                    positions.push(length);
                    if let Some(slot) = slot {
                        let page = usize::try_from(slot / self.page_size)
                            .map_err(|_| Error::out_of_range("decoder cache page"))?;
                        if page == own.len() {
                            own.push(free.next().ok_or(Error::CacheFull)?);
                        }

                        write_pages.push(own[page]);
                        write_slots.push(slot % self.page_size);
                    } else {
                        write_pages.push(self.pool);
                        write_slots.push(length % self.page_size);
                    }
                }

                length += 1;
            }

            let real = flat.len() - first;
            if real == 0 {
                flat.push(0);
                positions.push(length.min(self.capacity - 1));
                write_pages.push(self.pool);
                write_slots.push(0);
            }

            let last =
                i64::try_from(flat.len()).map_err(|_| Error::out_of_range("step tokens"))? - 1;
            let mut keys = self.cached(length)?;
            if padded == Some(row) {
                for position in length..length + padding {
                    flat.push(0);
                    positions.push(position.min(self.capacity - 1));
                    write_pages.push(self.pool);
                    write_slots.push(position % self.page_size);
                }

                keys += padding;
            }

            let end = i64::try_from(flat.len()).map_err(|_| Error::out_of_range("step tokens"))?;
            sequence_ids.resize(
                flat.len(),
                i64::try_from(row).map_err(|_| Error::out_of_range("sequences"))?,
            );
            query_offsets.push(end);
            last_rows.push(last);
            real_tokens.push(i64::try_from(real).map_err(|_| Error::out_of_range("step tokens"))?);

            self.page_keys(&own, keys, &mut table, &mut last_page_lengths)?;
            page_offsets
                .push(i64::try_from(table.len()).map_err(|_| Error::out_of_range("page table"))?);
            held.push(own.clone());
            taken.push(own.split_off(sequence.pages.len()));
        }

        // Unused trailing entries keep the table's shape, so one compiled step serves every length.
        table.resize(
            usize::try_from(self.table_length()?).map_err(|_| Error::out_of_range("page table"))?,
            0,
        );
        let rows = |values: &[i64]| {
            i64::try_from(values.len()).map_err(|_| Error::out_of_range("step tensor"))
        };
        let (step_tokens, sequences, table_length) =
            (rows(&flat)?, rows(&last_rows)?, rows(&table)?);
        let mut packed = [
            flat,
            positions,
            write_pages,
            write_slots,
            query_offsets,
            page_offsets,
            table,
            last_page_lengths,
            last_rows,
            real_tokens,
            sequence_ids,
        ]
        .concat();
        if let Some(split) = self.context {
            packed.extend(self.context_parts(
                split,
                tokens,
                &held,
                &starts,
                step_tokens,
                table_length,
            )?);
        }

        let length = rows(&packed)?;
        let packed = Tensor::from_vec(device, Shape::create([length])?, packed)?;
        Ok(PlannedStep {
            step: DecodeStep::unpack(&packed, step_tokens, sequences, table_length, self.context)?,
            version: self.version,
            taken,
            tokens: tokens.iter().map(|tokens| tokens.to_vec()).collect(),
        })
    }

    // Pages every rank's rows of a step of `tokens` over this rank's keys, in the order `ContextStep` unpacks them.
    // Each rank's rows form a block of the shape's rows: its padding first, then for each sequence its tokens, or one placeholder row for a sequence it runs none of.
    // `held` lists each sequence's pages after the step, and `starts` its first row in this rank's step.
    fn context_parts(
        &self,
        split: ContextSplit,
        tokens: &[&[i64]],
        held: &[Vec<i64>],
        starts: &[i64],
        rows: i64,
        table: i64,
    ) -> Result<Vec<i64>> {
        let (index, count) = rank_position(split.rank)?;
        let sequences =
            i64::try_from(self.sequences.len()).map_err(|_| Error::out_of_range("sequences"))?;
        let shape = ContextShape::create(split, rows, sequences, table)?;
        let every = split.rows == ContextRows::Every;
        let length = |values: &[i64]| {
            i64::try_from(values.len()).map_err(|_| Error::out_of_range("context step tensor"))
        };
        let slot = |value: i64| {
            usize::try_from(value).map_err(|_| Error::out_of_range("context step row"))
        };
        let mut query_offsets = vec![0_i64];
        let mut page_offsets = vec![0_i64];
        let mut pages = Vec::new();
        let mut last_page_lengths = Vec::new();
        let mut keys = Vec::new();
        let mut gathered = Vec::new();
        let mut returns = vec![0_i64; slot(rows)?];
        for owner in 0..count {
            let padding = slot(shape.rows - self.owner_rows(tokens, owner, count)?)?;
            keys.extend(iter::repeat_n(0, padding));
            gathered.extend(iter::repeat_n(0, padding));
            for (sequence, (paging, tokens)) in self.sequences.iter().zip(tokens).enumerate() {
                let start = paging.length;
                let added = length(tokens)?;
                let owned = (start..start + added)
                    .filter(|position| position % count == owner)
                    .collect::<Vec<_>>();
                // The rank caches one of every `count` tokens, so its keys each row sees grow by one from row to row, up to those through its last, and the first rows may see none.
                let visible = if let Some(&last) = owned.last() {
                    self.cached(last + 1)?
                } else {
                    keys.push(0);
                    gathered.push(starts[sequence]);
                    0
                };
                for (seen, &position) in (visible - length(&owned)? + 1..).zip(&owned) {
                    let local = starts[sequence] + position - start;
                    if every {
                        returns[slot(local)?] = length(&keys)?;
                    }

                    gathered.push(if every { local } else { 0 });
                    keys.push(seen.max(0));
                }

                query_offsets.push(length(&keys)?);
                self.page_keys(&held[sequence], visible, &mut pages, &mut last_page_lengths)?;
                page_offsets.push(length(&pages)?);
            }
        }

        // Each rank's pairs take at most what one table does, so `N` tables hold them, and unused trailing entries keep the shape.
        let end = slot(count * table)?;
        if pages.len() > end {
            return Err(Error::out_of_range("a context step's page table"));
        }

        pages.resize(end, 0);

        let mut last_owned = Vec::with_capacity(self.sequences.len());
        for (paging, tokens) in self.sequences.iter().zip(tokens) {
            let added = length(tokens)?;
            last_owned.push(i64::from(
                added > 0 && (paging.length + added - 1) % count == index,
            ));
        }

        Ok([
            query_offsets,
            page_offsets,
            pages,
            last_page_lengths,
            keys,
            last_owned,
            gathered,
            returns,
        ]
        .concat())
    }

    // Appends the pages that hold a sequence's first `keys` keys, out of its pages `own`, and the length of the last.
    fn page_keys(
        &self,
        own: &[i64],
        keys: i64,
        pages: &mut Vec<i64>,
        last_page_lengths: &mut Vec<i64>,
    ) -> Result<()> {
        if keys == 0 {
            // An idle row, or a rank of a context split that caches none of the sequence's tokens, reads the scratch page, since every attention kernel takes a key.
            pages.push(self.pool);
            last_page_lengths.push(1);
            return Ok(());
        }

        let used = usize::try_from((keys - 1) / self.page_size + 1)
            .map_err(|_| Error::out_of_range("page table"))?;
        // Padding's keys past the sequence's own pages read the scratch page.
        let kept = used.min(own.len());
        pages.extend_from_slice(&own[..kept]);
        pages.extend(iter::repeat_n(self.pool, used - kept));
        last_page_lengths.push((keys - 1) % self.page_size + 1);
        Ok(())
    }

    // Applies a step this table planned, and returns it.
    // A plan made before the table last changed is refused.
    pub fn commit(&mut self, planned: PlannedStep) -> Result<DecodeStep> {
        if planned.version != self.version {
            return Err(Error::invalid_argument(
                "a decode step planned before its page table changed",
            ));
        }

        let page_size =
            usize::try_from(self.page_size).map_err(|_| Error::out_of_range("page size"))?;
        for ((paging, taken), tokens) in self
            .sequences
            .iter_mut()
            .zip(planned.taken)
            .zip(planned.tokens)
        {
            for &page in &taken {
                if self.pages.take(page)?
                    && let Some(index) = &mut self.index
                {
                    index.forget(page);
                }
            }

            paging.pages.extend(taken);
            paging.length +=
                i64::try_from(tokens.len()).map_err(|_| Error::out_of_range("step tokens"))?;
            if let Some(index) = &mut self.index {
                paging.extend_tail(index, page_size, &tokens);
            }
        }

        self.version += 1;
        Ok(planned.step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integers(tensor: &Tensor) -> Vec<i64> {
        tensor.to_vec::<i64>().unwrap()
    }

    fn take(table: &mut PageTable, tokens: &[&[i64]]) -> Result<DecodeStep> {
        let planned = table.step(Device::Cpu, tokens)?;
        table.commit(planned)
    }

    #[test]
    fn test_page_tables_give_each_sequence_its_own_pages_and_lengths() {
        let mut table = PageTable::create(2, 5, 2).unwrap();
        // Three pages each, and the scratch page.
        assert_eq!(table.page_count(), 7);
        let step = take(&mut table, &[&[1, 2, 3], &[4]]).unwrap();
        assert_eq!(integers(step.tokens()), [1, 2, 3, 4]);
        assert_eq!(integers(step.positions()), [0, 1, 2, 0]);
        assert_eq!(integers(step.last_rows()), [2, 3]);
        let paging = step.paging();
        assert_eq!(integers(paging.query_offsets), [0, 3, 4]);
        assert_eq!(integers(paging.page_offsets), [0, 2, 3]);
        assert_eq!(integers(paging.last_page_lengths), [1, 1]);
        // Pages are unique to their sequence, and the table's trailing entries pad it.
        let pages = integers(paging.pages);
        assert_eq!(pages.len(), 8);
        assert_ne!(pages[0], pages[1]);
        assert_ne!(pages[1], pages[2]);
        assert_eq!(integers(&step.write_slots), [0, 1, 0, 0]);
        assert_eq!(
            integers(&step.write_pages),
            [pages[0], pages[0], pages[1], pages[2]]
        );
    }

    #[test]
    fn test_a_padded_step_adds_rows_that_only_padding_reads() {
        let mut table = PageTable::create(2, 5, 2).unwrap().with_padding(6).unwrap();
        let scratch = table.layout().unwrap().scratch_page;
        // Three pages each, the idle rows' scratch page, and three for padding.
        assert_eq!(table.table_length().unwrap(), 6 + 2 + 3);
        let planned = table
            .step_padded(Device::Cpu, &[&[1, 2, 3], &[4]], 8)
            .unwrap();
        let step = table.commit(planned).unwrap();
        assert_eq!(integers(step.tokens()), [1, 2, 3, 4, 0, 0, 0, 0]);
        // Padding's positions stop at the last the tables hold.
        assert_eq!(integers(step.positions()), [0, 1, 2, 0, 1, 2, 3, 4]);
        assert_eq!(integers(step.last_rows()), [2, 3]);
        assert_eq!(integers(step.real_tokens()), [3, 1]);
        assert_eq!(integers(step.sequence_ids()), [0, 0, 0, 1, 1, 1, 1, 1]);
        let paging = step.paging();
        assert_eq!(integers(paging.query_offsets), [0, 3, 8]);
        // The second sequence's five keys take its own page and two scratch pages.
        assert_eq!(integers(paging.page_offsets), [0, 2, 5]);
        let pages = integers(paging.pages);
        assert_eq!(pages[3..5], [scratch, scratch]);
        assert_eq!(integers(paging.last_page_lengths), [1, 1]);
        assert_eq!(integers(&step.write_pages)[4..], [scratch; 4]);
        assert_eq!(integers(&step.write_slots)[4..], [1, 0, 1, 0]);

        // The padding took no capacity, so the next step continues each sequence.
        let step = take(&mut table, &[&[5], &[6]]).unwrap();
        assert_eq!(integers(step.positions()), [3, 1]);
    }

    #[test]
    fn test_padding_stays_within_what_the_table_allows() {
        let mut table = PageTable::create(1, 8, 2).unwrap().with_padding(2).unwrap();
        assert!(table.step_padded(Device::Cpu, &[&[1, 2]], 1).is_err());
        assert!(table.step_padded(Device::Cpu, &[&[1, 2]], 5).is_err());
        let planned = table.step_padded(Device::Cpu, &[&[1, 2]], 4).unwrap();
        let step = table.commit(planned).unwrap();
        assert_eq!(integers(step.last_rows()), [1]);
        assert_eq!(integers(step.paging().query_offsets), [0, 4]);
    }

    #[test]
    fn test_page_tables_refuse_tokens_past_capacity_and_start_over_after_reset() {
        let mut table = PageTable::create(1, 2, 2).unwrap();
        take(&mut table, &[&[1, 2]]).unwrap();
        assert!(take(&mut table, &[&[3]]).is_err());
        table.reset();
        let step = take(&mut table, &[&[3]]).unwrap();
        assert_eq!(integers(step.positions()), [0]);
    }

    #[test]
    fn test_page_tables_refuse_steps_without_a_slice_per_sequence_or_any_token() {
        let mut table = PageTable::create(2, 2, 2).unwrap();
        assert!(take(&mut table, &[&[1]]).is_err());
        assert!(take(&mut table, &[&[], &[]]).is_err());
    }

    // A later sequence over capacity must not leave an earlier one ahead of its cache, and a plan changes nothing until it is committed.
    #[test]
    fn test_a_refused_step_leaves_every_sequence_where_it_was() {
        let mut table = PageTable::create(2, 2, 2).unwrap();
        take(&mut table, &[&[1], &[2, 3]]).unwrap();
        assert!(take(&mut table, &[&[4], &[5]]).is_err());
        let dropped = table.step(Device::Cpu, &[&[4], &[]]).unwrap();
        let step = take(&mut table, &[&[4], &[]]).unwrap();
        assert_eq!(integers(step.positions())[0], 1);
        // A plan from before the table changed is refused.
        assert!(table.commit(dropped).is_err());
    }

    #[test]
    fn test_a_held_sequence_takes_one_row_and_no_capacity() {
        let mut table = PageTable::create(2, 3, 2).unwrap();
        take(&mut table, &[&[1, 2], &[3]]).unwrap();
        for _ in 0..4 {
            let step = take(&mut table, &[&[], &[4]]);
            // The second sequence runs out, and the held one never does.
            if let Ok(step) = step {
                assert_eq!(integers(step.last_rows()), [0, 1]);
                assert_eq!(integers(step.real_tokens()), [0, 1]);
                assert_eq!(integers(step.positions())[0], 2);
                assert_eq!(integers(step.paging().last_page_lengths)[0], 2);
                // It writes to the scratch page, and takes nothing.
                assert_eq!(integers(&step.write_pages)[0], 4);
            }
        }
        // It resumes at the slot it was holding.
        let step = take(&mut table, &[&[9], &[]]).unwrap();
        assert_eq!(integers(step.positions()), [2, 2]);
    }

    // A hold at a page boundary must not take a page the running sequences need.
    #[test]
    fn test_holding_takes_no_page() {
        let mut table = PageTable::create_shared(2, 8, 2, 4).unwrap();
        take(&mut table, &[&[1, 2], &[3]]).unwrap();
        assert_eq!(table.free_pages(), 0);
        let step = take(&mut table, &[&[], &[4]]).unwrap();
        assert_eq!(table.free_pages(), 0);
        assert_eq!(integers(&step.write_pages)[0], 2);
    }

    #[test]
    fn test_a_released_sequence_starts_over_and_its_pages_serve_another() {
        let mut table = PageTable::create_shared(2, 8, 2, 4).unwrap();
        let first = take(&mut table, &[&[1, 2, 3], &[]]).unwrap();
        let taken = integers(first.paging().pages)[..2].to_vec();
        assert_eq!(table.free_pages(), 0);
        // Nothing is left for the other row until the first lets go.
        assert!(take(&mut table, &[&[], &[5]]).is_err());
        table.release(0, &[]).unwrap();
        assert_eq!(table.free_pages(), 2);
        let step = take(&mut table, &[&[], &[5]]).unwrap();
        assert_eq!(integers(step.positions()), [0, 0]);
        assert!(taken.contains(&integers(&step.write_pages)[1]));
        // The idle row reads the scratch page, and the running one its own.
        let paging = step.paging();
        assert_eq!(integers(paging.pages)[0], 2);
        assert_eq!(integers(paging.page_offsets), [0, 1, 2]);
        assert_eq!(integers(paging.last_page_lengths), [1, 1]);
        assert!(table.release(2, &[]).is_err());

        // With shared prefixes, a released sequence's full pages stay indexed for the next sequence that starts alike.
        let mut table = PageTable::create_shared(2, 8, 2, 8)
            .unwrap()
            .with_shared_prefixes();
        let step = take(&mut table, &[&[1, 2, 3, 4, 5], &[]]).unwrap();
        let written = integers(&step.write_pages);
        let (first, second) = (written[0], written[2]);
        assert_eq!(table.free_pages(), 1);
        // A hit leaves the prompt's last token to compute, so a prompt of two full pages attaches only the first.
        assert_eq!(table.attach(1, &[1, 2, 3, 4]).unwrap(), 2);
        table.release(1, &[]).unwrap();
        assert_eq!(table.attach(1, &[1, 2, 3, 4, 9]).unwrap(), 4);
        // Shared pages take nothing more from the pool.
        assert_eq!(table.free_pages(), 1);
        let step = take(&mut table, &[&[], &[9]]).unwrap();
        assert_eq!(integers(step.positions()), [5, 4]);
        let paging = step.paging();
        assert_eq!(integers(paging.page_offsets), [0, 3, 6]);
        assert_eq!(integers(paging.pages)[3..5], [first, second]);
        assert_eq!(table.free_pages(), 0);
        assert!(matches!(
            take(&mut table, &[&[6, 7], &[]]),
            Err(Error::CacheFull)
        ));
        // The partial pages go back empty, and the shared ones become evictable once neither sequence holds them.
        table.release(0, &[1, 2, 3, 4, 5]).unwrap();
        table.release(1, &[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(table.free_pages(), 4);

        // Two sequences that fill a page with the same tokens in one step keep the first one's page indexed.
        let step = take(&mut table, &[&[7, 8], &[7, 8]]).unwrap();
        let written = integers(&step.write_pages);
        assert_ne!(written[0], written[2]);
        table.release(1, &[7, 8]).unwrap();
        assert_eq!(table.attach(1, &[7, 8, 0]).unwrap(), 2);
        let step = take(&mut table, &[&[], &[0]]).unwrap();
        assert_eq!(integers(step.paging().pages)[1], written[0]);

        // Once no page is empty, a step evicts the page released longest ago, and the index forgets it.
        table.release(1, &[7, 8, 0]).unwrap();
        take(&mut table, &[&[], &[5, 5]]).unwrap();
        let step = take(&mut table, &[&[], &[5, 5]]).unwrap();
        assert_eq!(integers(&step.write_pages)[2], second);
        table.release(1, &[]).unwrap();
        assert_eq!(table.attach(1, &[1, 2, 3, 4, 0]).unwrap(), 2);
    }

    // A later sequence that overruns the pool must not leave an earlier one holding pages it never wrote.
    #[test]
    fn test_a_step_that_overruns_the_pool_changes_nothing() {
        let mut table = PageTable::create_shared(2, 8, 2, 2).unwrap();
        assert!(matches!(
            take(&mut table, &[&[1, 2], &[3]]),
            Err(Error::CacheFull)
        ));
        assert_eq!(table.free_pages(), 1);
        let step = take(&mut table, &[&[1, 2], &[]]).unwrap();
        assert_eq!(integers(step.positions()), [0, 1, 0]);
    }

    #[test]
    fn test_a_full_sequence_holds_in_its_last_slot() {
        let mut table = PageTable::create(2, 2, 2).unwrap();
        take(&mut table, &[&[1, 2], &[3]]).unwrap();
        let step = take(&mut table, &[&[], &[4]]).unwrap();
        assert_eq!(integers(step.positions()), [1, 1]);
        assert_eq!(integers(step.paging().last_page_lengths), [2, 2]);
    }
}
