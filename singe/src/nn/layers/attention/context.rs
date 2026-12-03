use std::f64::consts::LN_2;

use crate::{
    data_type::DataType,
    error::{Error, Result},
    graph::capture,
    nn::{AttentionInput, ContextRows, ContextStep, KvCache},
    tensor::{AttentionOptions, Tensor},
    utility::to_i64,
};

// A base-two log-sum-exp below any a row with keys has, which stands for a part with no keys, since negative infinity would make the merge subtract it from itself.
const NO_KEYS: f32 = -1.0e30;

// Attends a context split's step, `query` `[T, H, D]`, after the step's keys and values went into the cache of the rank that caches each token.
// Every rank attends every rank's rows over its own cached tokens, as `ContextStep::paging` lays them out, and the ranks merge their parts by log-sum-exp.
// A rank that runs its own rows gathers the others' queries and gets back its own rows' sums, by a reduce-scatter; with every row on every rank, each rank picks the rows out of its step and the sums come back to all.
pub fn attend(
    input: &AttentionInput<'_, KvCache>,
    context: &ContextStep,
    query: &Tensor,
    bias: Option<&Tensor>,
    options: AttentionOptions,
) -> Result<Tensor> {
    if options.window.is_some() || bias.is_some() {
        return Err(Error::invalid_argument(
            "sliding-window or relative-position attention over a cache split by tokens",
        ));
    }

    let split = context.split();
    let group = split.rank.group;
    let gathered = match split.rows {
        ContextRows::Own => query.all_gather(group, 0)?,
        ContextRows::Every => query.index_select(0, context.rows())?,
    };
    let (output, lse) = gathered.paged_attention(
        input.cache.keys(),
        input.cache.values(),
        context.paging(),
        None,
        AttentionOptions {
            causal: true,
            ..options
        },
    )?;

    // A row that sees none of this rank's keys reads the scratch page or nothing, so it takes no part in the merge.
    let device = lse.device();
    let floor = capture::scalar(device, NO_KEYS)?;
    let none = capture::scalar(device, 0_i64)?;
    let lse = Tensor::where_select(
        &context.keys().greater(&none)?.unsqueeze(-1)?,
        &lse.maximum(&floor)?,
        &floor,
    )?;
    let lses = lse.unsqueeze(0)?.all_gather(group, 0)?;
    let weight = shares(&lses)?.select(0, to_i64(split.rank.index, "rank")?)?;
    let weighted = output.cast(DataType::F32)?.mul(&weight.unsqueeze(-1)?)?;
    let merged = match split.rows {
        ContextRows::Own => weighted.reduce_scatter(group, 0)?,
        ContextRows::Every => weighted
            .all_reduce(group)?
            .index_select(0, context.returns())?,
    };
    merged.cast(query.data_type())
}

// Returns each part's weight in the merge of parts with base-two log-sum-exps `[N, R, H]`, which sum to one per row, as vLLM's `cp_lse_ag_out_ar` weighs them.
fn shares(lses: &Tensor) -> Result<Tensor> {
    let natural = lses.mul_scalar(LN_2)?;
    let total = natural.logsumexp(&[0], false)?;
    natural.sub(&total.unsqueeze(0)?)?.exp()
}
