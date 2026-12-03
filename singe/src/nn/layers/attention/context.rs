use std::f64::consts::LN_2;

use crate::{
    data_type::DataType,
    distributed::Rank,
    error::{Error, Result},
    graph::capture,
    nn::{AttentionInput, DecodeStep, KvCache},
    shape::Shape,
    tensor::{AttentionOptions, Paging, Tensor},
    utility::to_i64,
};

// A base-two log-sum-exp below any a row with keys has, which stands for a part with no keys, since negative infinity would make the merge subtract it from itself.
const NO_KEYS: f32 = -1.0e30;

// Attends a context split's step on `rank`: the queries `[T, H, D]` over the rank's own cached tokens from before the step, merged with the other ranks' by log-sum-exp, then with the step's own keys and values `[T, G, D]`, which every rank holds.
// It is vLLM's decode context parallelism (`_forward_with_dcp`), without the tensor parallelism vLLM runs it beside.
pub fn attend(
    input: &AttentionInput<'_, KvCache>,
    rank: Rank,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    bias: Option<&Tensor>,
    options: AttentionOptions,
) -> Result<Tensor> {
    if options.window.is_some() || bias.is_some() {
        return Err(Error::invalid_argument(
            "sliding-window or relative-position attention over a cache split by tokens",
        ));
    }

    // Every cached token precedes every query of its sequence, so the prefix needs no mask.
    let step = input.step;
    let (prefix, prefix_lse) = query.paged_attention(
        input.cache.keys(),
        input.cache.values(),
        step.paging(),
        None,
        AttentionOptions {
            causal: false,
            ..options
        },
    )?;
    let prefix_lse = without_empty_prefixes(&prefix_lse, step, rank)?;
    let (prefix, prefix_lse) = merge_ranks(&prefix, &prefix_lse, rank)?;
    let (own, own_lse) = attend_own(query, key, value, step, options)?;
    let weights = shares(&Tensor::stack(&[prefix_lse, own_lse], 0)?)?.0;
    let weighted = |part: &Tensor, index: i64| -> Result<Tensor> {
        part.cast(DataType::F32)?
            .mul(&weights.select(0, index)?.unsqueeze(-1)?)
    };
    weighted(&prefix, 0)?
        .add(&weighted(&own, 1)?)?
        .cast(query.data_type())
}

// Gives the rows of each sequence this rank caches none of the earlier tokens of no weight: their paging reads the scratch page, since every attention kernel takes a key.
// Token `t` is cached on rank `t mod N`, so a rank holds a sequence's earlier tokens once the step starts past its index.
fn without_empty_prefixes(lse: &Tensor, step: &DecodeStep, rank: Rank) -> Result<Tensor> {
    let device = lse.device();
    let first_rows = step
        .paging()
        .query_offsets
        .narrow(0, 0, extent(step.last_rows())?)?;
    let starts = step
        .positions()
        .index_select(0, &first_rows)?
        .index_select(0, step.sequence_ids())?;
    let index = capture::scalar(device, to_i64(rank.index, "rank")?)?;
    let floor = capture::scalar(device, NO_KEYS)?;
    Tensor::where_select(
        &starts.greater(&index)?.unsqueeze(-1)?,
        &lse.maximum(&floor)?,
        &floor,
    )
}

// Merges each rank's partial attention over its own tokens, `[T, H, D]` with base-two log-sum-exps `[T, H]`, as vLLM's `cp_lse_ag_out_ar` does: an all-gather of the log-sum-exps, then an all-reduce of the outputs each rank weighs by its share.
// Returns the merged output in `F32` and its log-sum-exp.
fn merge_ranks(output: &Tensor, lse: &Tensor, rank: Rank) -> Result<(Tensor, Tensor)> {
    let lses = lse.unsqueeze(0)?.all_gather(rank.group, 0)?;
    let (weights, merged) = shares(&lses)?;
    let weight = weights.select(0, to_i64(rank.index, "rank")?)?;
    let output = output
        .cast(DataType::F32)?
        .mul(&weight.unsqueeze(-1)?)?
        .all_reduce(rank.group)?;
    Ok((output, merged))
}

// Returns each part's weight in the merge of parts with base-two log-sum-exps `[N, T, H]`, which sum to one per row, and the merged log-sum-exp `[T, H]`.
fn shares(lses: &Tensor) -> Result<(Tensor, Tensor)> {
    let natural = lses.mul_scalar(LN_2)?;
    let total = natural.logsumexp(&[0], false)?;
    let weights = natural.sub(&total.unsqueeze(0)?)?.exp()?;
    Ok((weights, total.div_scalar(LN_2)?))
}

// Attends the step's queries causally over the step's own keys and values, read as a cache of one-slot pages in step order, so each sequence's pages are its rows.
fn attend_own(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    step: &DecodeStep,
    options: AttentionOptions,
) -> Result<(Tensor, Tensor)> {
    let device = query.device();
    let (rows, sequences) = (extent(query)?, extent(step.last_rows())?);
    let pages = capture::literal(device, |device| {
        Tensor::from_vec(device, Shape::create([rows])?, (0..rows).collect())
    })?;
    let last_page_lengths = capture::literal(device, |device| {
        Tensor::from_vec(
            device,
            Shape::create([sequences])?,
            vec![1_i64; usize::try_from(sequences).map_err(|_| Error::out_of_range("sequences"))?],
        )
    })?;
    let offsets = step.paging().query_offsets;
    query.paged_attention(
        &key.unsqueeze(1)?,
        &value.unsqueeze(1)?,
        Paging {
            query_offsets: offsets,
            page_offsets: offsets,
            pages: &pages,
            last_page_lengths: &last_page_lengths,
        },
        None,
        options,
    )
}

fn extent(tensor: &Tensor) -> Result<i64> {
    tensor
        .shape()
        .dimensions()
        .first()
        .copied()
        .ok_or_else(|| Error::invalid_argument("a decode step tensor without rows"))
}
