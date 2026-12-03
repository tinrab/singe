mod common;

use std::mem;

use singe_cuda::{graph::GraphInstantiateFlags, memory::DeviceMemory, stream::StreamCaptureMode};
use singe_nccl::{collective::CollectiveOptions, group, types::ReductionOperator};

use crate::common::{check_all_equal, create_rank_contexts, rank_indexed_values};

const REPLAYS: i32 = 3;

const ELEMENT_COUNT: usize = 16;

fn main() -> anyhow::Result<()> {
    let group = create_rank_contexts(2)?;
    let ranks: Vec<_> = group.ranks().collect();
    let rank_count = group.rank_count();
    let peer_pairs: Vec<_> = (0..rank_count)
        .map(|index| {
            Ok((
                i32::try_from((index + 1) % rank_count)?,
                i32::try_from((index + rank_count - 1) % rank_count)?,
            ))
        })
        .collect::<anyhow::Result<_>>()?;

    let mut send_buffers = Vec::with_capacity(rank_count);
    let mut recv_buffers = Vec::with_capacity(rank_count);

    for rank in &ranks {
        rank.bind()?;
        send_buffers.push(DeviceMemory::from_slice(
            rank.communicator().cuda_context(),
            &rank_indexed_values(rank.id().get(), ELEMENT_COUNT),
        )?);
        recv_buffers.push(DeviceMemory::<f32>::create_uninit(
            rank.communicator().cuda_context(),
            ELEMENT_COUNT,
        )?);
    }

    // SAFETY: the example keeps these buffers alive and synchronizes before reading the results.
    unsafe {
        group.completed_group(|| {
            for (((index, rank), send), (send_peer, recv_peer)) in ranks
                .iter()
                .enumerate()
                .zip(&send_buffers)
                .zip(peer_pairs.iter().copied())
            {
                rank.communicator()
                    .send_async(send.view(), send_peer, rank.stream())?;
                rank.communicator().recv_async(
                    recv_buffers[index].output(),
                    recv_peer,
                    rank.stream(),
                )?;
            }
            Ok(())
        })
    }?;

    // SAFETY: all point-to-point receives completed and filled their entire buffers.
    let recv_buffers: Vec<_> = recv_buffers
        .into_iter()
        .map(|buffer| unsafe { buffer.assume_init() })
        .collect();

    for (index, (rank, recv)) in ranks.iter().zip(&recv_buffers).enumerate() {
        let peer = i32::try_from((index + rank_count - 1) % rank_count)?;
        let expected = rank_indexed_values(peer, ELEMENT_COUNT);
        rank.bind()?;
        let actual = recv.copy_to_host_vec()?;
        check_all_equal(&actual, &expected, &format!("rank {index} sendrecv"))?;
    }

    println!("ring send/recv succeeded across {rank_count} rank(s)");

    let mut recv_buffers: Vec<_> = recv_buffers
        .into_iter()
        .map(DeviceMemory::into_uninit)
        .collect();
    let mut sum_buffers = Vec::with_capacity(rank_count);
    for rank in &ranks {
        sum_buffers.push(DeviceMemory::<f32>::create_uninit(
            rank.communicator().cuda_context(),
            ELEMENT_COUNT,
        )?);
    }

    for rank in &ranks {
        rank.bind()?;
        rank.stream().begin_capture(StreamCaptureMode::Relaxed)?;
    }

    // SAFETY: every buffer outlives the graphs' launches, which the loop below synchronizes before reading.
    let captured = unsafe {
        group::start().and_then(|()| {
            for (index, rank) in ranks.iter().enumerate() {
                let (send_peer, recv_peer) = peer_pairs[index];
                let communicator = rank.communicator();
                communicator.all_reduce_async(
                    send_buffers[index].view(),
                    sum_buffers[index].output(),
                    ReductionOperator::Sum,
                    &CollectiveOptions::default(),
                    rank.stream(),
                )?;
                communicator.send_async(send_buffers[index].view(), send_peer, rank.stream())?;
                communicator.recv_async(recv_buffers[index].output(), recv_peer, rank.stream())?;
            }
            group::end()
        })
    };
    let graphs = ranks
        .iter()
        .map(|rank| {
            rank.bind()?;
            Ok(rank.stream().end_capture()?)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    captured?;
    let executables = graphs
        .iter()
        .map(|graph| graph.instantiate(GraphInstantiateFlags::empty()))
        .collect::<Result<Vec<_>, _>>()?;

    for replay in 1..=REPLAYS {
        let shift = |rank: i32| rank + 10 * replay;
        for (rank, send) in ranks.iter().zip(&mut send_buffers) {
            rank.bind()?;
            send.copy_from_host(&rank_indexed_values(shift(rank.id().get()), ELEMENT_COUNT))?;
        }

        for (rank, executable) in ranks.iter().zip(&executables) {
            rank.bind()?;
            // SAFETY: the graph's buffers outlive the launch, which is synchronized below before any buffer changes.
            unsafe { executable.launch_async(rank.stream()) }?;
        }

        let shifted_sum = (0..rank_count)
            .map(|rank| Ok(shift(i32::try_from(rank)?) as f32 * 1000.0))
            .sum::<anyhow::Result<f32>>()?;
        let expected_sum: Vec<_> = (0..ELEMENT_COUNT)
            .map(|index| (index as f32).mul_add(rank_count as f32, shifted_sum))
            .collect();
        for rank in &ranks {
            rank.bind()?;
            rank.stream().synchronize()?;
        }

        // SAFETY: the replay completed, and its all-reduce and receive wrote every element.
        let (sums, received): (Vec<_>, Vec<_>) = unsafe {
            (
                mem::take(&mut sum_buffers)
                    .into_iter()
                    .map(|buffer| buffer.assume_init())
                    .collect(),
                mem::take(&mut recv_buffers)
                    .into_iter()
                    .map(|buffer| buffer.assume_init())
                    .collect(),
            )
        };
        for (index, rank) in ranks.iter().enumerate() {
            rank.bind()?;
            let label = format!("rank {index} replay {replay}");
            check_all_equal(
                &sums[index].copy_to_host_vec()?,
                &expected_sum,
                &format!("{label} all-reduce"),
            )?;
            let peer = i32::try_from((index + rank_count - 1) % rank_count)?;
            check_all_equal(
                &received[index].copy_to_host_vec()?,
                &rank_indexed_values(shift(peer), ELEMENT_COUNT),
                &format!("{label} sendrecv"),
            )?;
        }

        // The graphs keep writing the same allocations, which only change type here.
        sum_buffers = sums.into_iter().map(DeviceMemory::into_uninit).collect();
        recv_buffers = received
            .into_iter()
            .map(DeviceMemory::into_uninit)
            .collect();
    }

    println!(
        "a captured all-reduce and ring send/recv replayed {REPLAYS} times across {rank_count} rank(s)"
    );

    drop(executables);
    drop(graphs);
    drop(sum_buffers);
    drop(recv_buffers);
    drop(send_buffers);
    Ok(group.destroy()?)
}
