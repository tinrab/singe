//! Run causal ring attention on emulated GPUs, compiled from `kernels/ring_attention.cu`.
//! The sequence is split zigzag into twice as many chunks as ranks: rank `r` holds chunk `r` and its mirror from the end, so every rank does the same causal work.
//! Each step attends to one rank's keys and values, while a second stream passes them on around the ring with grouped `ncclSend` and `ncclRecv`.
//!
//! Pass the number of GPUs as the first argument, or set `SINGE_EMULATOR` to `gpu:` and a count to run on virtual GPUs instead; the default is 4.

use std::env;

use singe_cuda::{
    device::Device,
    dim::Dim3,
    event::{Event, EventFlags, EventRecordFlags, EventWaitFlags},
    jit::JitOptions,
    memory::DeviceMemory,
    module::{KernelParameters, LaunchConfig, ModuleImage},
    stream::StreamOptions,
    view::DeviceOutputView,
};
use singe_nccl::{group::Group, local::LocalCommunicatorGroup};
use singe_ptx::emulator::{EmulatorOptions, Topology};

const PTX: &str = include_str!("kernels/ring_attention.ptx");
const CHUNK: usize = 8;
const DIM: usize = 16;
const THREADS: u32 = 64;
const TOLERANCE: f32 = 1e-4;

fn main() -> anyhow::Result<()> {
    run().map_err(|error| match singe_cuda_emulator::last_fault() {
        Some(fault) => error.context(format!("emulator fault: {fault}")),
        None => error,
    })
}

fn tensor(length: usize, seed: usize) -> Vec<f32> {
    (0..length * DIM)
        .map(|index| ((index * (2 * seed + 5) + seed) % 17) as f32 / 8.0 - 1.0)
        .collect()
}

fn causal_attention(queries: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let scale = (DIM as f32).sqrt().recip();
    let mut outputs = Vec::with_capacity(queries.len());
    for (query, row) in queries.as_chunks::<DIM>().0.iter().enumerate() {
        let scores: Vec<f32> = keys
            .as_chunks::<DIM>()
            .0
            .iter()
            .take(query + 1)
            .map(|key| row.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale)
            .collect();
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| (score - maximum).exp()).collect();
        let sum: f32 = weights.iter().sum();
        for d in 0..DIM {
            let weighted: f32 = weights
                .iter()
                .enumerate()
                .map(|(key, weight)| weight * values[key * DIM + d])
                .sum();
            outputs.push(weighted / sum);
        }
    }
    outputs
}

fn run() -> anyhow::Result<()> {
    if !singe_cuda_emulator::install_from_env()? {
        let count: usize = env::args().nth(1).map_or(Ok(4), |count| count.parse())?;
        singe_cuda_emulator::install(EmulatorOptions {
            topology: Topology::node(count),
            ..Default::default()
        })?;
    }

    let devices: Vec<Device> = (0..Device::count()?).map(Device::new).collect();
    let group = LocalCommunicatorGroup::create(&devices)?;
    let ranks: Vec<_> = group.ranks().collect();
    let count = ranks.len();
    let length = 2 * count * CHUNK;
    let rows = 2 * CHUNK;
    let queries = tensor(length, 1);
    let keys = tensor(length, 2);
    let values = tensor(length, 3);
    let starts = |rank: usize| [rank * CHUNK, (2 * count - 1 - rank) * CHUNK];
    let local = |tensor: &[f32], rank: usize| {
        starts(rank)
            .iter()
            .flat_map(|&start| &tensor[start * DIM..(start + CHUNK) * DIM])
            .copied()
            .collect::<Vec<f32>>()
    };

    let mut local_queries = Vec::with_capacity(count);
    let mut key_values = Vec::with_capacity(count);
    let mut maximums = Vec::with_capacity(count);
    let mut sums = Vec::with_capacity(count);
    let mut outputs = Vec::with_capacity(count);
    let mut streams = Vec::with_capacity(count);
    let mut modules = Vec::with_capacity(count);
    for (index, rank) in ranks.iter().enumerate() {
        rank.bind()?;
        let context = rank.communicator().cuda_context();
        let mut key_value = local(&keys, index);
        key_value.extend(local(&values, index));
        local_queries.push(DeviceMemory::from_slice(context, &local(&queries, index))?);
        key_values.push([
            DeviceMemory::from_slice(context, &key_value)?,
            DeviceMemory::<f32>::zeroed(context, key_value.len())?,
        ]);
        maximums.push(DeviceMemory::from_slice(
            context,
            &vec![f32::NEG_INFINITY; rows],
        )?);
        sums.push(DeviceMemory::<f32>::zeroed(context, rows)?);
        outputs.push(DeviceMemory::<f32>::zeroed(context, rows * DIM)?);
        streams.push(context.create_stream(StreamOptions::default())?);
        modules.push(context.load_module(
            &ModuleImage::from_ptx(PTX.as_bytes())?,
            JitOptions::default(),
        )?);
    }

    let row_count = u32::try_from(rows)?;
    let attend_config = LaunchConfig::create(
        Dim3::new(row_count.div_ceil(THREADS), 1, 1),
        Dim3::new(THREADS, 1, 1),
        0,
    )?;
    let scale = (DIM as f32).sqrt().recip();
    let mut computed: Vec<Event> = Vec::new();
    let mut received: Vec<Event> = Vec::new();
    for step in 0..count {
        let current = step % 2;
        let mut arrivals = Vec::new();
        if step + 1 < count {
            // The receive overwrites the keys and values the previous step attended to.
            for ((rank, stream), done) in ranks.iter().zip(&streams).zip(&computed) {
                rank.bind()?;
                stream.wait_event(done, EventWaitFlags::DEFAULT)?;
            }

            let exchange = Group::start()?;
            for (index, ((rank, stream), [first, second])) in ranks
                .iter()
                .zip(&streams)
                .zip(key_values.iter_mut())
                .enumerate()
            {
                let (send, receive) = if current == 0 {
                    (first, second)
                } else {
                    (second, first)
                };
                let next = i32::try_from((index + 1) % count)?;
                let previous = i32::try_from((index + count - 1) % count)?;
                // SAFETY: both buffers stay alive until the group synchronizes, and the events order every kernel that reads them.
                unsafe {
                    rank.communicator().send_async(send.view(), next, stream)?;
                    rank.communicator().recv_async(
                        DeviceOutputView::from_output(receive),
                        previous,
                        stream,
                    )?;
                }
            }

            exchange.end()?;
            for (rank, stream) in ranks.iter().zip(&streams) {
                rank.bind()?;
                let event = rank
                    .communicator()
                    .cuda_context()
                    .create_event(EventFlags::DISABLE_TIMING)?;
                event.record(stream, EventRecordFlags::DEFAULT)?;
                arrivals.push(event);
            }
        }

        let mut finished = Vec::with_capacity(count);
        for (index, rank) in ranks.iter().enumerate() {
            rank.bind()?;
            if let Some(arrived) = received.get(index) {
                rank.stream().wait_event(arrived, EventWaitFlags::DEFAULT)?;
            }

            let [query_first, query_second] = starts(index);
            let [key_first, key_second] = starts((index + count - step) % count);
            let mut parameters = KernelParameters::default();
            parameters
                .device_input(&local_queries[index])
                .device_input(&key_values[index][current])
                .device_slice_mut(&mut maximums[index])
                .device_slice_mut(&mut sums[index])
                .device_slice_mut(&mut outputs[index])
                .owned_arg(i32::try_from(CHUNK)?)
                .owned_arg(i32::try_from(DIM)?)
                .owned_arg(i32::try_from(query_first)?)
                .owned_arg(i32::try_from(query_second)?)
                .owned_arg(i32::try_from(key_first)?)
                .owned_arg(i32::try_from(key_second)?)
                .owned_arg(scale);
            // SAFETY: the buffers hold the rank's two chunks and stay alive until the group synchronizes.
            unsafe {
                modules[index].function("attend")?.launch_async(
                    &attend_config,
                    &mut parameters,
                    rank.stream(),
                )?;
            }

            let event = rank
                .communicator()
                .cuda_context()
                .create_event(EventFlags::DISABLE_TIMING)?;
            event.record(rank.stream(), EventRecordFlags::DEFAULT)?;
            finished.push(event);
        }

        computed = finished;
        received = arrivals;
    }

    let elements = u32::try_from(rows * DIM)?;
    let normalize_config = LaunchConfig::create(
        Dim3::new(elements.div_ceil(THREADS), 1, 1),
        Dim3::new(THREADS, 1, 1),
        0,
    )?;
    for (index, rank) in ranks.iter().enumerate() {
        rank.bind()?;
        let mut parameters = KernelParameters::default();
        parameters
            .device_slice_mut(&mut outputs[index])
            .device_input(&sums[index])
            .owned_arg(i32::try_from(rows)?)
            .owned_arg(i32::try_from(DIM)?);
        // SAFETY: `outputs` holds `DIM` floats for each of the `rows` sums, and both stay alive until the group synchronizes.
        unsafe {
            modules[index].function("normalize")?.launch_async(
                &normalize_config,
                &mut parameters,
                rank.stream(),
            )?;
        }
    }

    group.synchronize()?;

    let expected = causal_attention(&queries, &keys, &values);
    for (index, (rank, output)) in ranks.iter().zip(&outputs).enumerate() {
        rank.bind()?;
        let actual = output.copy_to_host_vec()?;
        let error = actual
            .iter()
            .zip(local(&expected, index))
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0, f32::max);
        anyhow::ensure!(
            error <= TOLERANCE,
            "rank {index} differs from the reference by {error}"
        );
    }

    println!(
        "causal ring attention over {length} positions of {DIM} dimensions succeeded on {count} GPUs"
    );

    drop(computed);
    drop(received);
    drop(streams);
    drop(modules);
    drop(local_queries);
    drop(key_values);
    drop(maximums);
    drop(sums);
    drop(outputs);
    Ok(group.destroy()?)
}
