//! Run an NCCL device-API all-to-all through GIN puts and signals on emulated GPUs, compiled from `kernels/gin.cu`.
//! A second kernel then exchanges values among the ranks of each rail over a rail connection, gathers each node's world ranks through low-latency all-to-all, and ends on the hybrid world barrier.
//!
//! The emulator performs GIN puts the way NCCL's host proxy backend does, so the ranks may sit on different nodes.
//! Pass the number of nodes and the GPUs per node as arguments, or set `SINGE_EMULATOR` to a topology such as `gpu:2x2` to run on virtual GPUs instead; the default is 2 nodes of 2 GPUs.

use std::env;

use singe_cuda::{
    device::Device,
    dim::Dim3,
    jit::JitOptions,
    memory::transfer,
    module::{KernelParameters, LaunchConfig, ModuleImage},
};
use singe_nccl::{
    communicator::device::{self, DeviceCommunicatorBuilder, DeviceRequirements, GinConnection},
    group::Group,
    local::{LocalCommunicatorGroup, LocalRank},
    memory::Memory,
    types::WindowFlags,
};
use singe_ptx::emulator::{EmulatorOptions, Topology};

const PTX: &str = include_str!("kernels/gin.ptx");
const COUNT: usize = 256;
const BLOCKS: u32 = 2;
const THREADS: u32 = 64;

fn main() -> anyhow::Result<()> {
    run().map_err(|error| match singe_cuda_emulator::last_fault() {
        Some(fault) => error.context(format!("emulator fault: {fault}")),
        None => error,
    })
}

/// Returns the value rank `from` sends to rank `to` at `index`.
fn value(from: usize, to: usize, index: usize) -> f32 {
    (from * 10_000 + to * 1000 + index) as f32
}

fn run() -> anyhow::Result<()> {
    if !singe_cuda_emulator::install_from_env()? {
        let mut arguments = env::args().skip(1);
        let nodes: usize = arguments.next().map_or(Ok(2), |count| count.parse())?;
        let devices_per_node: usize = arguments.next().map_or(Ok(2), |count| count.parse())?;
        singe_cuda_emulator::install(EmulatorOptions {
            topology: Topology {
                nodes,
                devices_per_node,
            },
            ..Default::default()
        })?;
    }

    let devices: Vec<Device> = (0..Device::count()?).map(Device::new).collect();
    let ranks = devices.len();
    let group = LocalCommunicatorGroup::create(&devices)?;
    let lsa_size = usize::try_from(group.ranks().next().map_or(Ok(1), |rank| {
        rank.communicator().lsa_team().map(|team| team.rank_count())
    })?)?;

    let mut sends = group.map_ranks(|rank| {
        let from = rank.id().get() as usize;
        let values: Vec<f32> = (0..ranks * COUNT)
            .map(|index| value(from, index / COUNT, index % COUNT))
            .collect();
        Memory::from_slice(rank.communicator().cuda_context(), &values)
    })?;
    let zeros = |rank: &LocalRank| {
        Memory::from_slice(
            rank.communicator().cuda_context(),
            &vec![0.0f32; ranks * COUNT],
        )
    };
    let mut receives = group.map_ranks(zeros)?;
    let mut rail_receives = group.map_ranks(zeros)?;
    let mut lsa_ranks = group.map_ranks(|rank| {
        Memory::from_slice(rank.communicator().cuda_context(), &vec![-1.0f32; lsa_size])
    })?;
    let registration = Group::start()?;
    let windows = group
        .ranks()
        .zip(sends.iter_mut().zip(receives.iter_mut()))
        .zip(rail_receives.iter_mut())
        .map(|((rank, (send, receive)), rail_receive)| {
            let communicator = rank.communicator();
            let flags = WindowFlags::COLLECTIVE_SYMMETRIC;
            Ok((
                communicator.register_window(send.view_mut(), flags)?,
                communicator.register_window(receive.view_mut(), flags)?,
                communicator.register_window(rail_receive.view_mut(), flags)?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    registration.end()?;
    let creation = Group::start()?;
    let requirements = DeviceRequirements {
        gin_connection: GinConnection::Full,
        gin_contexts: 1,
        gin_signals: i32::try_from(BLOCKS)?,
        world_gin_barriers: i32::try_from(BLOCKS)?,
        ..DeviceRequirements::default()
    };
    let communicators = group
        .ranks()
        .map(|rank| {
            DeviceCommunicatorBuilder::new(rank.communicator(), requirements.clone()).create()
        })
        .collect::<Result<Vec<_>, _>>()?;
    creation.end()?;

    let creation = Group::start()?;
    let rail_requirements = DeviceRequirements {
        barriers: 1,
        rail_gin_barriers: 1,
        gin_connection: GinConnection::Rail,
        gin_contexts: 1,
        gin_signals: 1,
        ..DeviceRequirements::default()
    };
    let slots = device::low_latency_all_to_all_slots(
        i32::try_from(lsa_size)?,
        i32::try_from(size_of::<f32>())?,
    )?;
    let rail_communicators = group
        .ranks()
        .map(|rank| {
            let mut builder =
                DeviceCommunicatorBuilder::new(rank.communicator(), rail_requirements.clone());
            builder.low_latency_all_to_all(1, slots)?;
            builder.create()
        })
        .collect::<Result<Vec<_>, _>>()?;
    creation.end()?;

    // Kernels on different ranks wait for each other, so every module is loaded before the first launch.
    let mut modules = Vec::new();
    for rank in group.ranks() {
        rank.bind()?;
        let context = rank.communicator().cuda_context();
        modules.push(context.load_module(
            &ModuleImage::from_ptx(PTX.as_bytes())?,
            JitOptions::default(),
        )?);
    }

    let config = LaunchConfig::create(Dim3::new(BLOCKS, 1, 1), Dim3::new(THREADS, 1, 1), 0)?;
    for (((rank, communicator), (send, receive, _)), module) in group
        .ranks()
        .zip(&communicators)
        .zip(&windows)
        .zip(&modules)
    {
        rank.bind()?;
        let mut parameters = KernelParameters::default();
        parameters
            .owned_arg(send.as_raw())
            .owned_arg(0u64)
            .owned_arg(receive.as_raw())
            .owned_arg(0u64)
            .owned_arg(COUNT as u64)
            .arg(communicator.as_raw());
        // SAFETY: both windows hold `COUNT` floats per rank on every rank, and everything the kernel reads stays alive until the synchronization below.
        unsafe {
            module.function("gin_all_to_all")?.launch_async(
                &config,
                &mut parameters,
                rank.stream(),
            )?;
        }
    }

    let rail_config = LaunchConfig::create(Dim3::new(1, 1, 1), Dim3::new(THREADS, 1, 1), 0)?;
    for ((((rank, communicator), (send, _, rail_receive)), lsa_ranks), module) in group
        .ranks()
        .zip(&rail_communicators)
        .zip(&windows)
        .zip(lsa_ranks.iter_mut())
        .zip(&modules)
    {
        rank.bind()?;
        let all_to_all = *communicator
            .low_latency_all_to_all(0)
            .ok_or_else(|| anyhow::anyhow!("the rail device communicator has no all-to-all"))?;
        let mut parameters = KernelParameters::default();
        parameters
            .owned_arg(send.as_raw())
            .owned_arg(rail_receive.as_raw())
            .owned_arg(COUNT as u64)
            .owned_arg(all_to_all)
            .owned_arg(lsa_ranks.as_mut_ptr().addr() as u64)
            .arg(communicator.as_raw());
        // SAFETY: the windows hold `COUNT` floats per rank, `lsa_ranks` holds a float per rank of the node, and everything stays alive until the synchronization below.
        unsafe {
            module.function("gin_rail_exchange")?.launch_async(
                &rail_config,
                &mut parameters,
                rank.stream(),
            )?;
        }
    }

    group.synchronize()?;

    drop(communicators);
    drop(rail_communicators);
    drop(windows);
    for ((rank, receive), rail_receive) in group.ranks().zip(&receives).zip(&rail_receives) {
        rank.bind()?;
        let to = rank.id().get() as usize;
        let received = transfer::copy_to_host_vec(receive)?;
        let wrong = (0..ranks * COUNT)
            .find(|&index| received[index] != value(index / COUNT, to, index % COUNT));
        anyhow::ensure!(
            wrong.is_none(),
            "rank {to} received a wrong value at {wrong:?}"
        );

        // Only the ranks of this rank's rail, which share its place in their nodes, send to it.
        let received = transfer::copy_to_host_vec(rail_receive)?;
        let wrong = (0..ranks * COUNT).find(|&index| {
            let from = index / COUNT;
            let expected = if from % lsa_size == to % lsa_size {
                value(from, to, index % COUNT)
            } else {
                0.0
            };
            received[index] != expected
        });
        anyhow::ensure!(
            wrong.is_none(),
            "rank {to} received a wrong rail value at {wrong:?}"
        );
    }

    for (rank, lsa_ranks) in group.ranks().zip(&lsa_ranks) {
        rank.bind()?;
        let node_start = rank.id().get() as usize / lsa_size * lsa_size;
        let gathered = transfer::copy_to_host_vec(lsa_ranks)?;
        let expected: Vec<f32> = (node_start..node_start + lsa_size)
            .map(|rank| rank as f32)
            .collect();
        anyhow::ensure!(
            gathered == expected,
            "rank {} gathered {gathered:?} from its node",
            rank.id().get()
        );
    }

    println!(
        "gin all-to-all of {COUNT} floats per pair, rail exchange, and node all-to-all succeeded on {ranks} GPUs"
    );

    drop(sends);
    drop(receives);
    drop(rail_receives);
    Ok(group.destroy()?)
}
