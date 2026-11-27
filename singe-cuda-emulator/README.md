# singe-cuda-emulator

[![Latest version](https://img.shields.io/crates/v/singe-cuda-emulator.svg)](https://crates.io/crates/singe-cuda-emulator)
[![Documentation](https://docs.rs/singe-cuda-emulator/badge.svg)](https://docs.rs/singe-cuda-emulator)
![License](https://img.shields.io/crates/l/singe-cuda-emulator.svg)

Emulated CUDA and NCCL on the CPU, or on virtual GPUs carved out of one real GPU.

Programs built on `singe-cuda` and `singe-nccl` run unchanged on several GPUs that are not there.
Call one of the installers before the first CUDA or NCCL call:

- `install` emulates GPUs that run PTX on the CPU, with no GPU, CUDA, or NCCL installed.
- `install_on_gpu` splits one real GPU's SMs into virtual GPUs, where kernels, copies, cuBLAS, cuDNN, and the other NVIDIA libraries run natively and only device identity and NCCL are served by this crate.
- `install_from_env` installs what the `SINGE_EMULATOR` environment variable names: `4` for four emulated GPUs in one node, `2x4` for two nodes of four, the same after `gpu:` for virtual GPUs, and nothing when it is unset.

This program runs an NCCL all-reduce across eight emulated GPUs:

```rust,no_run
use singe_cuda::{device::Device, memory::DeviceMemory};
use singe_nccl::{local::LocalCommunicatorGroup, types::ReductionOperator};
use singe_ptx::emulator::{EmulatorOptions, Topology};

fn main() -> anyhow::Result<()> {
    // Eight GPUs, emulated on the CPU. No GPU, CUDA, or NCCL installed.
    singe_cuda_emulator::install(EmulatorOptions {
        topology: Topology::node(8),
        ..Default::default()
    })?;

    let devices: Vec<_> = (0..Device::count()?).map(Device::new).collect();
    let group = LocalCommunicatorGroup::create(&devices)?;

    // GPU n starts with [n, n, n, n].
    let mut buffers = group.map_ranks(|rank| {
        rank.bind()?;
        let values = [rank.id().get() as f32; 4];
        Ok(DeviceMemory::from_slice(
            rank.communicator().cuda_context(),
            &values,
        )?)
    })?;

    // NCCL all-reduce across all eight GPUs.
    group.all_reduce_in_place(
        &mut buffers.map_mut(DeviceMemory::view_mut),
        ReductionOperator::Sum,
    )?;

    for (rank, buffer) in group.ranks().zip(buffers.iter()) {
        rank.bind()?;
        println!("GPU {}: {:?}", rank.id().get(), buffer.copy_to_host_vec()?);
    }
    Ok(())
}
```

Every GPU ends with the sum 0 + 1 + ... + 7:

```text
GPU 0: [28.0, 28.0, 28.0, 28.0]
GPU 1: [28.0, 28.0, 28.0, 28.0]
...
GPU 7: [28.0, 28.0, 28.0, 28.0]
```

## Emulated GPUs

- CUDA: devices, contexts, streams, events, memory, virtual memory, and PTX kernels.
- NCCL: collectives, send and receive, host signals, and the device API with LSA, multimem, and GIN.

Kernels must be PTX.
Kernels that use GIN (`ncclGin`) must be compiled with `-DNCCL_GIN_GDAKI_ENABLE=0 -DNCCL_GIN_GPI_ENABLE=0 -DNCCL_GIN_EFA_GDA_ENABLE=0`, which leaves only NCCL's proxy backend, the one the emulator serves.
A failed kernel or NCCL call faults its device, as a CUDA error does, and `last_fault` returns the cause.

Not emulated: timing, weak memory ordering, ranks in separate processes, and the other NVIDIA libraries.

## Virtual GPUs

```rust,no_run
use singe_cuda_emulator::GpuOptions;
use singe_ptx::emulator::Topology;

fn main() -> anyhow::Result<()> {
    // Four virtual GPUs on real GPU 0, each with a quarter of its SMs and of its free memory.
    singe_cuda_emulator::install_on_gpu(GpuOptions {
        topology: Topology::node(4),
        ..GpuOptions::default()
    })?;
    Ok(())
}
```

Each virtual GPU is a green context on its own partition of the real GPU's SMs, so kernels of different virtual GPUs run at the same time, and a kernel that spins until another GPU's kernel writes a flag finishes.
How many partitions a GPU allows depends on the GPU; a 20-SM GPU allows up to 10.
All virtual GPUs share the real GPU's address space, so a pointer from one works in kernels on the others, and peer access within a node always succeeds.

The CUDA functions that name a device, a context, or a memory location are virtualized, and every other function goes to the real driver or runtime unchanged:

- Devices: count, ordinals, names, UUIDs, PCI bus IDs, attributes, properties, and SM resources, with each virtual GPU's SM count and memory budget.
- Contexts: primary contexts, created and green contexts, the current device, and peer access.
- Memory: allocations, frees, free and total memory per virtual GPU, virtual memory, memory pools, advice, prefetching, and pointer attributes.
- Streams: the device and context of a stream, and legacy default stream ordering.
- Entry points: `cuGetProcAddress` and `cudaGetDriverEntryPoint` hand out the virtualized functions.

NCCL runs the same front end as the emulated GPUs, with the work done by GPU copies and reduction kernels on internal streams, and by stream memory operations that make each rank's stream wait for its peers.
Reductions add in rank order, so results match the emulated GPUs bit for bit.
Symmetric memory, the LSA device API, host signals, and GIN work; multimem does not.
GIN works as NCCL's proxy backend does: each device communicator's descriptor queues, signals, and counters sit in mapped pinned host memory, and a host thread performs each put as a copy on its own stream, then updates the signal once the copy has finished.
Kernels that use GIN need the same compile flags as on the emulated GPUs.
GIN copies run on the first virtual GPU's SMs, so a kernel that fills that GPU's partition while it waits for a signal can block them.

What the virtual GPUs do not model:

- Timing: they show whether multi-GPU code is correct, not how fast it would run on separate GPUs.
- Calls that wait for the whole real GPU: while a rank's stream waits for a peer that has not called the same NCCL function, a call such as `cuMemFree` or `cuModuleLoad` waits for that stream too, and the program hangs where separate GPUs would not.
- Legacy default stream ordering for libraries that call the real driver themselves: a library launch on the NULL stream does not wait for the program's other streams.
- Memory used by the NVIDIA libraries' own allocations, which counts against no virtual GPU.
- A window registered at an offset into its `ncclMemAlloc` allocation, unless every rank registers at the same offset.

`install_on_gpu` sets `CUDA_MODULE_LOADING` to `EAGER` unless it is already set, since a lazily loaded kernel would wait for running kernels of every virtual GPU.
