# singe-cuda-emulator

[![Latest version](https://img.shields.io/crates/v/singe-cuda-emulator.svg)](https://crates.io/crates/singe-cuda-emulator)
[![Documentation](https://docs.rs/singe-cuda-emulator/badge.svg)](https://docs.rs/singe-cuda-emulator)
![License](https://img.shields.io/crates/l/singe-cuda-emulator.svg)

Emulator for NVIDIA GPUs, the CUDA APIs, and multi-GPU clusters with NCCL.

The emulator installs devices that programs see as ordinary CUDA devices, with NCCL communicators across them.
It has two modes:

- Emulated GPUs run on the CPU and don't need a GPU, CUDA, or NCCL library.
  Kernels must be PTX, and run in an interpreter.
- Virtual GPUs split one real GPU's SMs into several devices.
  Kernels, copies, and libraries such as cuBLAS and cuDNN run natively on the real GPU.

Neither mode models timing, so code runs correctly (at least that's the goal) but not at the speed of real GPUs.

## Rust

```sh
cargo add --dev singe-cuda-emulator
```

Install the emulator before the first CUDA or NCCL call.
Add `singe-cuda` and `singe-nccl` crates then use its devices.

This program runs an all-reduce across eight emulated GPUs:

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

For virtual GPUs, call `install_on_gpu` instead, before the program starts other threads:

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

To choose at run time, call `install_from_env`, which reads `SINGE_EMULATOR`:

| `SINGE_EMULATOR` | Devices                              |
| ---------------- | ------------------------------------ |
| `4`              | Four emulated GPUs in one node       |
| `2x4`            | Two nodes of four emulated GPUs      |
| `gpu:4`          | Four virtual GPUs on real GPU 0      |
| unset            | None; the program uses the real GPUs |

When a kernel or NCCL call fails, `last_fault` returns the cause.

NCCL device-API kernels that use GIN must be compiled with `-DNCCL_GIN_GDAKI_ENABLE=0 -DNCCL_GIN_GPI_ENABLE=0 -DNCCL_GIN_EFA_GDA_ENABLE=0`.

## C++

CUDA C++ programs run on emulated GPUs without source changes, by loading the emulator in place of `libcudart`, `libcuda`, and `libnccl`.
Build the library from a checkout of this repository:

```sh
just singe-cuda-emulator/library
```

Compile the program with `nvcc` against the shared CUDA runtime, and run it with the library first on `LD_LIBRARY_PATH`:

```sh
nvcc -cudart shared -gencode arch=compute_80,code=compute_80 program.cu -o program
LD_LIBRARY_PATH=target/emulator/lib:$LD_LIBRARY_PATH SINGE_EMULATOR=4 ./program
```

`SINGE_EMULATOR` takes `4` or `2x4` as above and defaults to one GPU.
Programs with large inputs can raise the budgets after the topology, as in `4,instructions=1000000000,device_memory=4GiB`: a launch runs 100 million instructions and a GPU holds 1 GiB by default.
Programs built with `--default-stream per-thread` get a default stream per host thread.
Virtual GPUs are not available to C++ programs.
Device `printf`, `assert`, `malloc`, Thrust, and CUB work.
When a kernel faults, the cause is printed to stderr.

A program linked with `-cudart none` links the static library instead:

```sh
nvcc -cudart none -gencode arch=compute_80,code=compute_80 program.cu -o program \
    target/emulator/lib/libsinge_cuda_emulator.a -lpthread -ldl -lm
```

`target/emulator/include/singe_cuda_emulator.h` declares two optional functions: `singe_cuda_emulator_install("2x4")` sets what `SINGE_EMULATOR` would from code, and `singe_cuda_emulator_last_fault(buffer, size)` returns the fault's text.

## Limitations

- Ranks must run in one process.
- Emulated GPUs serve no NVIDIA library besides CUDA and NCCL.
- An emulated GPU keeps at most 32 CTAs of a grid resident and starts the next as one finishes, so a cooperative launch of more CTAs fails with `cudaErrorCooperativeLaunchTooLarge`.
  A launch fails with `cudaErrorLaunchOutOfResources` when the lane state of one CTA does not fit 512 MiB.
- Virtual GPUs do not support NCCL multimem.
  A call that waits for the whole real GPU, such as `cuMemFree`, can hang while a rank waits for a peer that has not reached the same NCCL call.
- C++ programs must not be built with `-rdc=true` or CUDA 12.
  They cannot use managed memory, graphs built node by node, textures and CUDA arrays, IPC, or libraries that ship only machine code, such as cuBLAS, cuDNN, and cuFFT.
  Stream capture records the work of one stream; event records and waits during a capture fail with `cudaErrorStreamCaptureUnsupported`.

Any limitation is a possible WIP feature.
