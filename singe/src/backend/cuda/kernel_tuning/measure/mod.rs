//! Times generated kernels on buffers shaped for their launch, replaying CUDA graphs of back-to-back launches between CUDA events.

use std::{ptr, sync::Arc, time::Duration};

use half::{bf16, f16};
use singe_codegen::{
    abi::Bindings,
    ir::{ElementType, Kernel, OperandRole},
    schedule::space::operand_lengths,
};
use singe_cuda::{
    graph::{ExecutableGraph, GraphInstantiateFlags},
    module::{KernelFunction, LaunchConfig},
    stream::StreamCaptureMode,
};

use crate::{
    backend::cuda::{
        CudaEvent, CudaStream, EventTiming,
        codegen::KernelArtifact,
        runtime::{CudaRuntime, runtime_for_device},
        tensor_region::CudaTensorSource,
    },
    data_type::DataType,
    device::Device,
    error::{Error, Result},
    shape::Shape,
    tensor::Tensor,
    utility::{to_i64, to_usize},
};

/// The shortest a timed batch of launches lasts, well above the resolution of a CUDA event pair.
const BATCH: Duration = Duration::from_micros(50);

/// A compiled kernel, its launch shape, its argument layout, and its zeroed scratch buffers, or `None` for a kernel with no blocks.
type Prepared = Option<(KernelFunction, LaunchConfig, KernelArtifact, Vec<Tensor>)>;

/// Returns the median of `samples`, which hold one time per round.
pub(crate) fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples
        .get(samples.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or_default()
}

/// Buffers for every launch of one kernel, filled once so every schedule of it sees the same data.
pub struct KernelBench {
    device: Device,
    runtime: Arc<CudaRuntime>,
    stream: CudaStream,
    inputs: Vec<Tensor>,
    /// The byte length of each output buffer.
    output_lengths: Vec<usize>,
    outputs: Vec<Tensor>,
}

impl KernelBench {
    /// Allocates and fills the operands of `kernel` launched with `bindings` on `device`.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel gathers or scatters through index tensors, whose buffers depend on data, or the buffers cannot be allocated.
    pub fn create(device: Device, kernel: &Kernel, bindings: &Bindings) -> Result<Self> {
        let lengths = operand_lengths(kernel, &bindings.sizes)
            .ok_or_else(|| Error::unsupported_operation("tuning a kernel with indexed accesses"))?;
        let mut inputs = Vec::new();
        let mut output_lengths = Vec::new();
        for (operand, &length) in kernel.operands.iter().zip(&lengths) {
            let length = to_usize(length, "tuned operand length")?;
            match operand.role {
                OperandRole::Input => {
                    inputs.push(bytes_tensor(device, &fill(operand.element, length))?);
                }
                OperandRole::Output => output_lengths.push(length * operand.element.size_bytes()),
            }
        }

        let outputs = output_lengths
            .iter()
            .map(|&length| bytes_tensor(device, &vec![0; length]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            device,
            runtime: runtime_for_device(device)?,
            stream: CudaStream::create(device)?,
            inputs,
            output_lengths,
            outputs,
        })
    }

    /// Returns the outputs `generated` writes into zeroed buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel cannot compile or launch, or its outputs cannot be read.
    pub fn outputs(&mut self, generated: &KernelArtifact) -> Result<Vec<Vec<u8>>> {
        self.outputs = self
            .output_lengths
            .iter()
            .map(|&length| bytes_tensor(self.device, &vec![0; length]))
            .collect::<Result<Vec<_>>>()?;
        let launched = self.launch(generated)?;
        self.stream.raw().synchronize()?;
        drop(launched);
        self.outputs
            .iter()
            .zip(&self.output_lengths)
            .map(|(tensor, &length)| {
                let mut bytes = tensor.to_bytes()?;
                bytes.truncate(length);
                Ok(bytes)
            })
            .collect()
    }

    /// Returns `kernels` captured for timing, each as a CUDA graph of back-to-back launches.
    ///
    /// A CUDA event pair resolves microseconds, and stream launches cannot start closer than that, so each graph lasts at least `BATCH`, as a compiled graph runs its kernels.
    /// Batched launches find their data in the L2 cache, as a graph's kernels mostly find what the kernel before them wrote, and as choice points are timed.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel cannot compile, be captured, or launch.
    pub fn batches(&self, kernels: &[KernelArtifact]) -> Result<Batches<'_>> {
        let launches = kernels
            .iter()
            .map(|kernel| self.prepared(kernel))
            .collect::<Result<Vec<_>>>()?;
        // The buffers come from eager work, which the bench's stream follows before its first capture.
        self.runtime.order_after_eager(self.stream.raw())?;
        self.stream.synchronize()?;
        let timer = self.timer()?;
        let buffers = self.buffers()?;
        // Each kernel's batch length comes from a graph of ten, whose first replay also warms its module and the clocks.
        let mut graphs = Vec::with_capacity(launches.len());
        for launch in launches {
            let probe = self.captured(10, || self.enqueue(&launch, &buffers))?;
            self.replay(&timer, &probe)?;
            let per_launch = (self.replay(&timer, &probe)?.as_nanos() / 10).max(1);
            let count = BATCH.as_nanos().div_ceil(per_launch).clamp(1, 2000);
            let count = usize::try_from(count).unwrap_or(1);
            let timed = self.captured(count, || self.enqueue(&launch, &buffers))?;
            self.replay(&timer, &timed)?;
            graphs.push((timed, count, launch));
        }
        Ok(Batches {
            bench: self,
            graphs,
        })
    }

    /// Returns a start and an end event for timing replays on the bench's stream.
    fn timer(&self) -> Result<(CudaEvent, CudaEvent)> {
        Ok((
            CudaEvent::create(self.device, EventTiming::Recorded)?,
            CudaEvent::create(self.device, EventTiming::Recorded)?,
        ))
    }

    /// Returns how long one replay of `graph` takes.
    fn replay(
        &self,
        (start, end): &(CudaEvent, CudaEvent),
        graph: &ExecutableGraph,
    ) -> Result<Duration> {
        let hold = self.stream.hold()?;
        start.record(&self.stream)?;
        // SAFETY: the graph's launches address the bench's buffers, which `Batches` borrows the bench to keep, and their kernel's scratch buffers, which it keeps beside the graph, and the replay is synchronized before the next one or any read.
        unsafe {
            graph.launch_async(self.stream.raw())?;
        }

        end.record(&self.stream)?;
        hold.release();
        end.synchronize()?;
        if hold.overran() {
            return Err(Error::unsupported_operation(
                "a kernel replay that waits for a stream held until it is enqueued",
            ));
        }

        end.elapsed_since(start)
    }

    /// Returns a CUDA graph of `count` runs of `body`, which enqueues work on the bench's stream.
    fn captured(&self, count: usize, body: impl Fn() -> Result<()>) -> Result<ExecutableGraph> {
        let stream = self.stream.raw();
        stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let enqueued = (0..count).try_for_each(|_| body());
        let graph = stream.end_capture();
        enqueued?;
        Ok(graph?.instantiate(GraphInstantiateFlags::empty())?)
    }

    /// Launches `generated` on the bench's stream, and returns it prepared, to keep its scratch buffers until the launch finishes.
    fn launch(&self, generated: &KernelArtifact) -> Result<Prepared> {
        let prepared = self.prepared(generated)?;
        self.runtime.order_after_eager(self.stream.raw())?;
        self.enqueue(&prepared, &self.buffers()?)?;
        Ok(prepared)
    }

    /// Returns `generated` compiled and ready to launch, or `None` for a kernel with no blocks.
    fn prepared(&self, generated: &KernelArtifact) -> Result<Prepared> {
        if generated.is_empty() {
            return Ok(None);
        }

        let scratch = generated
            .abi
            .scratch
            .iter()
            .map(|buffer| {
                let bytes = to_i64(buffer.bytes.max(1), "bench scratch bytes")?;
                Tensor::zeroed_on(self.device, DataType::U8, &Shape::create([bytes])?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some((
            self.runtime.kernel(generated)?,
            generated.launch_config()?,
            generated.clone(),
            scratch,
        )))
    }

    /// Returns the addresses of the input and output buffers.
    fn buffers(&self) -> Result<(Vec<*mut u8>, Vec<*mut u8>)> {
        let address = |tensor: &Tensor| Ok(tensor.tensor_region()?.region().as_ptr());
        Ok((
            self.inputs
                .iter()
                .map(address)
                .collect::<Result<Vec<_>>>()?,
            self.outputs
                .iter()
                .map(address)
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    fn enqueue(&self, launch: &Prepared, buffers: &(Vec<*mut u8>, Vec<*mut u8>)) -> Result<()> {
        let Some((function, config, generated, scratch)) = launch else {
            return Ok(());
        };
        let scratch = scratch
            .iter()
            .map(|tensor| Ok(tensor.tensor_region()?.region().as_ptr()))
            .collect::<Result<Vec<_>>>()?;
        // A null status word skips every status report.
        let arguments =
            generated
                .abi
                .arguments(&buffers.0, &buffers.1, &scratch, ptr::null_mut())?;
        // SAFETY: the buffers span every element the kernel's accesses address, as `operand_lengths` computed them, and they outlive the launch, which the bench synchronizes before reading or dropping them.
        unsafe {
            function.launch_async(config, arguments, self.stream.raw())?;
        }
        Ok(())
    }
}

/// Kernels captured on a bench, which they borrow, since their graphs address its buffers.
pub struct Batches<'a> {
    bench: &'a KernelBench,
    /// Each kernel's graph, its launches, and the kernel prepared, whose scratch buffers the graph addresses.
    graphs: Vec<(ExecutableGraph, usize, Prepared)>,
}

impl Batches<'_> {
    /// Returns each kernel's time per launch in each of `rounds` rounds, in the order they were captured, timing each once per round in turn so drifting clocks affect them alike.
    ///
    /// # Errors
    ///
    /// Returns an error if a replay fails.
    pub fn time_rounds(&self, rounds: usize) -> Result<Vec<Vec<Duration>>> {
        let timer = self.bench.timer()?;
        let mut samples = vec![Vec::with_capacity(rounds); self.graphs.len()];
        for _ in 0..rounds.max(1) {
            for ((graph, count, _), samples) in self.graphs.iter().zip(&mut samples) {
                samples.push(
                    self.bench.replay(&timer, graph)? / u32::try_from(*count).unwrap_or(u32::MAX),
                );
            }
        }
        Ok(samples)
    }

    /// Keeps the kernels at `kept`, in that order.
    #[must_use]
    pub fn select(self, kept: &[usize]) -> Self {
        let mut graphs = self.graphs.into_iter().map(Some).collect::<Vec<_>>();
        Self {
            bench: self.bench,
            graphs: kept
                .iter()
                .filter_map(|&at| graphs.get_mut(at)?.take())
                .collect(),
        }
    }
}

fn bytes_tensor(device: Device, bytes: &[u8]) -> Result<Tensor> {
    let length = to_i64(bytes.len().max(1), "bench buffer")?;
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().max(1), 0);
    Tensor::from_bytes(device, DataType::U8, Shape::create([length])?, &padded)
}

/// Returns `length` elements of `element` with deterministic values between about -2 and 2 for floats, and small non-negative integers.
fn fill(element: ElementType, length: usize) -> Vec<u8> {
    let value = |index: usize| ((index * 37 + 11) % 97) as f32 / 25.0 - 1.9;
    let mut bytes = Vec::with_capacity(length * element.size_bytes());
    for index in 0..length {
        match element {
            ElementType::F32 => bytes.extend(value(index).to_le_bytes()),
            ElementType::F64 => bytes.extend(f64::from(value(index)).to_le_bytes()),
            ElementType::F16 => bytes.extend(f16::from_f32(value(index)).to_le_bytes()),
            ElementType::Bf16 => bytes.extend(bf16::from_f32(value(index)).to_le_bytes()),
            ElementType::Bool => bytes.push(u8::from(index % 3 == 0)),
            integer => {
                let small = ((index * 7) % 13) as u64;
                bytes.extend(&small.to_le_bytes()[..integer.size_bytes()]);
            }
        }
    }
    bytes
}
