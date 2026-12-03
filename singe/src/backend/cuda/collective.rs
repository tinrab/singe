use std::{iter, mem::size_of, sync::Mutex};

use singe_cuda::{
    memory::transfer,
    stream::Stream,
    types::{bf16, f16},
    view::{DeviceOutputView, DeviceView},
};
use singe_nccl::{
    collective::CollectiveOptions,
    communicator::Communicator,
    types::{DataTypeLike, ReductionOperator},
};

use crate::{
    backend::cuda::{
        self,
        device_views::{kernel_stream_for_context, tensor_output_view, tensor_view_with_len},
        graph_value::CudaGraphValue,
        tensor_region::CudaTensorSource,
    },
    data_type::DataType,
    error::{DistributedError, Error, Result},
    shape::Shape,
    tensor::Tensor,
    utility::{Locked, checked_mul, to_i64},
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Collective {
    AllReduce,
    AllGather { count: usize },
    ReduceScatter { count: usize },
    Broadcast { root: i32 },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Transfer {
    Send { peer: i32 },
    Receive { peer: i32 },
}

pub(crate) fn run(
    communicator: &Mutex<Communicator>,
    collective: Collective,
    input: &Tensor,
    ready: impl FnOnce() -> Result<()>,
) -> Result<Tensor> {
    let input = input.contiguous()?;
    let shape = match collective {
        Collective::AllGather { count } => Shape::create([to_i64(
            checked_mul(input.element_count(), count, "gathered elements")?,
            "gathered elements",
        )?])?,
        Collective::ReduceScatter { count } => {
            Shape::create([to_i64(input.element_count() / count, "scattered elements")?])?
        }
        Collective::AllReduce | Collective::Broadcast { .. } => input.shape().clone(),
    };
    let output = Tensor::zeroed_on(input.device(), input.data_type(), shape)?;
    ready()?;
    match input.data_type() {
        DataType::F32 => enqueue::<f32>(communicator, collective, &input, &output),
        DataType::F16 => enqueue::<f16>(communicator, collective, &input, &output),
        DataType::Bf16 => enqueue::<bf16>(communicator, collective, &input, &output),
        DataType::I64 => enqueue::<i64>(communicator, collective, &input, &output),
        DataType::I32 => enqueue::<i32>(communicator, collective, &input, &output),
        DataType::U8 => enqueue::<u8>(communicator, collective, &input, &output),
        DataType::I8 => enqueue::<i8>(communicator, collective, &input, &output),
        data_type => Err(DistributedError::DataType { data_type }.into()),
    }?;
    Ok(output)
}

pub(crate) fn transfer(
    communicator: &Mutex<Communicator>,
    transfer: Transfer,
    tensor: &Tensor,
    ready: impl FnOnce() -> Result<()>,
) -> Result<()> {
    ready()?;
    match tensor.data_type() {
        DataType::F32 => enqueue_transfer::<f32>(communicator, transfer, tensor),
        DataType::F16 => enqueue_transfer::<f16>(communicator, transfer, tensor),
        DataType::Bf16 => enqueue_transfer::<bf16>(communicator, transfer, tensor),
        DataType::I64 => enqueue_transfer::<i64>(communicator, transfer, tensor),
        DataType::I32 => enqueue_transfer::<i32>(communicator, transfer, tensor),
        DataType::U8 => enqueue_transfer::<u8>(communicator, transfer, tensor),
        DataType::I8 => enqueue_transfer::<i8>(communicator, transfer, tensor),
        data_type => Err(DistributedError::DataType { data_type }.into()),
    }
}

fn enqueue_transfer<T: DataTypeLike>(
    communicator: &Mutex<Communicator>,
    transfer: Transfer,
    tensor: &Tensor,
) -> Result<()> {
    let device = tensor.device();
    let context = cuda::execution_context(device)?;
    let stream = kernel_stream_for_context(&context, device)?;
    let data_type = tensor.data_type();
    match transfer {
        Transfer::Send { peer } => {
            let send = tensor_view_with_len::<T>(
                tensor,
                data_type,
                tensor.element_count(),
                "sent tensor",
            )?;
            // SAFETY: the view covers the contiguous tensor on the communicator's device, whose current stream the send runs on, and the stream retains it until the send completes, as it does for a kernel's operand.
            unsafe {
                stream.complete_or_record([tensor], &[], || {
                    communicator.locked("rank communicator")?.send_async(
                        send,
                        peer,
                        stream.raw(),
                    )?;
                    Ok(())
                })
            }
        }
        Transfer::Receive { peer } => {
            let region = tensor.tensor_region()?;
            let recv = tensor_output_view::<T>(region, data_type, "received tensor")?;
            // SAFETY: the view covers the tensor made for this receive, on the communicator's device, whose current stream the receive runs on, and the stream retains it until the receive completes, as it does for a kernel's output.
            unsafe {
                stream.complete_or_record(iter::empty::<&Tensor>(), &[region], || {
                    communicator.locked("rank communicator")?.recv_async(
                        recv,
                        peer,
                        stream.raw(),
                    )?;
                    Ok(())
                })
            }
        }
    }
}

fn enqueue<T: DataTypeLike>(
    communicator: &Mutex<Communicator>,
    collective: Collective,
    input: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let device = input.device();
    let context = cuda::execution_context(device)?;
    let stream = kernel_stream_for_context(&context, device)?;
    let data_type = input.data_type();
    let send =
        tensor_view_with_len::<T>(input, data_type, input.element_count(), "collective input")?;
    let region = output.tensor_region()?;
    let recv = tensor_output_view::<T>(region, data_type, "collective output")?;
    let options = CollectiveOptions::default();
    // SAFETY: the views cover the contiguous input and the output made for this collective, both on the communicator's device, whose current stream the collective runs on, and the stream retains both until the collective completes, as it does for a kernel's operands.
    unsafe {
        stream.complete_or_record([input], &[region], || {
            let communicator = communicator.locked("rank communicator")?;
            let raw = stream.raw();
            match collective {
                Collective::AllReduce => {
                    communicator.all_reduce_async(send, recv, ReductionOperator::Sum, &options, raw)
                }
                Collective::AllGather { .. } => {
                    communicator.all_gather_async(send, recv, &options, raw)
                }
                Collective::ReduceScatter { .. } => communicator.reduce_scatter_async(
                    send,
                    recv,
                    ReductionOperator::Sum,
                    &options,
                    raw,
                ),
                Collective::Broadcast { root } => {
                    communicator.broadcast_async(send, recv, root, &options, raw)
                }
            }?;
            Ok(())
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Call {
    Collective(Collective),
    Transfer(Transfer),
}

pub(crate) fn capture(
    communicator: &Mutex<Communicator>,
    call: Call,
    input: &CudaGraphValue,
    output: &CudaGraphValue,
    stream: &Stream,
) -> Result<()> {
    match output.data_type() {
        DataType::F32 => capture_typed::<f32>(communicator, call, input, output, stream),
        DataType::F16 => capture_typed::<f16>(communicator, call, input, output, stream),
        DataType::Bf16 => capture_typed::<bf16>(communicator, call, input, output, stream),
        DataType::I64 => capture_typed::<i64>(communicator, call, input, output, stream),
        DataType::I32 => capture_typed::<i32>(communicator, call, input, output, stream),
        DataType::U8 => capture_typed::<u8>(communicator, call, input, output, stream),
        DataType::I8 => capture_typed::<i8>(communicator, call, input, output, stream),
        data_type => Err(DistributedError::DataType { data_type }.into()),
    }
}

fn capture_typed<T: DataTypeLike>(
    communicator: &Mutex<Communicator>,
    call: Call,
    input: &CudaGraphValue,
    output: &CudaGraphValue,
    stream: &Stream,
) -> Result<()> {
    let communicator = communicator.locked("rank communicator")?;
    let options = CollectiveOptions::default();
    // SAFETY: the views cover buffers of the compiled graph, which keeps them through every replay, and the graph orders each operand's producer before this node and its readers after it.
    unsafe {
        match call {
            Call::Collective(Collective::AllReduce) => communicator.all_reduce_async(
                graph_input::<T>(input)?,
                graph_output::<T>(output)?,
                ReductionOperator::Sum,
                &options,
                stream,
            )?,
            Call::Collective(Collective::AllGather { .. }) => communicator.all_gather_async(
                graph_input::<T>(input)?,
                graph_output::<T>(output)?,
                &options,
                stream,
            )?,
            Call::Collective(Collective::ReduceScatter { .. }) => communicator
                .reduce_scatter_async(
                    graph_input::<T>(input)?,
                    graph_output::<T>(output)?,
                    ReductionOperator::Sum,
                    &options,
                    stream,
                )?,
            Call::Collective(Collective::Broadcast { root }) => communicator.broadcast_async(
                graph_input::<T>(input)?,
                graph_output::<T>(output)?,
                root,
                &options,
                stream,
            )?,
            Call::Transfer(Transfer::Send { peer }) => {
                communicator.send_async(graph_input::<T>(input)?, peer, stream)?;
                // A send's result is its input, in a buffer of its own, as every result of a compiled graph is.
                transfer::copy_device_async(
                    &mut graph_output::<T>(output)?,
                    &graph_input::<T>(input)?,
                    stream,
                )?;
            }
            Call::Transfer(Transfer::Receive { peer }) => {
                communicator.recv_async(graph_output::<T>(output)?, peer, stream)?;
            }
        }
    }

    drop(communicator);
    Ok(())
}

fn graph_input<T: DataTypeLike>(value: &CudaGraphValue) -> Result<DeviceView<'_, T>> {
    if !value.is_contiguous() {
        return Err(Error::contiguous_required("collective input"));
    }

    let count = value.element_count();
    let bytes = checked_mul(count, size_of::<T>(), "collective input bytes")?;
    // SAFETY: the graph runs the input's producer before the collective reads it, and every bit pattern is a valid `T`.
    Ok(unsafe { DeviceView::from_raw_parts(value.region()?.region().slice(..bytes)?, count)? })
}

fn graph_output<T: DataTypeLike>(value: &CudaGraphValue) -> Result<DeviceOutputView<'_, T>> {
    tensor_output_view::<T>(value.region()?, value.data_type(), "collective output")
}
