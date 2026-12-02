use std::sync::Mutex;

use singe_cuda::types::{bf16, f16};
use singe_nccl::{
    collective::CollectiveOptions,
    communicator::Communicator,
    types::{DataTypeLike, ReductionOperator},
};

use crate::{
    backend::cuda::{
        self,
        device_views::{kernel_stream_for_context, tensor_output_view, tensor_view_with_len},
        tensor_region::CudaTensorSource,
    },
    data_type::DataType,
    error::{DistributedError, Result},
    shape::Shape,
    tensor::Tensor,
    utility::{Locked, checked_mul, to_i64},
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Collective {
    AllReduce,
    AllGather { count: usize },
    Broadcast { root: i32 },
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
                Collective::Broadcast { root } => {
                    communicator.broadcast_async(send, recv, root, &options, raw)
                }
            }?;
            Ok(())
        })
    }
}
