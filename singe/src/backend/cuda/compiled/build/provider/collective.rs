use singe_cuda::{
    graph::{Graph as NativeCudaGraph, GraphNode},
    stream::StreamCaptureMode,
};

use crate::{
    backend::{
        cuda::{
            CudaStream,
            collective::{self, Call, Collective, Transfer},
            compiled::{
                build::{
                    attach::attach_library_graph,
                    provider::{GraphProviderLowering, GraphProviderRequest, try_provider},
                },
                executable::LibraryResource,
                plan::lowering::CudaGraphProvider,
            },
        },
        registry::{Operation, OperationAttributes},
    },
    distributed::{self, NcclRank},
    error::{Error, Result},
    graph::ir::{OperationNode, ValueId},
    utility::to_i32,
};

pub fn try_add_collective_provider_node(
    request: &GraphProviderRequest<'_>,
    operation_node: &OperationNode,
    operation: Operation,
    input: ValueId,
    lowering: &mut GraphProviderLowering<'_>,
) -> Result<Option<GraphNode>> {
    try_provider(
        request,
        lowering,
        CudaGraphProvider::Nccl,
        |_| build_collective_graph(request, operation_node, operation, input),
        |(child_graph, rank), lowering| {
            // Every rank must make its collectives in one order, which data alone leaves open between collectives on parallel branches.
            let mut dependencies = request.dependencies.to_vec();
            if let Some(last) = lowering.last_collective.take()
                && !dependencies.contains(&last)
            {
                dependencies.push(last);
            }

            let node = attach_library_graph(
                lowering.native_graph,
                &dependencies,
                lowering.realized_lowering,
                lowering.library_resources,
                request.ir,
                request.id,
                CudaGraphProvider::Nccl,
                child_graph,
                None,
            )?;
            let is_kept = lowering.library_resources.iter().any(
                |resource| matches!(resource, LibraryResource::Nccl(kept) if kept.is_same(&rank)),
            );
            if !is_kept {
                lowering.library_resources.push(LibraryResource::Nccl(rank));
            }

            *lowering.last_collective = Some(node.clone());
            Ok(node)
        },
    )
}

fn build_collective_graph(
    request: &GraphProviderRequest<'_>,
    operation_node: &OperationNode,
    operation: Operation,
    input: ValueId,
) -> Result<(NativeCudaGraph, NcclRank)> {
    let input = request
        .cache
        .get(&input)
        .ok_or_else(|| Error::missing_input("build collective graph"))?;
    let output = request.output;
    let (group, call) = match (operation, operation_node.attributes()) {
        (Operation::AllReduce, OperationAttributes::Collective(collective)) => {
            (collective.group, Call::Collective(Collective::AllReduce))
        }
        (Operation::AllGather, OperationAttributes::Collective(collective)) => (
            collective.group,
            Call::Collective(Collective::AllGather {
                count: collective.ranks,
            }),
        ),
        (Operation::ReduceScatter, OperationAttributes::Collective(collective)) => (
            collective.group,
            Call::Collective(Collective::ReduceScatter {
                count: collective.ranks,
            }),
        ),
        (Operation::Broadcast, OperationAttributes::Collective(collective)) => (
            collective.group,
            Call::Collective(Collective::Broadcast {
                root: to_i32(collective.rank, "root rank")?,
            }),
        ),
        (Operation::Send, OperationAttributes::Collective(collective)) => (
            collective.group,
            Call::Transfer(Transfer::Send {
                peer: to_i32(collective.rank, "peer rank")?,
            }),
        ),
        (Operation::Receive, OperationAttributes::Receive(receive)) => (
            receive.group,
            Call::Transfer(Transfer::Receive {
                peer: to_i32(receive.from, "peer rank")?,
            }),
        ),
        _ => return Err(Error::unsupported_operation("cuda graph collective")),
    };
    let rank = distributed::nccl_rank(group, output.device())?;
    let stream = CudaStream::create(output.device())?;
    // The emulator's virtual GPUs record stream work and may allocate host memory of their own as an NCCL call is captured, which a stricter mode refuses.
    let (graph, ()) = stream.capture(StreamCaptureMode::Relaxed, || {
        collective::capture(rank.communicator(), call, input, output, stream.raw())
    })?;
    Ok((graph.into_native(), rank))
}
