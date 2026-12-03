use crate::backend::registry::{
    LayoutSupport, Operation, OperationSupport,
    support::profile::{data_types::COLLECTIVE_TYPES, providers::NCCL_GRAPH_PROVIDER, support},
};

pub fn operation_support(operation: Operation) -> OperationSupport {
    support(
        operation,
        COLLECTIVE_TYPES,
        COLLECTIVE_TYPES,
        LayoutSupport::RequiresContiguous,
        NCCL_GRAPH_PROVIDER,
    )
}
