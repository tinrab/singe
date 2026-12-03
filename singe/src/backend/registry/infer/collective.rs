use crate::{
    backend::registry::{
        Operation, OperationAttributes, OperationInference, infer::InferenceContext,
    },
    error::Result,
    shape::Shape,
    utility::to_i64,
};

pub fn collective(context: &InferenceContext<'_>) -> Result<OperationInference> {
    let collective = context.attributes(OperationAttributes::collective)?;
    if context.operation != Operation::AllGather {
        return Ok(context.same_type(context.shape()));
    }

    // Each rank's tensor is one row of the gathered tensor, in rank order.
    let mut dimensions = vec![to_i64(collective.ranks, "ranks")?];
    dimensions.extend_from_slice(context.shape().dimensions());
    Ok(context.same_type(&Shape::create(dimensions)?))
}

pub fn receive(context: &InferenceContext<'_>) -> Result<OperationInference> {
    let receive = context.attributes(OperationAttributes::receive)?;
    let mut dimensions = context.shape().dimensions().to_vec();
    dimensions.push(receive.width);
    Ok(context.finish(&Shape::create(dimensions)?, receive.data_type))
}
