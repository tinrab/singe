use crate::{
    backend::registry::{
        Operation, OperationAttributes, OperationInference, infer::InferenceContext,
    },
    error::{Error, Result},
    shape::Shape,
    utility::to_i64,
};

pub fn collective(context: &InferenceContext<'_>) -> Result<OperationInference> {
    let collective = context.attributes(OperationAttributes::collective)?;
    let ranks = to_i64(collective.ranks, "ranks")?;
    match context.operation {
        // Each rank's tensor is one row of the gathered tensor, in rank order.
        Operation::AllGather => {
            let mut dimensions = vec![ranks];
            dimensions.extend_from_slice(context.shape().dimensions());
            Ok(context.same_type(&Shape::create(dimensions)?))
        }
        // Each rank keeps the sum of every rank's row at its own index.
        Operation::ReduceScatter => match context.shape().dimensions() {
            [rows, rest @ ..] if *rows == ranks => {
                Ok(context.same_type(&Shape::create(rest.to_vec())?))
            }
            _ => Err(Error::invalid_argument(format!(
                "a reduce-scatter over {ranks} ranks of a tensor without a leading axis of {ranks} rows"
            ))),
        },
        _ => Ok(context.same_type(context.shape())),
    }
}

pub fn receive(context: &InferenceContext<'_>) -> Result<OperationInference> {
    let receive = context.attributes(OperationAttributes::receive)?;
    let mut dimensions = context.shape().dimensions().to_vec();
    dimensions.push(receive.width);
    Ok(context.finish(&Shape::create(dimensions)?, receive.data_type))
}
