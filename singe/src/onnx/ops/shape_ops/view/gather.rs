use singe_onnx::Node;

use crate::{
    backend::{
        registry::{Operation, OperationAttributes},
        spec,
    },
    data_type::DataType,
    error::{Error as SingeError, Result as SingeResult},
    graph::{GraphOperationInputs, GraphOperationOutput, GraphOperationRequest, capture},
    onnx::{
        attributes::Attributes,
        error::{Error, Result},
        importer::{ImportedValue, Importer},
        ops::{expect_input_count, expect_outputs, register_node_outputs},
        utility::{node_label, node_name},
    },
    shape::{Shape, transform::normalize_dim},
    tensor::Tensor,
};

pub fn lower_gather(importer: &mut Importer, node: &Node) -> Result<()> {
    expect_input_count(importer, node, 2)?;
    expect_outputs(importer, node, 1)?;
    if importer.lower_metadata_gather(node)? {
        return Ok(());
    }

    let plan = gather_plan(importer, node)?;
    let device = importer.options().device;
    let id = importer
        .graph()
        .add_operation_request(GraphOperationRequest::new(
            node_name(node),
            GraphOperationInputs::new(
                Operation::Take,
                OperationAttributes::IndexSelect(plan.axis),
                vec![plan.input.node, plan.indices.node],
            ),
            GraphOperationOutput::new(plan.input.data_type, plan.shape.clone(), device),
        ))?;
    register_node_outputs(
        importer,
        node,
        vec![ImportedValue::new(id, plan.input.data_type, plan.shape)],
    )
}

pub struct GatherPlan {
    pub(crate) input: ImportedValue,
    pub(crate) indices: ImportedValue,
    pub(crate) axis: i64,
    pub(crate) shape: Shape,
}

pub fn gather_plan(importer: &Importer, node: &Node) -> Result<GatherPlan> {
    let attrs = Attributes::create(node)?;
    let input = importer.required_input(node, 0)?;
    let indices = importer.required_input(node, 1)?;
    validate_indices(importer, node, &indices)?;
    let axis = normalized_axis(node, &attrs, &input)?;
    let shape =
        spec::gather_problem(&input.shape, &indices.shape, axis, "onnx gather")?.output_shape;
    Ok(GatherPlan {
        input,
        indices,
        axis,
        shape,
    })
}

fn validate_indices(importer: &Importer, node: &Node, indices: &ImportedValue) -> Result<()> {
    if !matches!(indices.data_type, DataType::I32 | DataType::I64) {
        return Err(Error::unsupported_operator(
            node.domain.as_deref(),
            "Gather",
            importer.opset_version(node.domain.as_deref()),
            "indices must be i32 or i64",
        ));
    }
    Ok(())
}

fn normalized_axis(node: &Node, attrs: &Attributes, input: &ImportedValue) -> Result<i64> {
    let axis = attrs.int("axis", 0)?;
    normalize_dim(axis, input.shape.rank()).map_err(|_| {
        Error::invalid_attribute(
            node_label(node),
            "axis",
            format!(
                "expected axis in input rank {}, got {axis}",
                input.shape.rank()
            ),
        )
    })
}

pub fn lower_gather_nd(importer: &mut Importer, node: &Node) -> Result<()> {
    expect_input_count(importer, node, 2)?;
    expect_outputs(importer, node, 1)?;
    if Attributes::create(node)?.int("batch_dims", 0)? != 0 {
        return Err(refuse(importer, node, "a nonzero batch_dims"));
    }

    let input = importer.required_input(node, 0)?;
    let indices = importer.required_input(node, 1)?;
    if !matches!(indices.data_type, DataType::I32 | DataType::I64) {
        return Err(refuse(importer, node, "indices that are not i32 or i64"));
    }

    let operands = [input.node, indices.node];
    if !importer.have_fixed_shapes(&operands)? {
        return Err(refuse(importer, node, "inputs with run-time axes"));
    }

    let device = importer.options().device;
    let [id] = importer
        .graph()
        .append_traced(&operands, device, |inputs| {
            let [input, indices] = inputs else {
                return Err(SingeError::missing_input("gathernd"));
            };
            Ok(vec![gather_nd(input, indices)?])
        })?[..]
    else {
        return Err(refuse(importer, node, "a gather without one result"));
    };
    let traced = importer.graph().required_node(id)?;
    let value = ImportedValue::new(id, traced.output_data_type(), traced.output_shape().clone());
    register_node_outputs(importer, node, vec![value])
}

fn gather_nd(input: &Tensor, indices: &Tensor) -> SingeResult<Tensor> {
    let dimensions = input.shape().dimensions();
    let depth = indices
        .shape()
        .dimensions()
        .last()
        .and_then(|&depth| usize::try_from(depth).ok())
        .filter(|&depth| depth <= dimensions.len())
        .ok_or_else(|| SingeError::invalid_argument("gathernd index depth"))?;
    let (addressed, rest) = dimensions.split_at(depth);
    let mut strides = vec![1; depth];
    for axis in (1..depth).rev() {
        strides[axis - 1] = strides[axis] * addressed[axis];
    }

    let indices = indices.cast(DataType::I64)?;
    let vector = |values: Vec<i64>| {
        capture::literal(input.device(), |device| {
            let length = i64::try_from(values.len())
                .map_err(|_| SingeError::invalid_argument("gathernd vector length"))?;
            Tensor::from_vec(device, Shape::create([length])?, values)
        })
    };
    let zero = vector(vec![0; depth])?;
    let extents = vector(addressed.to_vec())?;
    let wrapped = indices.add(&indices.less(&zero)?.cast(DataType::I64)?.mul(&extents)?)?;
    let flat = wrapped.mul(&vector(strides)?)?.sum(&[-1], false)?;
    let mut rows = vec![addressed.iter().product::<i64>()];
    rows.extend_from_slice(rest);
    input.reshape(rows)?.take(0, &flat)
}

fn refuse(importer: &Importer, node: &Node, reason: &str) -> Error {
    Error::unsupported_operator(
        node.domain.as_deref(),
        &node.operator_type,
        importer.opset_version(node.domain.as_deref()),
        reason,
    )
}
