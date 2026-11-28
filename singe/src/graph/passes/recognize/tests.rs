use std::{collections::HashMap, f64::consts};

use singe_core::assert_close;

use crate::{
    backend::registry::Operation,
    device::Device,
    error::Result,
    graph::{
        Graph, GraphPrepareOptions, capture,
        ir::OperationNode,
        passes::{GraphPassKind, GraphPassPipeline},
        test_support::patterned_tensor,
    },
    tensor::Tensor,
};

fn values(dimensions: &[i64], seed: usize) -> Tensor {
    patterned_tensor(Device::Cpu, dimensions, seed)
}

fn opcodes(operations: &[OperationNode]) -> Vec<Operation> {
    operations
        .iter()
        .filter_map(OperationNode::opcode)
        .collect()
}

// Checks that the prepared `graph`, captured from `function` of `inputs`, gives the eager result.
fn assert_matches_eager(
    graph: &Graph,
    inputs: &[(&str, Tensor)],
    function: impl Fn(&[Tensor]) -> Result<Tensor>,
) {
    let tensors = inputs
        .iter()
        .map(|(_, tensor)| tensor.clone())
        .collect::<Vec<_>>();
    let expected = function(&tensors).unwrap().to_vec::<f32>().unwrap();
    let mut prepared = graph
        .prepare(GraphPrepareOptions::new(Device::Cpu))
        .unwrap();
    let inputs = inputs
        .iter()
        .map(|(name, tensor)| ((*name).to_owned(), tensor.clone()))
        .collect::<HashMap<_, _>>();
    let actual = prepared.run(&inputs).unwrap()[0].to_vec::<f32>().unwrap();
    assert_close!(&actual, &expected, 1e-5);
}

// Captures `function` of one `[3, 8]` input, then checks that the compiled graph runs `expected` and none of `absent`, and gives the eager result.
fn assert_recognized(
    function: impl Fn(&Tensor) -> Result<Tensor>,
    expected: Operation,
    absent: &[Operation],
) {
    let inputs = [("x", values(&[3, 8], 1))];
    let (graph, _) =
        Graph::capture(inputs.clone(), |inputs| Ok(vec![function(&inputs[0])?])).unwrap();
    let operations = opcodes(graph.compile().unwrap().ir().operations());
    assert!(operations.contains(&expected), "{operations:?}");
    for operation in absent {
        assert!(!operations.contains(operation), "{operations:?}");
    }

    assert_matches_eager(&graph, &inputs, |inputs| function(&inputs[0]));
}

#[test]
fn test_rms_norm_spellings_become_rms_norm() {
    let variance = |x: &Tensor| x.mul(x)?.mean(&[-1], true)?.add_scalar(1e-6);
    assert_recognized(
        |x| x.mul(&variance(x)?.rsqrt()?),
        Operation::RmsNorm,
        &[Operation::Mean, Operation::Rsqrt],
    );
    assert_recognized(
        |x| x.div(&variance(x)?.sqrt()?),
        Operation::RmsNorm,
        &[Operation::Mean, Operation::Sqrt],
    );
    assert_recognized(
        |x| {
            let squared = x.pow_scalar(2.0)?.mean(&[1], true)?.add_scalar(1e-5)?;
            squared.sqrt()?.reciprocal()?.mul(x)
        },
        Operation::RmsNorm,
        &[Operation::Mean, Operation::Reciprocal],
    );
}

#[test]
fn test_centered_rms_norm_becomes_layer_norm() {
    assert_recognized(
        |x| {
            let centered = x.sub(&x.mean(&[-1], true)?)?;
            let variance = centered.mul(&centered)?.mean(&[-1], true)?;
            centered.mul(&variance.add_scalar(1e-5)?.rsqrt()?)
        },
        Operation::LayerNorm,
        &[Operation::Mean, Operation::RmsNorm],
    );
}

#[test]
fn test_softmax_spellings_become_softmax_and_log_softmax() {
    let shifted = |x: &Tensor| x.sub(&x.max_reduce(&[-1], true)?);
    assert_recognized(
        |x| {
            let exponentials = shifted(x)?.exp()?;
            exponentials.div(&exponentials.sum(&[-1], true)?)
        },
        Operation::Softmax,
        &[Operation::Exp, Operation::Max],
    );
    assert_recognized(
        |x| x.exp()?.div(&x.exp()?.sum(&[1], true)?),
        Operation::Softmax,
        &[Operation::Sum],
    );
    assert_recognized(
        |x| {
            let shifted = shifted(x)?;
            shifted.sub(&shifted.exp()?.sum(&[-1], true)?.log()?)
        },
        Operation::LogSoftmax,
        &[Operation::Exp, Operation::Log],
    );
}

#[test]
fn test_activation_spellings_become_gelu_and_silu() {
    assert_recognized(
        |x| {
            let erf = x.div_scalar(consts::SQRT_2)?.erf()?.add_scalar(1.0)?;
            x.mul(&erf)?.mul_scalar(0.5)
        },
        Operation::GeluExact,
        &[Operation::Erf],
    );
    assert_recognized(
        |x| {
            let cubic = x.pow_scalar(3.0)?.mul_scalar(0.044_715)?;
            let inner = x.add(&cubic)?.mul_scalar((2.0 / consts::PI).sqrt())?;
            x.mul_scalar(0.5)?.mul(&inner.tanh()?.add_scalar(1.0)?)
        },
        Operation::Gelu,
        &[Operation::Tanh],
    );
    assert_recognized(
        |x| x.sigmoid()?.mul(x),
        Operation::Silu,
        &[Operation::Sigmoid],
    );
}

#[test]
fn test_spelled_out_attention_becomes_attention() {
    // Scaled queries and keys, an additive mask, and the guard that zeroes rows with every key hidden, as exporters write attention.
    let inputs = [
        ("q", values(&[2, 2, 4, 8], 3)),
        ("k", values(&[2, 2, 4, 8], 4)),
        ("v", values(&[2, 2, 4, 8], 5)),
        ("mask", values(&[2, 1, 1, 4], 6)),
    ];
    let attention = |inputs: &[Tensor]| -> Result<Tensor> {
        let [q, k, v, mask] = inputs else {
            unreachable!();
        };
        let scale = 8.0_f64.powf(-0.25);
        let scores = q
            .mul_scalar(scale)?
            .matmul(&k.transpose(-1, -2)?.mul_scalar(scale)?)?
            .add(mask)?;
        let probabilities = scores.softmax(-1)?;
        let zero = capture::scalar(Device::Cpu, 0.0_f32)?;
        Tensor::where_select(&probabilities.isnan()?, &zero, &probabilities)?.matmul(v)
    };
    let (graph, _) = Graph::capture(inputs.clone(), |inputs| Ok(vec![attention(inputs)?])).unwrap();
    let (recognized, _) = GraphPassPipeline::new(vec![
        GraphPassKind::RecognizeAttention,
        GraphPassKind::PruneDeadNodes,
    ])
    .normalize(&graph)
    .unwrap();
    let operations = opcodes(recognized.to_ir().unwrap().operations());
    assert!(
        operations.contains(&Operation::ScaledDotProductAttention),
        "{operations:?}"
    );
    assert!(!operations.contains(&Operation::Softmax), "{operations:?}");
    assert_matches_eager(&graph, &inputs, attention);
}

#[test]
fn test_near_misses_stay_primitive() {
    // A mean over the first axis is not a row normalization, and a sum that drops its axis is not a softmax denominator.
    let input = values(&[3, 8], 2);
    let (graph, _) = Graph::capture([("x", input)], |inputs| {
        let x = &inputs[0];
        let columns = x.mul(&x.mul(x)?.mean(&[0], true)?.add_scalar(1e-6)?.rsqrt()?)?;
        let dropped = x.exp()?.sum(&[-1], false)?.unsqueeze(-1)?;
        Ok(vec![columns, x.exp()?.div(&dropped)?])
    })
    .unwrap();
    let operations = opcodes(graph.compile().unwrap().ir().operations());
    assert!(!operations.contains(&Operation::RmsNorm), "{operations:?}");
    assert!(!operations.contains(&Operation::Softmax), "{operations:?}");
}
