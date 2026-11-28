use std::collections::HashMap;

use crate::{
    backend::registry::Operation,
    data_type::DataType,
    device::Device,
    graph::{Graph, GraphPrepareOptions, GraphProgram, capture::constant},
    shape::Shape,
    tensor::Tensor,
};

fn tensor(dimensions: &[i64], seed: u32) -> Tensor {
    let count = usize::try_from(dimensions.iter().product::<i64>()).unwrap();
    let mut state = seed;
    let values = (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            f32::from(u16::try_from(state >> 16).unwrap()) / 32_768.0 - 1.0
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(
        Device::Cpu,
        Shape::create(dimensions.to_vec()).unwrap(),
        values,
    )
    .unwrap()
}

fn matmuls(graph: &Graph) -> usize {
    let compiled = graph.compile().unwrap();
    compiled
        .ir()
        .operations()
        .iter()
        .filter(|operation| operation.opcode() == Some(Operation::MatMul))
        .count()
}

fn run(graph: &Graph, inputs: &HashMap<String, Tensor>) -> Vec<Vec<f32>> {
    let mut prepared = graph
        .prepare(GraphPrepareOptions::new(Device::Cpu))
        .unwrap();
    prepared
        .run(inputs)
        .unwrap()
        .iter()
        .map(|output| output.cast(DataType::F32).unwrap().to_vec::<f32>().unwrap())
        .collect()
}

fn assert_close(actual: &[Vec<f32>], expected: &[Vec<f32>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-4, "{actual} != {expected}");
        }
    }
}

fn host(tensors: &[Tensor]) -> Vec<Vec<f32>> {
    tensors
        .iter()
        .map(|tensor| tensor.cast(DataType::F32).unwrap().to_vec::<f32>().unwrap())
        .collect()
}

// Linear layers over one input read their weights as `input.matmul(weight.transpose(0, 1))`.
fn projections(input: &Tensor, weights: &[&Tensor]) -> Vec<Tensor> {
    weights
        .iter()
        .map(|weight| input.matmul(&weight.transpose(0, 1).unwrap()).unwrap())
        .collect()
}

// Weights of `rows` rows each and `width` columns, as adjacent row views of one tensor, as `ModelState::join_projection_rows` binds them.
fn joined(rows: &[i64], width: i64, seed: u32) -> Vec<Tensor> {
    let all = tensor(&[rows.iter().sum(), width], seed);
    let mut start = 0;
    rows.iter()
        .map(|&count| {
            let part = all.narrow(0, start, count).unwrap();
            start += count;
            part
        })
        .collect()
}

#[test]
fn test_sibling_projections_merge_and_compute_what_they_did() {
    let inputs = vec![("x", tensor(&[2, 3, 8], 1))];
    let parts = joined(&[4, 6, 5], 8, 2);
    let (graph, _) = Graph::capture(inputs.clone(), |inputs| {
        let weights = [
            constant("first", &parts[0])?,
            constant("second", &parts[1])?,
            constant("third", &parts[2])?,
        ];
        let [a, b, c] = projections(&inputs[0], &[&weights[0], &weights[1], &weights[2]])
            .try_into()
            .unwrap();
        // One sibling's result feeds another step, and each result stays an output.
        Ok(vec![a.clone(), b, c, a.relu()?])
    })
    .unwrap();
    assert_eq!(matmuls(&graph), 1);

    let mut expected = projections(&inputs[0].1, &[&parts[0], &parts[1], &parts[2]]);
    expected.push(expected[0].relu().unwrap());
    let named = HashMap::from([("x".to_owned(), inputs[0].1.clone())]);
    assert_close(&run(&graph, &named), &host(&expected));
}

// What differs in type or depth, reads another left side, or is not joined, is not a sibling.
#[test]
fn test_only_joined_matmuls_of_one_left_side_type_and_depth_merge() {
    let inputs = vec![
        ("x", tensor(&[3, 8], 1)),
        ("y", tensor(&[3, 8], 2)),
        ("deep", tensor(&[3, 6], 3)),
    ];
    let parts = joined(&[4, 4], 8, 4);
    let (half, apart, deep) = (
        tensor(&[4, 8], 5).cast(DataType::F16).unwrap(),
        tensor(&[4, 8], 6),
        tensor(&[4, 6], 7),
    );
    let (graph, _) = Graph::capture(inputs, |inputs| {
        let weight = |name: &str, tensor: &Tensor| constant(name, tensor)?.transpose(0, 1);
        Ok(vec![
            inputs[0].matmul(&weight("same", &parts[0])?)?,
            inputs[0]
                .cast(DataType::F16)?
                .matmul(&weight("half", &half)?)?,
            inputs[0].matmul(&weight("apart", &apart)?)?,
            inputs[1].matmul(&weight("other", &parts[1])?)?,
            inputs[2].matmul(&weight("deep_weight", &deep)?)?,
        ])
    })
    .unwrap();
    assert_eq!(matmuls(&graph), 5);
}

// Preparing with other weights binds what they are, so a merge never reads stale ones.
#[test]
fn test_merged_projections_follow_weights_that_change() {
    let left = tensor(&[3, 8], 1);
    let parts = joined(&[4, 6], 8, 2);
    let inputs = vec![
        ("x", left.clone()),
        ("first", parts[0].clone()),
        ("second", parts[1].clone()),
    ];
    let (mut source, _) = Graph::capture(inputs, |inputs| {
        Ok(projections(&inputs[0], &[&inputs[1], &inputs[2]]))
    })
    .unwrap();
    source
        .add_static_initializer("first", parts[0].clone())
        .unwrap();
    source
        .add_static_initializer("second", parts[1].clone())
        .unwrap();
    assert_eq!(matmuls(&source), 1);

    let program = GraphProgram::create(&source).unwrap();
    let bind = |parts: &[Tensor]| {
        program
            .bind_state(&HashMap::from([
                ("first".to_owned(), parts[0].clone()),
                ("second".to_owned(), parts[1].clone()),
            ]))
            .unwrap()
    };
    let changed = joined(&[4, 6], 8, 12);
    let mut prepared = program
        .prepare(&bind(&parts), GraphPrepareOptions::new(Device::Cpu))
        .unwrap();
    prepared.rebind_state(&bind(&changed)).unwrap();
    let outputs = prepared
        .run(&HashMap::from([("x".to_owned(), left.clone())]))
        .unwrap();
    assert_close(
        &host(&outputs),
        &host(&projections(&left, &[&changed[0], &changed[1]])),
    );

    // A run cannot replace static state, merged or not.
    assert!(
        prepared
            .run(&HashMap::from([
                ("x".to_owned(), left),
                ("first".to_owned(), tensor(&[4, 8], 22)),
            ]))
            .is_err()
    );
}

// A weight a run may replace stays apart, since a joined view would go on reading the old one.
#[test]
fn test_weights_a_run_may_replace_do_not_merge() {
    let left = tensor(&[3, 8], 1);
    let parts = joined(&[4, 6], 8, 2);
    let inputs = vec![
        ("x", left.clone()),
        ("first", parts[0].clone()),
        ("second", parts[1].clone()),
    ];
    let (mut source, _) = Graph::capture(inputs, |inputs| {
        Ok(projections(&inputs[0], &[&inputs[1], &inputs[2]]))
    })
    .unwrap();
    source.add_initializer("first", parts[0].clone()).unwrap();
    source.add_initializer("second", parts[1].clone()).unwrap();
    assert_eq!(matmuls(&source), 2);

    let replaced = tensor(&[4, 8], 22);
    let mut prepared = source
        .prepare(GraphPrepareOptions::new(Device::Cpu))
        .unwrap();
    let outputs = prepared
        .run(&HashMap::from([
            ("x".to_owned(), left.clone()),
            ("first".to_owned(), replaced.clone()),
        ]))
        .unwrap();
    assert_close(
        &host(&outputs[..1]),
        &host(&projections(&left, &[&replaced])),
    );
}
