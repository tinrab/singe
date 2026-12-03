use std::collections::HashMap;

#[cfg(feature = "cuda")]
use crate::{backend::cuda, testing::maybe_lock_device};
use crate::{
    data_type::DataType,
    device::Device,
    distributed::RankGroup,
    error::Error,
    graph::{Graph, GraphPrepareOptions},
    shape::Shape,
    tensor::Tensor,
};

const SCALES: &[f32] = &[1.0, 10.0, 100.0];

fn check_collectives(devices: &[Device]) {
    let group = RankGroup::create(devices).unwrap();
    let id = group.id();
    let last = devices.len() - 1;
    let results = group
        .run(move |store| {
            let rank = store.rank();
            let shape = Shape::create([2, 2])?;
            let input = |scale: f32| {
                Tensor::from_vec(rank.device, &shape, vec![value(rank.index) * scale; 4])
            };
            let exchange = |tensor: &Tensor| -> Result<Vec<Tensor>, Error> {
                // Each rank passes its tensor to the next around the ring, which rank 0 starts, so no rank waits on one that waits on it.
                let next = (rank.index + 1) % rank.count;
                let previous = (rank.index + rank.count - 1) % rank.count;
                let rows = tensor.sum(&[1], false)?;
                let receive = || rows.receive(id, previous, DataType::F32, 2);
                let passed = if rank.index == 0 {
                    tensor.send(id, next)?;
                    receive()?
                } else {
                    let passed = receive()?;
                    tensor.send(id, next)?;
                    passed
                };
                Ok(vec![
                    passed,
                    tensor.all_reduce(id)?,
                    tensor.all_gather(id, -1)?,
                    tensor.broadcast(id, last)?,
                    tensor.all_gather(id, 0)?.reduce_scatter(id, 0)?,
                ])
            };
            // The capture runs the collectives eagerly, and the compiled graph replays them with inputs scaled by the other scales.
            let (graph, eager) =
                Graph::capture([("x", input(1.0)?)], |inputs| exchange(&inputs[0]))?;
            let mut executor = graph.prepare(GraphPrepareOptions::new(rank.device))?;
            let mut runs = vec![eager];
            for &scale in &SCALES[1..] {
                runs.push(executor.run(&HashMap::from([("x".to_owned(), input(scale)?)]))?);
            }
            runs.into_iter()
                .map(|outputs| {
                    outputs
                        .iter()
                        .map(|output| {
                            Ok((
                                output.shape().dimensions().to_vec(),
                                output.to_vec::<f32>()?,
                            ))
                        })
                        .collect::<Result<Vec<_>, Error>>()
                })
                .collect::<Result<Vec<_>, Error>>()
        })
        .unwrap();
    let ranks = (0..devices.len()).map(value).collect::<Vec<_>>();
    let ranks_count = f32::from(u8::try_from(devices.len()).unwrap());
    let gathered_width = 2 * i64::try_from(devices.len()).unwrap();
    for (index, runs) in results.into_iter().enumerate() {
        for (run, &scale) in runs.iter().zip(SCALES) {
            let scaled =
                |values: &[f32]| values.iter().map(|value| value * scale).collect::<Vec<_>>();
            let row = ranks
                .iter()
                .flat_map(|&value| [value, value])
                .collect::<Vec<_>>();
            let expected = [
                (
                    vec![2, 2],
                    scaled(&[value((index + devices.len() - 1) % devices.len()); 4]),
                ),
                (vec![2, 2], scaled(&[ranks.iter().sum::<f32>(); 4])),
                (
                    vec![2, gathered_width],
                    scaled(&[row.clone(), row].concat()),
                ),
                (vec![2, 2], scaled(&[value(last); 4])),
                (vec![2, 2], scaled(&[ranks_count * value(index); 4])),
            ];
            assert_eq!(run, &expected, "rank {index}, inputs scaled by {scale}");
        }
    }
}

fn value(rank: usize) -> f32 {
    f32::from(u8::try_from(rank + 1).unwrap())
}

#[test]
fn test_host_ranks_communicate() {
    check_collectives(&[Device::Cpu; 3]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_ranks_communicate() {
    singe_cuda_emulator::install_from_env().expect("the backend in `SINGE_EMULATOR` installs");
    let Some(_lock) = maybe_lock_device() else {
        return;
    };
    if cuda::device_count().is_ok_and(|count| count >= 2) {
        check_collectives(&[Device::Cuda(0), Device::Cuda(1)]);
    }
}
