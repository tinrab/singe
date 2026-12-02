#[cfg(feature = "cuda")]
use crate::{backend::cuda, testing::maybe_lock_device};
use crate::{
    data_type::DataType, device::Device, distributed::RankGroup, error::Error, shape::Shape,
    tensor::Tensor,
};

fn check_collectives(devices: &[Device]) {
    let group = RankGroup::create(devices).unwrap();
    let id = group.id();
    let last = devices.len() - 1;
    let results = group
        .run(move |store| {
            let rank = store.rank();
            let tensor = Tensor::from_vec(
                rank.device,
                &Shape::create([2, 2])?,
                vec![value(rank.index); 4],
            )?;
            let gathered = tensor.all_gather(id, -1)?;
            // Each rank passes its tensor to the next around the ring, which rank 0 starts, so no rank waits on one that waits on it.
            let next = (rank.index + 1) % rank.count;
            let previous = (rank.index + rank.count - 1) % rank.count;
            let receive = || {
                Tensor::receive(
                    id,
                    previous,
                    rank.device,
                    DataType::F32,
                    tensor.shape().clone(),
                )
            };
            let passed = if rank.index == 0 {
                tensor.send(id, next)?;
                receive()?
            } else {
                let passed = receive()?;
                tensor.send(id, next)?;
                passed
            };
            Ok::<_, Error>((
                passed.to_vec::<f32>()?,
                tensor.all_reduce(id)?.to_vec::<f32>()?,
                gathered.shape().dimensions().to_vec(),
                gathered.to_vec::<f32>()?,
                tensor.broadcast(id, last)?.to_vec::<f32>()?,
            ))
        })
        .unwrap();
    let ranks = (0..devices.len()).map(value).collect::<Vec<_>>();
    let row = ranks
        .iter()
        .flat_map(|&value| [value, value])
        .collect::<Vec<_>>();
    for (index, (passed, sum, gathered_shape, gathered, broadcast)) in
        results.into_iter().enumerate()
    {
        assert_eq!(
            passed,
            [value((index + devices.len() - 1) % devices.len()); 4]
        );
        assert_eq!(sum, [ranks.iter().sum::<f32>(); 4]);
        assert_eq!(
            gathered_shape,
            [2, 2 * i64::try_from(devices.len()).unwrap()]
        );
        assert_eq!(gathered, [row.clone(), row.clone()].concat());
        assert_eq!(broadcast, [value(last); 4]);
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
