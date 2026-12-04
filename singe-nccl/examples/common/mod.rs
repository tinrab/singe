#![allow(dead_code)]

use std::{env, io};

use anyhow::Result;
use singe_cuda::device::Device;

use singe_nccl::local::LocalCommunicatorGroup;

pub(crate) fn create_ranks() -> Result<LocalCommunicatorGroup> {
    let rank_count = env::args().nth(1).map_or(Ok(2), |count| count.parse())?;
    device_count(rank_count)?;
    Ok(LocalCommunicatorGroup::create(&first_devices(rank_count)?)?)
}

pub(crate) fn create_rank_contexts(min_rank_count: usize) -> Result<LocalCommunicatorGroup> {
    let count = device_count(min_rank_count)?;
    Ok(LocalCommunicatorGroup::create(&first_devices(count)?)?)
}

pub(crate) fn create_power_of_two_rank_contexts(
    min_rank_count: usize,
) -> Result<LocalCommunicatorGroup> {
    let count = device_count(min_rank_count)?;
    let rank_count = 1usize << (count.bit_width() - 1);
    Ok(LocalCommunicatorGroup::create(&first_devices(rank_count)?)?)
}

fn device_count(min_rank_count: usize) -> Result<usize> {
    singe_cuda_emulator::install_from_env()?;
    let count = usize::try_from(Device::count()?)?;
    if count < min_rank_count {
        return Err(io::Error::other(format!(
            "this example needs at least {min_rank_count} CUDA devices, found {count}"
        ))
        .into());
    }
    Ok(count)
}

pub(crate) fn first_devices(count: usize) -> Result<Vec<Device>> {
    singe_cuda_emulator::install_from_env()?;
    (0..count)
        .map(|id| -> Result<Device> { Ok(Device::new(i32::try_from(id)?)) })
        .collect()
}

pub(crate) fn rank_indexed_values(rank: i32, len: usize) -> Vec<f32> {
    let rank = rank as f32;
    (0..len)
        .map(|index| rank.mul_add(1000.0, index as f32))
        .collect()
}

pub(crate) fn check_all_equal(actual: &[f32], expected: &[f32], label: &str) -> Result<()> {
    if actual.len() != expected.len() {
        return Err(io::Error::other(format!(
            "{label} length mismatch: expected {}, got {}",
            expected.len(),
            actual.len()
        ))
        .into());
    }

    if let Some(index) = actual
        .iter()
        .zip(expected)
        .position(|(&actual, &expected)| (actual - expected).abs() > f32::EPSILON)
    {
        return Err(io::Error::other(format!(
            "{label} verification failed at index {index}: expected {:.2}, got {:.2}",
            expected[index], actual[index]
        ))
        .into());
    }

    Ok(())
}
