use std::{error::Error as StdError, io::Error as IoError};

use thiserror::Error;

use crate::{data_type::DataType, device::Device, distributed::GroupId};

#[derive(Error, Debug)]
#[non_exhaustive]
pub enum DistributedError {
    #[error("rank {rank} failed")]
    Rank {
        rank: usize,
        #[source]
        source: Box<dyn StdError + Send + Sync>,
    },

    #[error("rank {rank} panicked")]
    Panicked { rank: usize },

    #[error("rank group failed, and its ranks no longer run the same steps")]
    Failed,

    #[error("rank thread stopped")]
    Stopped,

    #[error("rank thread could not start")]
    Spawn(#[source] IoError),

    #[error("rank group has no devices")]
    Empty,

    #[error("rank group cannot run on {device}")]
    Device { device: Device },

    #[error("rank group mixes {first} and {other}")]
    MixedDevices { first: Device, other: Device },

    #[error("rank group repeats {device} at rank {rank}")]
    Repeated { device: Device, rank: usize },

    #[error("device sets hold only cuda:0 to cuda:63, not {device}")]
    DeviceSet { device: Device },

    #[error("devices of a set must ascend, and {device} does not")]
    Unordered { device: Device },

    #[error("collective of {group} on a thread that is not one of its ranks")]
    NotMember { group: GroupId },

    #[error("collective device mismatch: expected {expected}, got {device}")]
    WrongDevice { device: Device, expected: Device },

    #[error("{group} runs on the host, which no compiled cuda graph calls")]
    HostCaptured { group: GroupId },

    #[error("collectives do not support {data_type}")]
    DataType { data_type: DataType },

    #[error("root rank {root} is outside a group of {count}")]
    Root { root: usize, count: usize },

    #[error("peer rank {peer} is outside a group of {count}")]
    Peer { peer: usize, count: usize },

    #[error("rank {rank} names itself as its peer")]
    OwnPeer { rank: usize },

    #[error("rank {from} sent a tensor of another type or shape than its receiver expects")]
    Received { from: usize },

    #[error("rank store has no value of the requested type under its key")]
    Stored,
}
