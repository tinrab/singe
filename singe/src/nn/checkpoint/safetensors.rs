// The safetensors format: a little-endian u64 header length, a JSON header naming each tensor's type, shape, and byte range, then the tensors' bytes.

use std::fs::File;

use safetensors::{
    Dtype, SafeTensorError, SafeTensors,
    tensor::{self, Metadata, TensorView},
};

use super::shard::{StoredTensor, read_exact_at, to_usize_u64};
use crate::{
    data_type::DataType,
    error::{Error, Result},
    shape::Shape,
    tensor::Tensor,
    utility::{to_i64, to_usize},
};

const LARGEST_HEADER: u64 = 100_000_000;

pub fn index(file: &File) -> Result<Vec<(String, StoredTensor)>> {
    let mut length = [0; 8];
    read_exact_at(file, 0, &mut length)?;
    let length = u64::from_le_bytes(length);
    if length > LARGEST_HEADER {
        return Err(SafeTensorError::HeaderTooLarge.into());
    }

    let mut header = vec![0; to_usize_u64(length)?];
    read_exact_at(file, 8, &mut header)?;
    let metadata: Metadata =
        serde_json::from_slice(&header).map_err(SafeTensorError::InvalidHeaderDeserialization)?;
    let data = length + 8;
    if file.metadata()?.len() != data + metadata.data_len() as u64 {
        return Err(SafeTensorError::MetadataIncompleteBuffer.into());
    }
    stored(&metadata, data)
}

pub fn index_bytes(bytes: &[u8]) -> Result<Vec<(String, StoredTensor)>> {
    let (header, metadata) = SafeTensors::read_metadata(bytes)?;
    stored(&metadata, header as u64 + 8)
}

fn stored(metadata: &Metadata, data: u64) -> Result<Vec<(String, StoredTensor)>> {
    metadata
        .offset_keys()
        .into_iter()
        .map(|name| {
            let info = metadata
                .info(&name)
                .ok_or_else(|| Error::missing_input(format!("checkpoint tensor `{name}`")))?;
            let shape = Shape::create(
                info.shape
                    .iter()
                    .map(|&dimension| to_i64(dimension, "checkpoint dimension"))
                    .collect::<Result<Vec<_>>>()?,
            )?;
            let (start, end) = info.data_offsets;
            let stored = StoredTensor {
                data_type: DataType::try_from(info.dtype)?,
                shape,
                bytes: data + start as u64..data + end as u64,
            };
            Ok((name, stored))
        })
        .collect()
}

pub fn serialize<'a>(tensors: impl IntoIterator<Item = (&'a str, &'a Tensor)>) -> Result<Vec<u8>> {
    let owned = tensors
        .into_iter()
        .map(|(name, tensor)| {
            let dimensions = tensor
                .shape()
                .dimensions()
                .iter()
                .map(|&dimension| to_usize(dimension, "checkpoint dimension"))
                .collect::<Result<Vec<_>>>()?;
            Ok((
                name,
                Dtype::try_from(tensor.data_type())?,
                dimensions,
                tensor.to_bytes()?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let views = owned
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            Ok((*name, TensorView::new(*dtype, shape.clone(), bytes)?))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(tensor::serialize(views, None)?)
}
