use std::{
    ffi::{c_int, c_void},
    io::Read,
    slice,
};

use ruzstd::decoding::StreamingDecoder;
use singe_cuda_sys::driver;

const WRAPPER_MAGIC: u32 = 0x4662_43B1;

const WHOLE_PROGRAM: c_int = 1;

const BLOB_MAGIC: u32 = 0xBA55_ED50;

const BLOB_HEADER_BYTES: usize = 16;

const ENTRY_HEADER_BYTES: usize = 64;

const PTX_KIND: u16 = 1;

const ZSTD_COMPRESSED: u64 = 0x8000;

const EMULATED_ARCHITECTURE: u32 = 90;

#[repr(C)]
struct Wrapper {
    magic: c_int,
    version: c_int,
    data: *const u8,
    filename_or_fatbins: *const c_void,
}

struct Entry<'a> {
    architecture: u32,
    payload: &'a [u8],
    compressed: bool,
}

pub(crate) unsafe fn ptx(wrapper: *const c_void) -> Result<Option<String>, driver::CUresult> {
    // SAFETY: the caller passes nvcc's wrapper.
    let wrapper = unsafe { wrapper.cast::<Wrapper>().as_ref() }
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if wrapper.magic.cast_unsigned() != WRAPPER_MAGIC || wrapper.data.is_null() {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_IMAGE);
    }

    // Programs built with `-rdc=true` register their device code for the runtime to link, which the emulator does not do.
    if wrapper.version != WHOLE_PROGRAM {
        return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }

    // SAFETY: the wrapper points at a fatbin blob.
    unsafe { blob_ptx(wrapper.data) }
}

pub(crate) fn is_blob(image: *const u8) -> bool {
    BLOB_MAGIC
        .to_le_bytes()
        .iter()
        .enumerate()
        .all(|(index, &byte)| {
            // SAFETY: no magic byte is 0, so the scan stops at the latest on the nul that ends PTX text.
            let found = unsafe { image.add(index).read() };
            found == byte
        })
}

pub(crate) unsafe fn blob_ptx(data: *const u8) -> Result<Option<String>, driver::CUresult> {
    // SAFETY: a blob starts with its header.
    let header = unsafe { slice::from_raw_parts(data, BLOB_HEADER_BYTES) };
    if read_u32(header, 0)? != BLOB_MAGIC {
        return Err(driver::CUresult::CUDA_ERROR_INVALID_IMAGE);
    }

    let entries_bytes = usize::try_from(read_u64(header, 8)?)
        .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
    // SAFETY: the header gives the size of the entries that follow it.
    let blob = unsafe { slice::from_raw_parts(data, BLOB_HEADER_BYTES + entries_bytes) };
    select(blob)
}

fn select(blob: &[u8]) -> Result<Option<String>, driver::CUresult> {
    let mut chosen: Option<Entry<'_>> = None;
    let mut offset = BLOB_HEADER_BYTES;
    while offset + ENTRY_HEADER_BYTES <= blob.len() {
        let entry = &blob[offset..];
        let kind = read_u16(entry, 0)?;
        let header_bytes = read_u32(entry, 4)? as usize;
        let payload_bytes = usize::try_from(read_u64(entry, 8)?)
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        let payload = entry
            .get(header_bytes..header_bytes + payload_bytes)
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        let architecture = read_u32(entry, 28)?;
        let compressed = read_u64(entry, 40)? & ZSTD_COMPRESSED != 0;
        if kind == PTX_KIND
            && architecture <= EMULATED_ARCHITECTURE
            && chosen
                .as_ref()
                .is_none_or(|entry| architecture > entry.architecture)
        {
            let payload = if compressed {
                let frame_bytes = read_u32(entry, 16)? as usize;
                payload
                    .get(..frame_bytes)
                    .ok_or(driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?
            } else {
                payload
            };
            chosen = Some(Entry {
                architecture,
                payload,
                compressed,
            });
        }

        offset += header_bytes + payload_bytes;
    }

    let Some(entry) = chosen else {
        return Ok(None);
    };
    let mut text = Vec::new();
    if entry.compressed {
        let mut decoder = StreamingDecoder::new(entry.payload)
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        decoder
            .read_to_end(&mut text)
            .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_IMAGE)?;
    } else {
        text.extend_from_slice(entry.payload);
    }

    while text.last() == Some(&0) {
        text.pop();
    }
    String::from_utf8(text)
        .map(Some)
        .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_PTX)
}

fn field<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], driver::CUresult> {
    bytes
        .get(offset..offset + N)
        .and_then(|field| field.try_into().ok())
        .ok_or(driver::CUresult::CUDA_ERROR_INVALID_IMAGE)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, driver::CUresult> {
    field(bytes, offset).map(u16::from_le_bytes)
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, driver::CUresult> {
    field(bytes, offset).map(u32::from_le_bytes)
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, driver::CUresult> {
    field(bytes, offset).map(u64::from_le_bytes)
}
