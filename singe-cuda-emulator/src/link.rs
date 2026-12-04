use std::{
    ffi::{c_char, c_uint, c_void},
    ptr, slice,
};

use singe_cuda_sys::driver;

use crate::{
    driver_api,
    machine::{machine, size, status, store},
};

#[derive(Default)]
pub(crate) struct Link {
    inputs: Vec<String>,
    image: Vec<u8>,
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLinkCreate_v2"))]
pub(crate) unsafe extern "C" fn create(
    _count: c_uint,
    _options: *mut driver::CUjit_option,
    _values: *mut *mut c_void,
    link: *mut driver::CUlinkState,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let handle = {
            let mut state = machine.state();
            let handle = state.handle();
            state.links.insert(handle, Link::default());
            handle
        };
        // SAFETY: `link` is the caller's output slot.
        unsafe { store(link, ptr::without_provenance_mut(handle)) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLinkAddData_v2"))]
pub(crate) unsafe extern "C" fn add_data(
    link: driver::CUlinkState,
    kind: driver::CUjitInputType,
    data: *mut c_void,
    bytes: driver::size_t,
    _name: *const c_char,
    _count: c_uint,
    _options: *mut driver::CUjit_option,
    _values: *mut *mut c_void,
) -> driver::CUresult {
    status(|| {
        if data.is_null() {
            return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
        }

        let text = match kind {
            driver::CUjitInputType::CU_JIT_INPUT_PTX => {
                // SAFETY: the caller passes `bytes` bytes of PTX text.
                let bytes = unsafe { slice::from_raw_parts(data.cast::<u8>(), size(bytes)?) };
                let end = bytes
                    .iter()
                    .position(|&byte| byte == 0)
                    .unwrap_or(bytes.len());
                String::from_utf8(bytes[..end].to_vec())
                    .map_err(|_| driver::CUresult::CUDA_ERROR_INVALID_PTX)?
            }
            driver::CUjitInputType::CU_JIT_INPUT_FATBINARY => {
                // SAFETY: the caller passes a fatbin.
                unsafe { driver_api::module_text(data) }?
            }
            _ => return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED),
        };
        machine()?
            .state()
            .links
            .get_mut(&link.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .inputs
            .push(text);
        Ok(())
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLinkComplete"))]
pub(crate) unsafe extern "C" fn complete(
    link: driver::CUlinkState,
    image: *mut *mut c_void,
    bytes: *mut driver::size_t,
) -> driver::CUresult {
    status(|| {
        let machine = machine()?;
        let (start, len) = {
            let mut state = machine.state();
            let link = state
                .links
                .get_mut(&link.addr())
                .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            // One PTX input is a whole module; joining several needs the relocatable linking that `-rdc=true` programs also wait for.
            let [text] = link.inputs.as_slice() else {
                return Err(driver::CUresult::CUDA_ERROR_NOT_SUPPORTED);
            };

            let mut linked = text.clone().into_bytes();
            linked.push(0);
            link.image = linked;
            let image = (link.image.as_ptr(), link.image.len());
            drop(state);
            image
        };
        // SAFETY: `image` is the caller's output slot; the image stays in the link until it is destroyed.
        unsafe { store(image, start.cast_mut().cast()) }?;
        if bytes.is_null() {
            return Ok(());
        }

        // SAFETY: `bytes` is the caller's output slot.
        unsafe { store(bytes, len as driver::size_t) }
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "cuLinkDestroy"))]
pub(crate) unsafe extern "C" fn destroy(link: driver::CUlinkState) -> driver::CUresult {
    status(|| {
        machine()?
            .state()
            .links
            .remove(&link.addr())
            .ok_or(driver::CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Ok(())
    })
}
