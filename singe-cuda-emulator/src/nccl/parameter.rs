use std::{
    ffi::{c_char, c_int, c_void},
    ptr,
};

use singe_nccl_sys as sys;

use crate::{
    machine::store,
    nccl::{invalid, outcome},
};

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclParamBind"))]
pub(crate) unsafe extern "C" fn bind(
    _handle: *mut sys::ncclParamHandle_t,
    _key: *const c_char,
) -> sys::ncclResult_t {
    // The emulator reads none of NCCL's tunables, so it registers no parameter: every key is unknown, and no handle exists for the getters to read.
    sys::ncclResult_t::ncclInvalidArgument
}

macro_rules! getters {
    ($($name:ident: $ty:ty => $symbol:literal),+ $(,)?) => {
        $(
            #[cfg_attr(feature = "c-library", unsafe(export_name = $symbol))]
            pub(crate) unsafe extern "C" fn $name(
                _handle: sys::ncclParamHandle_t,
                _value: *mut $ty,
            ) -> sys::ncclResult_t {
                sys::ncclResult_t::ncclInvalidArgument
            }
        )+
    };
}

getters! {
    get_i8: i8 => "ncclParamGetI8",
    get_i16: i16 => "ncclParamGetI16",
    get_i32: i32 => "ncclParamGetI32",
    get_i64: i64 => "ncclParamGetI64",
    get_u8: u8 => "ncclParamGetU8",
    get_u16: u16 => "ncclParamGetU16",
    get_u32: u32 => "ncclParamGetU32",
    get_u64: u64 => "ncclParamGetU64",
    get_string: *const c_char => "ncclParamGetStr",
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclParamGet"))]
pub(crate) unsafe extern "C" fn get(
    _handle: sys::ncclParamHandle_t,
    _value: *mut c_void,
    _capacity: c_int,
    _length: *mut c_int,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidArgument
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclParamGetParameter"))]
pub(crate) unsafe extern "C" fn get_parameter(
    _key: *const c_char,
    _value: *mut *const c_char,
    _length: *mut c_int,
) -> sys::ncclResult_t {
    sys::ncclResult_t::ncclInvalidArgument
}

#[cfg_attr(
    feature = "c-library",
    unsafe(export_name = "ncclParamGetAllParameterKeys")
)]
pub(crate) unsafe extern "C" fn keys(
    table: *mut *mut *const c_char,
    length: *mut c_int,
) -> sys::ncclResult_t {
    outcome(|| {
        // SAFETY: `table` is the caller's output slot.
        unsafe { store(table, ptr::null_mut()) }.map_err(invalid)?;
        // SAFETY: `length` is the caller's output slot.
        unsafe { store(length, 0) }.map_err(invalid)
    })
}

#[cfg_attr(feature = "c-library", unsafe(export_name = "ncclParamDumpAll"))]
pub(crate) unsafe extern "C" fn dump_all() {}
