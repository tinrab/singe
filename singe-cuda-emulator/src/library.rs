use std::{env, error::Error, ptr, sync::OnceLock};

use singe_cuda_sys::driver::CUresult;
use singe_ptx::emulator::{EmulatorOptions, ExecutionError, Topology};

use crate::{
    install,
    machine::{Machine, installed},
    parse_topology,
};

static FIRST_USE: OnceLock<Result<(), CUresult>> = OnceLock::new();

pub(crate) fn install_on_first_use() -> Result<&'static Machine, CUresult> {
    (*FIRST_USE.get_or_init(|| {
        let topology = match env::var("SINGE_EMULATOR") {
            Err(_) => Topology::node(1),
            Ok(value) => parse_topology(&value).ok_or_else(|| {
                report(&format!(
                    "SINGE_EMULATOR is `{value}`, but the library takes a device count such as `4` or nodes and devices such as `2x4`"
                ));
                CUresult::CUDA_ERROR_INVALID_VALUE
            })?,
        };
        install(EmulatorOptions {
            topology,
            ..Default::default()
        })
        .map_err(|error| {
            report(&format!("the emulator did not start: {error}"));
            CUresult::CUDA_ERROR_NOT_INITIALIZED
        })
    }))?;
    installed().ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

pub(crate) fn report(text: &str) {
    eprintln!("singe-cuda-emulator: {text}");
}

pub(crate) fn report_fault(error: &ExecutionError) {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }

    report(&text);
}

pub(crate) fn flush_c_streams() {
    // SAFETY: a null stream asks C to flush every output stream.
    unsafe { libc::fflush(ptr::null_mut()) };
}
