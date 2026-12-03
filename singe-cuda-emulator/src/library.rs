use std::{env, error::Error, ptr, sync::OnceLock};

use singe_cuda_sys::driver;
use singe_ptx::emulator::{EmulatorOptions, ExecutionError};

use crate::{
    Request, announce_seed, install,
    machine::{Machine, installed},
    parse_request,
};

static FIRST_USE: OnceLock<Result<(), driver::CUresult>> = OnceLock::new();

pub(crate) fn install_on_first_use() -> Result<&'static Machine, driver::CUresult> {
    (*FIRST_USE.get_or_init(|| {
        let options = match env::var("SINGE_EMULATOR") {
            Err(_) => EmulatorOptions::default(),
            Ok(value) => {
                let Some(Request::Emulated(options)) = parse_request(&value) else {
                    report(&format!(
                        "SINGE_EMULATOR is `{value}`, but the library takes a device count such as `4` or nodes and devices such as `2x4`, then `,seed=N`, `,seed=random` or `,memory=weak`"
                    ));
                    return Err(driver::CUresult::CUDA_ERROR_INVALID_VALUE);
                };
                options
            }
        };
        announce_seed(&options);
        install(options).map_err(|error| {
            report(&format!("the emulator did not start: {error}"));
            driver::CUresult::CUDA_ERROR_NOT_INITIALIZED
        })
    }))?;
    installed().ok_or(driver::CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

pub(crate) fn report(text: &str) {
    eprintln!("singe-cuda-emulator: {text}");
}

pub(crate) fn report_fault(error: &ExecutionError, seed: Option<u64>) {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }

    match seed {
        Some(seed) => report(&format!("{text} (seed {seed})")),
        None => report(&text),
    }
}

pub(crate) fn flush_c_streams() {
    // SAFETY: a null stream asks C to flush every output stream.
    unsafe { libc::fflush(ptr::null_mut()) };
}
