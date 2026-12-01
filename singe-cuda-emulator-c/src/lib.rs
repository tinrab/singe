//! The C functions of the CUDA emulator library, which `singe_cuda_emulator.h` declares.
//!
//! The library also serves the CUDA runtime, driver, and NCCL functions that `singe-cuda-emulator` exports under its `c-library` feature.

use std::{
    ffi::{CStr, c_char},
    ptr,
};

use singe_cuda_emulator::{InstallError, install, last_fault, parse_topology};
use singe_ptx::emulator::{EmulatorOptions, Topology};

/// The outcome of [`singe_cuda_emulator_install`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingeCudaEmulatorStatus {
    /// The emulator runs with the topology asked for.
    Success = 0,
    /// The topology is neither a device count, such as `4`, nor nodes and devices, such as `2x4`.
    InvalidTopology = 1,
    /// A CUDA or NCCL call already started the emulator with another topology.
    Installed = 2,
    /// The emulator did not start; the reason is on stderr.
    Failed = 3,
}

/// Starts the emulator with `topology` devices before the program's first CUDA or NCCL call.
///
/// `topology` is a device count, such as `"4"`, or nodes and devices per node, such as `"2x4"`; null means one device.
/// Without this call, the first CUDA or NCCL call starts the emulator with the topology in `SINGE_EMULATOR`, or one device.
/// Installing again with the same topology succeeds and does nothing.
///
/// # Safety
///
/// `topology` must be null or a nul-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn singe_cuda_emulator_install(
    topology: *const c_char,
) -> SingeCudaEmulatorStatus {
    let topology = if topology.is_null() {
        Topology::node(1)
    } else {
        // SAFETY: the caller passes a nul-terminated string.
        let text = unsafe { CStr::from_ptr(topology) };
        match text.to_str().ok().and_then(parse_topology) {
            Some(topology) => topology,
            None => return SingeCudaEmulatorStatus::InvalidTopology,
        }
    };
    match install(EmulatorOptions {
        topology,
        ..Default::default()
    }) {
        Ok(()) => SingeCudaEmulatorStatus::Success,
        Err(InstallError::Installed) => SingeCudaEmulatorStatus::Installed,
        Err(error) => {
            eprintln!("singe-cuda-emulator: the emulator did not start: {error}");
            SingeCudaEmulatorStatus::Failed
        }
    }
}

/// Writes the first fault of an emulated kernel or copy into `buffer` and returns its length, or 0 when nothing faulted.
///
/// CUDA's status codes, such as `cudaErrorIllegalAddress`, only summarize a fault; this text names the instruction, the address, and the thread.
/// The text is cut to `size - 1` bytes and always ends with a nul; a return value of `size` or more means it was cut.
/// A null `buffer` or a `size` of 0 only returns the length.
///
/// # Safety
///
/// `buffer` must be null or valid for writes of `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn singe_cuda_emulator_last_fault(buffer: *mut c_char, size: usize) -> usize {
    let Some(fault) = last_fault() else {
        return 0;
    };
    let text = fault.to_string();
    if !buffer.is_null() && size > 0 {
        let len = text.len().min(size - 1);
        // SAFETY: the caller passes a buffer valid for `size` bytes, and `len` is less than `size`.
        unsafe {
            ptr::copy_nonoverlapping(text.as_ptr().cast::<c_char>(), buffer, len);
            buffer.add(len).write(0);
        }
    }
    text.len()
}
