use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    ptr,
    sync::{LazyLock, Mutex, MutexGuard, PoisonError},
};

use singe_cuda_sys::{
    driver::{CUresult, size_t},
    runtime::{
        cudaError_t, cudaFuncAttribute, cudaFuncAttributes, cudaFuncCache, cudaKernel_t,
        cudaLaunchConfig_t, cudaMemcpyKind, cudaStream_t, dim3,
    },
};
use singe_ptx::emulator::{
    Kernel, LaunchConfig, MAX_RESIDENT_CTAS, Module, ParsedModule, SubmitError,
};

use crate::{
    driver::{self, Launch, MAX_SHARED_BYTES, MAX_THREADS_PER_BLOCK},
    fatbinary, library,
    machine::{Status, installed, machine, size, store},
    runtime::{self, INVALID_DEVICE_FUNCTION, INVALID_SYMBOL, MISSING_CONFIGURATION, status},
};

const REGISTERS_PER_THREAD: c_int = 32;

const PTX_VERSION: c_int = 80;

const BINARY_VERSION: c_int = 90;

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);

thread_local! {
    static CONFIGURATIONS: RefCell<Vec<Configuration>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct Registry {
    next_handle: usize,
    fatbins: HashMap<usize, Fatbin>,
    functions: HashMap<usize, Function>,
    variables: HashMap<usize, Variable>,
}

struct Fatbin {
    ptx: Result<Option<String>, CUresult>,
    parsed: Option<ParsedModule>,
    modules: HashMap<usize, Module>,
}

struct Function {
    fatbin: usize,
    name: String,
    kernels: HashMap<usize, Kernel>,
}

struct Variable {
    fatbin: usize,
    name: String,
}

#[derive(Clone, Copy)]
struct Configuration {
    grid: dim3,
    block: dim3,
    shared_bytes: size_t,
    stream: cudaStream_t,
}

impl Registry {
    fn module(&mut self, fatbin: usize, device: usize) -> Result<Module, CUresult> {
        let fatbin = self
            .fatbins
            .get_mut(&fatbin)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if let Some(module) = fatbin.modules.get(&device) {
            return Ok(module.clone());
        }

        let parsed = if let Some(parsed) = &fatbin.parsed {
            parsed.clone()
        } else {
            let ptx = fatbin
                .ptx
                .clone()?
                .ok_or(CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU)?;
            let parsed = ParsedModule::parse(&ptx).map_err(|error| {
                library::report(&format!("the program's PTX does not parse: {error}"));
                CUresult::CUDA_ERROR_INVALID_PTX
            })?;
            fatbin.parsed = Some(parsed.clone());
            parsed
        };
        let module = machine()?
            .device(device)?
            .load(parsed)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_PTX)?
            .wait()
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        fatbin.modules.insert(device, module.clone());
        Ok(module)
    }

    fn kernel(&mut self, host_function: usize, device: usize) -> Result<Kernel, CUresult> {
        let function = self
            .functions
            .get(&host_function)
            .ok_or(INVALID_DEVICE_FUNCTION)?;
        if let Some(kernel) = function.kernels.get(&device) {
            return Ok(kernel.clone());
        }

        let (fatbin, name) = (function.fatbin, function.name.clone());
        let module = self.module(fatbin, device)?;
        let kernel = module.kernel(&name).map_err(|error| {
            library::report(&format!("kernel `{name}` does not compile: {error}"));
            CUresult::CUDA_ERROR_INVALID_PTX
        })?;
        self.functions
            .get_mut(&host_function)
            .ok_or(INVALID_DEVICE_FUNCTION)?
            .kernels
            .insert(device, kernel.clone());
        Ok(kernel)
    }

    fn symbol(&mut self, host_variable: usize, device: usize) -> Result<(u64, u64), CUresult> {
        let variable = self.variables.get(&host_variable).ok_or(INVALID_SYMBOL)?;
        let (fatbin, name) = (variable.fatbin, variable.name.clone());
        let module = self.module(fatbin, device)?;
        machine()?.module_global(&module, &name)
    }
}

fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

fn kernel(host_function: *const c_void) -> Result<Kernel, CUresult> {
    let device = machine()?.runtime_device()?;
    registry().kernel(host_function.addr(), device)
}

fn symbol(host_variable: *const c_void) -> Result<(u64, u64), CUresult> {
    let device = machine()?.runtime_device()?;
    registry().symbol(host_variable.addr(), device)
}

fn name(text: *const c_char) -> Option<String> {
    if text.is_null() {
        return None;
    }

    // SAFETY: nvcc passes nul-terminated names.
    Some(
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned(),
    )
}

#[unsafe(export_name = "__cudaRegisterFatBinary")]
unsafe extern "C" fn register_fatbin(wrapper: *mut c_void) -> *mut *mut c_void {
    // SAFETY: nvcc passes its fatbinary wrapper.
    let ptx = unsafe { fatbinary::ptx(wrapper) };
    let fatbin = Fatbin {
        ptx,
        parsed: None,
        modules: HashMap::new(),
    };
    let handle = {
        let mut registry = registry();
        registry.next_handle += 1;
        let handle = registry.next_handle;
        registry.fatbins.insert(handle, fatbin);
        handle
    };
    ptr::without_provenance_mut(handle)
}

#[unsafe(export_name = "__cudaRegisterFatBinaryEnd")]
unsafe extern "C" fn register_fatbin_end(_handle: *mut *mut c_void) {}

#[unsafe(export_name = "__cudaUnregisterFatBinary")]
unsafe extern "C" fn unregister_fatbin(_handle: *mut *mut c_void) {
    // Modules stay loaded, since this runs as the program exits and the emulator ends with it.
    if let Some(machine) = installed() {
        machine.flush_printed();
    }
}

#[unsafe(export_name = "__cudaInitModule")]
unsafe extern "C" fn init_module(_handle: *mut *mut c_void) -> c_char {
    1
}

#[unsafe(export_name = "__cudaRegisterFunction")]
unsafe extern "C" fn register_function(
    handle: *mut *mut c_void,
    host_function: *const c_char,
    _device_function: *mut c_char,
    device_name: *const c_char,
    _thread_limit: c_int,
    _thread: *mut c_void,
    _block: *mut c_void,
    _block_dimensions: *mut dim3,
    _grid_dimensions: *mut dim3,
    _warp_size: *mut c_int,
) {
    let Some(name) = name(device_name) else {
        return;
    };
    registry().functions.insert(
        host_function.addr(),
        Function {
            fatbin: handle.addr(),
            name,
            kernels: HashMap::new(),
        },
    );
}

#[unsafe(export_name = "__cudaRegisterVar")]
unsafe extern "C" fn register_variable(
    handle: *mut *mut c_void,
    host_variable: *mut c_char,
    _device_address: *mut c_char,
    device_name: *const c_char,
    _external: c_int,
    _size: size_t,
    _constant: c_int,
    _global: c_int,
) {
    let Some(name) = name(device_name) else {
        return;
    };
    registry().variables.insert(
        host_variable.addr(),
        Variable {
            fatbin: handle.addr(),
            name,
        },
    );
}

#[unsafe(export_name = "__cudaPushCallConfiguration")]
unsafe extern "C" fn push_configuration(
    grid: dim3,
    block: dim3,
    shared_bytes: size_t,
    stream: cudaStream_t,
) -> c_uint {
    CONFIGURATIONS.with_borrow_mut(|configurations| {
        configurations.push(Configuration {
            grid,
            block,
            shared_bytes,
            stream,
        });
    });
    0
}

#[unsafe(export_name = "__cudaPopCallConfiguration")]
unsafe extern "C" fn pop_configuration(
    grid: *mut dim3,
    block: *mut dim3,
    shared_bytes: *mut size_t,
    stream: *mut cudaStream_t,
) -> cudaError_t {
    status(|| {
        let configuration = CONFIGURATIONS
            .with_borrow_mut(Vec::pop)
            .ok_or(MISSING_CONFIGURATION)?;
        // SAFETY: nvcc's launch stub passes its output slots.
        unsafe {
            store(grid, configuration.grid)?;
            store(block, configuration.block)?;
            store(shared_bytes, configuration.shared_bytes)?;
            store(stream, configuration.stream)
        }
    })
}

#[unsafe(export_name = "__cudaGetKernel")]
unsafe extern "C" fn get_kernel(
    handle: *mut cudaKernel_t,
    host_function: *const c_void,
) -> cudaError_t {
    status(|| {
        registry()
            .functions
            .get(&host_function.addr())
            .ok_or(INVALID_DEVICE_FUNCTION)?;
        // The host function's address is the kernel handle, so a handle names the kernel on every device.
        // SAFETY: `handle` is the caller's output slot.
        unsafe { store(handle, host_function.cast_mut().cast()) }
    })
}

unsafe fn launch_registered(
    host_function: *const c_void,
    configuration: Configuration,
    arguments: *mut *mut c_void,
    cooperative: bool,
) -> Status {
    let kernel = kernel(host_function)?;
    let shared_bytes = c_uint::try_from(configuration.shared_bytes)
        .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let launch = Launch {
        grid: [
            configuration.grid.x,
            configuration.grid.y,
            configuration.grid.z,
        ],
        block: [
            configuration.block.x,
            configuration.block.y,
            configuration.block.z,
        ],
        shared_bytes,
        stream: configuration.stream,
        cooperative,
    };
    // SAFETY: the caller passes one argument pointer per kernel parameter.
    unsafe { driver::launch(&kernel, launch, arguments) }
}

#[unsafe(export_name = "__cudaLaunchKernel")]
pub(crate) unsafe extern "C" fn launch_kernel_handle(
    handle: cudaKernel_t,
    grid: dim3,
    block: dim3,
    arguments: *mut *mut c_void,
    shared_bytes: size_t,
    stream: cudaStream_t,
) -> cudaError_t {
    // SAFETY: the handle is the host function, and nvcc's launch stub passes one argument pointer per kernel parameter.
    unsafe {
        launch_kernel(
            handle.cast_const().cast(),
            grid,
            block,
            arguments,
            shared_bytes,
            stream,
        )
    }
}

#[unsafe(export_name = "cudaLaunchKernel")]
pub(crate) unsafe extern "C" fn launch_kernel(
    host_function: *const c_void,
    grid: dim3,
    block: dim3,
    arguments: *mut *mut c_void,
    shared_bytes: size_t,
    stream: cudaStream_t,
) -> cudaError_t {
    let configuration = Configuration {
        grid,
        block,
        shared_bytes,
        stream,
    };
    // SAFETY: the caller passes one argument pointer per kernel parameter.
    status(|| unsafe { launch_registered(host_function, configuration, arguments, false) })
}

#[unsafe(export_name = "cudaLaunchCooperativeKernel")]
pub(crate) unsafe extern "C" fn launch_cooperative_kernel(
    host_function: *const c_void,
    grid: dim3,
    block: dim3,
    arguments: *mut *mut c_void,
    shared_bytes: size_t,
    stream: cudaStream_t,
) -> cudaError_t {
    let configuration = Configuration {
        grid,
        block,
        shared_bytes,
        stream,
    };
    // SAFETY: the caller passes one argument pointer per kernel parameter.
    status(|| unsafe { launch_registered(host_function, configuration, arguments, true) })
}

#[unsafe(export_name = "cudaLaunchKernelExC")]
pub(crate) unsafe extern "C" fn launch_kernel_ex(
    config: *const cudaLaunchConfig_t,
    host_function: *const c_void,
    arguments: *mut *mut c_void,
) -> cudaError_t {
    status(|| {
        // SAFETY: the caller passes a valid launch configuration.
        let config = unsafe { config.as_ref() }.ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let configuration = Configuration {
            grid: config.gridDim,
            block: config.blockDim,
            shared_bytes: config.dynamicSmemBytes,
            stream: config.stream,
        };
        // SAFETY: the caller passes one argument pointer per kernel parameter.
        unsafe { launch_registered(host_function, configuration, arguments, false) }
    })
}

#[unsafe(export_name = "cudaFuncGetAttributes")]
unsafe extern "C" fn function_attributes(
    attributes: *mut cudaFuncAttributes,
    host_function: *const c_void,
) -> cudaError_t {
    status(|| {
        kernel(host_function)?;
        let filled = cudaFuncAttributes {
            maxThreadsPerBlock: MAX_THREADS_PER_BLOCK,
            numRegs: REGISTERS_PER_THREAD,
            ptxVersion: PTX_VERSION,
            binaryVersion: BINARY_VERSION,
            maxDynamicSharedSizeBytes: MAX_SHARED_BYTES,
            ..cudaFuncAttributes::default()
        };
        // SAFETY: `attributes` is the caller's output slot.
        unsafe { store(attributes, filled) }
    })
}

#[unsafe(export_name = "cudaFuncSetAttribute")]
unsafe extern "C" fn set_function_attribute(
    host_function: *const c_void,
    attribute: cudaFuncAttribute,
    value: c_int,
) -> cudaError_t {
    status(|| {
        kernel(host_function)?;
        if attribute == cudaFuncAttribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            && value > MAX_SHARED_BYTES
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok(())
    })
}

fn occupancy(
    blocks: *mut c_int,
    host_function: *const c_void,
    block_size: c_int,
    dynamic_shared_bytes: size_t,
) -> Status {
    let kernel = kernel(host_function)?;
    let threads = u32::try_from(block_size)
        .ok()
        .filter(|threads| *threads > 0)
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let ctas = u32::try_from(MAX_RESIDENT_CTAS).expect("the resident CTA bound fits a grid");
    let config = LaunchConfig::create([ctas, 1, 1], [threads, 1, 1], size(dynamic_shared_bytes)?)
        .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let fitting = match kernel.get_resident_ctas(config) {
        Ok(fitting) => fitting,
        Err(SubmitError::ExecutionStateLimit) => 0,
        Err(_) => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    };
    let resident = (MAX_THREADS_PER_BLOCK / block_size)
        .min(c_int::try_from(fitting).expect("the resident CTA count fits a C int"));
    // SAFETY: `blocks` is the caller's output slot.
    unsafe { store(blocks, resident) }
}

#[unsafe(export_name = "cudaFuncSetCacheConfig")]
unsafe extern "C" fn set_cache_config(
    host_function: *const c_void,
    _config: cudaFuncCache,
) -> cudaError_t {
    status(|| kernel(host_function).map(|_| ()))
}

#[unsafe(export_name = "cudaOccupancyMaxActiveBlocksPerMultiprocessor")]
unsafe extern "C" fn max_active_blocks(
    blocks: *mut c_int,
    host_function: *const c_void,
    block_size: c_int,
    dynamic_shared_bytes: size_t,
) -> cudaError_t {
    status(|| occupancy(blocks, host_function, block_size, dynamic_shared_bytes))
}

#[unsafe(export_name = "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags")]
unsafe extern "C" fn max_active_blocks_with_flags(
    blocks: *mut c_int,
    host_function: *const c_void,
    block_size: c_int,
    dynamic_shared_bytes: size_t,
    _flags: c_uint,
) -> cudaError_t {
    status(|| occupancy(blocks, host_function, block_size, dynamic_shared_bytes))
}

fn symbol_range(
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
) -> Result<u64, CUresult> {
    let (address, len) = symbol(host_variable)?;
    let end = offset
        .checked_add(count)
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if end > len {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    Ok(address + offset)
}

unsafe fn copy_to_symbol(
    host_variable: *const c_void,
    source: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Status {
    let address = symbol_range(host_variable, count, offset)?;
    // SAFETY: the caller guarantees the source range.
    unsafe {
        runtime::copy(
            ptr::without_provenance_mut(size(address)?),
            source,
            count,
            kind,
            stream,
        )
    }
}

unsafe fn copy_from_symbol(
    destination: *mut c_void,
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Status {
    let address = symbol_range(host_variable, count, offset)?;
    // SAFETY: the caller guarantees the destination range.
    unsafe {
        runtime::copy(
            destination,
            ptr::without_provenance(size(address)?),
            count,
            kind,
            stream,
        )
    }
}

pub(crate) unsafe fn copy_to_symbol_and_wait(
    host_variable: *const c_void,
    source: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the source range, and the copy completes before this returns.
    unsafe { copy_to_symbol(host_variable, source, count, offset, kind, stream)? };
    driver::synchronize_stream(stream)
}

#[unsafe(export_name = "cudaMemcpyToSymbol")]
unsafe extern "C" fn memcpy_to_symbol(
    host_variable: *const c_void,
    source: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes a source valid for `count` bytes.
    status(|| unsafe {
        copy_to_symbol_and_wait(host_variable, source, count, offset, kind, ptr::null_mut())
    })
}

#[unsafe(export_name = "cudaMemcpyToSymbolAsync")]
pub(crate) unsafe extern "C" fn memcpy_to_symbol_async(
    host_variable: *const c_void,
    source: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> cudaError_t {
    // SAFETY: the caller passes a source valid for `count` bytes.
    status(|| unsafe { copy_to_symbol(host_variable, source, count, offset, kind, stream) })
}

pub(crate) unsafe fn copy_from_symbol_and_wait(
    destination: *mut c_void,
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> Status {
    // SAFETY: the caller guarantees the destination range, and the copy completes before this returns.
    unsafe { copy_from_symbol(destination, host_variable, count, offset, kind, stream)? };
    driver::synchronize_stream(stream)
}

#[unsafe(export_name = "cudaMemcpyFromSymbol")]
unsafe extern "C" fn memcpy_from_symbol(
    destination: *mut c_void,
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
) -> cudaError_t {
    // SAFETY: the caller passes a destination valid for `count` bytes.
    status(|| unsafe {
        copy_from_symbol_and_wait(
            destination,
            host_variable,
            count,
            offset,
            kind,
            ptr::null_mut(),
        )
    })
}

#[unsafe(export_name = "cudaMemcpyFromSymbolAsync")]
pub(crate) unsafe extern "C" fn memcpy_from_symbol_async(
    destination: *mut c_void,
    host_variable: *const c_void,
    count: size_t,
    offset: size_t,
    kind: cudaMemcpyKind,
    stream: cudaStream_t,
) -> cudaError_t {
    // SAFETY: the caller passes a destination valid for `count` bytes until the copy completes.
    status(|| unsafe { copy_from_symbol(destination, host_variable, count, offset, kind, stream) })
}

#[unsafe(export_name = "cudaGetSymbolAddress")]
unsafe extern "C" fn symbol_address(
    address: *mut *mut c_void,
    host_variable: *const c_void,
) -> cudaError_t {
    status(|| {
        let (found, _) = symbol(host_variable)?;
        // SAFETY: `address` is the caller's output slot.
        unsafe { store(address, ptr::without_provenance_mut(size(found)?)) }
    })
}

#[unsafe(export_name = "cudaGetSymbolSize")]
unsafe extern "C" fn symbol_size(bytes: *mut size_t, host_variable: *const c_void) -> cudaError_t {
    status(|| {
        let (_, len) = symbol(host_variable)?;
        // SAFETY: `bytes` is the caller's output slot.
        unsafe { store(bytes, len) }
    })
}
