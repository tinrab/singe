//! CPU emulator for `sm_80` and `sm_90` PTX kernels.
//!
//! [`ParsedModule::compile`] validates a kernel without creating an emulator.
//! An [`Emulator`] is a machine of one or more [`Device`]s whose loaded modules run on one worker thread.
//! Each operation returns a [`Submission`] that can be waited on or awaited.

mod budget;
mod compiler;
mod constants;
mod decoded;
mod engine;
mod error;
mod execution_error;
mod integer;
mod ir;
mod layout;
mod lowering;
mod math;
mod memory;
mod numeric;
mod printf;
mod random;
mod runtime;
mod snapshot;
pub mod target;

use std::{
    collections::BTreeMap,
    fmt::{self, Debug, Formatter},
    sync::{Arc, Mutex},
};

pub use half::{bf16, f16};

pub use crate::emulator::{
    compiler::LaunchRequirements,
    error::{CompileError, CompileErrorKind},
    execution_error::{ExecutionError, FaultLocation, StalledLane, SubmitError},
    layout::{ModuleLayout, ModuleVariable, ParameterLayout, StorageLayout},
    runtime::{
        Agent, Breakpoint, BreakpointId, Buffer, BufferView, Device, Emulator, EmulatorOptions,
        Event, ExecutionReport, HostMemory, Kernel, KernelArg, LaunchConfig, MemoryModel, Module,
        PtxScalar, Schedule, Shutdown, ShutdownMode, Stream, Submission, Topology,
    },
    snapshot::{FrameSnapshot, LaneSnapshot, RegisterSnapshot},
};
use crate::{
    ast,
    ast::{Span, StateSpace},
    parser::{self, ParseError},
};

/// Parsed PTX source that can be compiled and loaded on any number of emulators.
///
/// Clones share the source, the syntax tree, and the compiled kernels.
#[derive(Clone)]
pub struct ParsedModule {
    inner: Arc<ParsedModuleInner>,
}

#[derive(Debug)]
struct ParsedModuleInner {
    source: String,
    syntax: ast::Module,
    compiled: Mutex<BTreeMap<String, Arc<CompiledArtifact>>>,
}

impl ParsedModule {
    /// Parses PTX source.
    ///
    /// Parsing checks syntax only; [`compile`](Self::compile) checks whether a kernel can execute.
    ///
    /// # Errors
    ///
    /// Returns a [`ParseError`] with the byte span of the invalid syntax.
    pub fn parse(source: &str) -> Result<Self, ParseError> {
        let syntax = parser::parse_module(source)?;
        Ok(Self {
            inner: Arc::new(ParsedModuleInner {
                source: source.to_owned(),
                syntax,
                compiled: Mutex::default(),
            }),
        })
    }

    /// Returns the source text that every diagnostic byte span indexes into.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.inner.source
    }

    /// Returns the syntax tree, which may contain instructions that cannot execute.
    #[must_use]
    pub fn syntax(&self) -> &ast::Module {
        &self.inner.syntax
    }

    /// Computes the storage layout of the module's variables without allocating memory.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported target, an invalid storage declaration, or an invalid initializer.
    pub fn layout(&self) -> Result<ModuleLayout, CompileError> {
        ModuleLayout::create(self.syntax())
    }

    /// Validates the `entry` kernel and every function it calls, and lowers them to executable form.
    ///
    /// Other entry points are not checked and may use unsupported instructions.
    /// Results are cached and shared by clones of this module.
    ///
    /// # Errors
    ///
    /// Returns an error with a source span if `entry` is missing, or if a declaration, instruction, operand, or symbol reference is invalid or unsupported.
    pub fn compile(&self, entry: &str) -> Result<CompiledKernel, CompileError> {
        let cached = self
            .inner
            .compiled
            .lock()
            .map_err(|_| CompileError::new(Span::default(), CompileErrorKind::CachePoisoned))?
            .get(entry)
            .cloned();
        let artifact = if let Some(artifact) = cached {
            artifact
        } else {
            let (executable, launch) = compiler::compile(self.syntax(), entry)?;
            let artifact = Arc::new(CompiledArtifact {
                launch,
                executable: Arc::new(executable),
            });
            Arc::clone(
                self.inner
                    .compiled
                    .lock()
                    .map_err(|_| {
                        CompileError::new(Span::default(), CompileErrorKind::CachePoisoned)
                    })?
                    .entry(entry.to_owned())
                    .or_insert(artifact),
            )
        };
        Ok(CompiledKernel {
            source: self.clone(),
            artifact,
        })
    }
}

/// A validated kernel, ready to bind with [`Module::bind`] on any emulator that loaded its source.
///
/// Clones share the compiled code.
#[derive(Clone)]
pub struct CompiledKernel {
    source: ParsedModule,
    artifact: Arc<CompiledArtifact>,
}

#[derive(Debug)]
struct CompiledArtifact {
    launch: LaunchRequirements,
    executable: Arc<ir::Executable>,
}

impl CompiledKernel {
    /// Returns the selected entry point's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.artifact.executable.entry_function().name
    }

    /// Returns the parsed source retained by this compilation.
    #[must_use]
    pub fn source(&self) -> &ParsedModule {
        &self.source
    }

    /// Returns the storage layout of the module's variables.
    #[must_use]
    pub fn module_layout(&self) -> &ModuleLayout {
        &self.artifact.executable.module
    }

    /// Returns the entry point's parameters in argument order.
    #[must_use]
    pub fn parameters(&self) -> &[ParameterLayout] {
        &self.artifact.executable.entry_function().parameters
    }

    /// Returns the block dimensions the kernel accepts.
    #[must_use]
    pub fn launch_requirements(&self) -> &LaunchRequirements {
        &self.artifact.launch
    }

    #[must_use]
    pub fn static_shared_bytes(&self) -> u64 {
        let executable = &self.artifact.executable;
        let variables = executable
            .module
            .variables
            .iter()
            .filter(|variable| variable.space == StateSpace::Shared && !variable.dynamic)
            .map(|variable| variable.layout.byte_len());
        let objects = executable
            .functions
            .iter()
            .flat_map(|function| function.objects.iter())
            .filter(|object| object.space == StateSpace::Shared && !object.dynamic)
            .map(|object| object.layout.byte_len());
        variables.chain(objects).sum()
    }

    #[must_use]
    pub fn local_bytes(&self) -> u64 {
        self.artifact
            .executable
            .functions
            .iter()
            .flat_map(|function| function.objects.iter())
            .filter(|object| object.space == StateSpace::Local)
            .map(|object| object.layout.byte_len())
            .sum()
    }

    #[must_use]
    pub fn const_bytes(&self) -> u64 {
        self.artifact
            .executable
            .module
            .variables
            .iter()
            .filter(|variable| variable.space == StateSpace::Const)
            .map(|variable| variable.layout.byte_len())
            .sum()
    }

    /// Returns the number of compiled functions: the entry point and each function it calls.
    #[must_use]
    pub fn function_count(&self) -> usize {
        self.artifact.executable.functions.len()
    }

    /// Returns the number of lowered instructions across all compiled functions.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.artifact
            .executable
            .functions
            .iter()
            .map(|function| function.instructions.len())
            .sum()
    }
}

impl Debug for ParsedModule {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedModule")
            .field("source_len", &self.inner.source.len())
            .finish_non_exhaustive()
    }
}

impl Debug for CompiledKernel {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledKernel")
            .field("name", &self.name())
            .field("function_count", &self.function_count())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
