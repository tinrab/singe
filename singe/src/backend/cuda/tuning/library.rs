use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use singe_cudnn::backend::execution::EngineChoice;

use crate::{
    backend::{
        cuda::{
            runtime::CublasLtMatmulAlgorithmFingerprint,
            tuning::records::{TunedChoice, TuningRecordSet},
        },
        registry::CudaGraphProvider,
    },
    error::{Error, Result},
    utility::Locked,
};

type Listed = HashMap<(String, CudaGraphProvider), Vec<TunedChoice>>;

#[derive(Debug, Clone, Default)]
pub struct LibraryRecorder {
    listed: Arc<Mutex<Listed>>,
}

impl LibraryRecorder {
    pub(crate) fn note(
        &self,
        key: &str,
        provider: CudaGraphProvider,
        choices: Vec<TunedChoice>,
    ) -> Result<()> {
        self.listed
            .locked("library recorder")?
            .insert((key.to_owned(), provider), choices);
        Ok(())
    }

    pub(crate) fn take(&self, key: &str, provider: CudaGraphProvider) -> Result<Vec<TunedChoice>> {
        Ok(self
            .listed
            .locked("library recorder")?
            .remove(&(key.to_owned(), provider))
            .unwrap_or_default())
    }
}

#[derive(Debug, Clone)]
pub struct ForcedLibrary {
    pub(crate) records: Arc<TuningRecordSet>,
    pub(crate) key: String,
    pub(crate) choice: TunedChoice,
}

impl ForcedLibrary {
    #[must_use]
    pub(crate) const fn cublaslt(&self) -> Option<&CublasLtMatmulAlgorithmFingerprint> {
        match &self.choice {
            TunedChoice::CublasLt(config) => Some(config),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn library(&self) -> &'static str {
        match &self.choice {
            TunedChoice::CublasLt(_) => "cuBLASLt",
            TunedChoice::Cudnn(_) => "cuDNN",
            _ => "a library",
        }
    }

    #[must_use]
    pub(crate) const fn cudnn(&self) -> Option<&EngineChoice> {
        match &self.choice {
            TunedChoice::Cudnn(choice) => Some(choice),
            _ => None,
        }
    }
}

pub fn build_forced<'a, C: ?Sized + 'a, T>(
    forced: Option<&'a ForcedLibrary>,
    read: impl Fn(&'a ForcedLibrary) -> Option<&'a C>,
    build: impl Fn(Option<&'a C>) -> Result<T>,
) -> Result<T> {
    if let Some(forced) = forced
        && let Some(choice) = read(forced)
    {
        let value = build(Some(choice)).map_err(|error| Error::ConfigurationRefused {
            library: forced.library().to_owned(),
            key: forced.key.clone(),
            source: Box::new(error),
        })?;
        forced.records.note_used();
        return Ok(value);
    }
    build(None)
}
