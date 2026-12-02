//! What a server serves and how: read from a TOML file, from the command line, or built in code.

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use singe::{DataType, Device};
use singe_model::{
    ExpertPlacement, Source, function::DimensionRange, processor::video::VideoDecoder,
    quantization::Quantize, source::Split, tune::TuneConfig,
};
use toml::de::Error as TomlError;

/// A server's settings and models, as its TOML file has them; every field has a default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// The address to listen on, `127.0.0.1` by default.
    pub host: String,
    /// The port to listen on, 8000 by default.
    pub port: u16,
    /// Keys a request must carry one of; none leaves the server open.
    pub api_keys: Vec<String>,
    /// Origins browsers may call from, `*` for any; none turns CORS off.
    pub allowed_origins: Vec<String>,
    /// The largest request body, in bytes; a larger one is refused with 413.
    pub max_body_size: usize,
    /// How long running requests may finish after a signal to stop.
    pub shutdown_grace_seconds: u64,
    pub media: MediaConfig,
    /// The models to serve.
    pub models: Vec<ModelConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaConfig {
    pub allowed_domains: Vec<String>,
    pub allow_private_addresses: bool,
    pub allowed_local_path: Option<PathBuf>,
    pub max_size: usize,
    pub image_timeout_seconds: u64,
    pub video_timeout_seconds: u64,
    pub audio_timeout_seconds: u64,
    pub video_decoder: VideoDecoder,
}

impl Default for MediaConfig {
    fn default() -> Self {
        Self {
            allowed_domains: Vec::new(),
            allow_private_addresses: false,
            allowed_local_path: None,
            max_size: 64 << 20,
            image_timeout_seconds: 5,
            video_timeout_seconds: 30,
            audio_timeout_seconds: 10,
            video_decoder: VideoDecoder::Auto,
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 8000,
            api_keys: Vec::new(),
            allowed_origins: Vec::new(),
            max_body_size: 64 << 20,
            shutdown_grace_seconds: 30,
            media: MediaConfig::default(),
            models: Vec::new(),
        }
    }
}

impl ServerConfig {
    /// Reads a config from the TOML file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or does not parse as a config.
    pub fn read(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_owned(),
            source,
        })?;
        toml::from_str(&text).map_err(|source| ConfigError::Parse {
            path: path.to_owned(),
            source: Box::new(source),
        })
    }
}

/// One model to serve and how to load it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// A model directory, or a Hugging Face repository the local cache holds, as `owner/name` or `owner/name@revision`.
    pub model: Option<String>,
    pub program: Option<PathBuf>,
    pub file: Option<PathBuf>,
    pub processor: Option<String>,
    #[serde(default)]
    pub dims: BTreeMap<String, Vec<i64>>,
    /// Named dimensions that follow each request's size, as `height = { min = 224, max = 1344 }`.
    #[serde(default)]
    pub ranges: BTreeMap<String, DimensionRange>,
    #[serde(default)]
    pub inputs: BTreeMap<String, Vec<i64>>,
    #[serde(default)]
    pub tune: TuneConfig,
    /// The name requests use, or else `model` as given, the program directory's name, or the file's stem.
    pub name: Option<String>,
    /// The task to serve, or else the snapshot's default.
    pub task: Option<String>,
    /// The type the weights load in.
    #[serde(default)]
    pub data_type: DataTypeChoice,
    /// What a dense snapshot's decoder weights are rounded to as they load: `fp8`, `int8`, or `int4`.
    pub quantize: Option<Quantize>,
    /// Where a mixture of experts keeps its routed experts: `device`, the default, or `host:SIZE` or `file:SIZE`, in host memory or the snapshot's files behind a device cache of `SIZE`, such as `host:4GiB`.
    #[serde(default)]
    pub experts: ExpertPlacement,
    /// `cuda`, `cuda:N`, or `cpu`, `cuda:0` by default.
    /// A text generator also takes several `cuda:N` separated by commas, such as `cuda:0,cuda:1`, which its model splits over, each device holding a share of its weights, as `split` says, or which its copies divide, as `data_parallel_size` says.
    /// `gpu_memory_utilization` applies to each device, the cache holds as many tokens as the device with the least room has room for, and `cache_tokens` counts the tokens of each device's cache.
    #[serde(default = "default_device")]
    pub device: String,
    /// How a text generator splits over several devices: `model`, the default, by its tensors or experts where it can and by layers otherwise, or `layers`, a range of its layers on each device, as `LoadOptions::split` describes.
    #[serde(default)]
    pub split: Split,
    /// A text generator's: the copies of the model that serve requests, 1 by default, each on its own share of `device`'s devices, in order, and each with its own cache.
    /// A request goes to the ready copy with the fewest requests in flight, so with `device = "cuda:0,cuda:1,cuda:2,cuda:3"`, 2 serves two copies, each split over two devices.
    #[serde(default = "default_data_parallel_size")]
    pub data_parallel_size: usize,
    /// Runs eager steps rather than compiled ones.
    #[serde(default)]
    pub eager: bool,
    /// A text generator's: the most tokens a sequence holds, prompt included, or else the model's context up to 4096, or an exported generator's capacity, which it may not exceed.
    pub max_model_len: Option<usize>,
    /// A text generator's: the sequences a step runs at most, 4 by default, or an exported generator's rows, the only value it takes.
    pub max_num_seqs: Option<usize>,
    /// A text generator's: the tokens the shared cache holds, or else as many as `gpu_memory_utilization` leaves room for, up to every sequence at its longest.
    /// `gpu_memory_utilization`, 0.9 by default, is the share of a GPU's memory the device holds at most once the cache is allocated, counting other models and processes.
    /// On a GPU, loading runs the model's largest step once to measure what it takes beside the cache, and fails if the cache cannot hold one sequence at its longest, or the tokens given here.
    /// A smaller cache admits requests by their prompts and pauses the newest sequences when it fills, so it holds more requests at once than it has room for at their longest.
    pub cache_tokens: Option<usize>,
    #[serde(default = "default_gpu_memory_utilization")]
    pub gpu_memory_utilization: f64,
    /// The requests that wait for the model at most, 64 by default; more are refused with 429.
    #[serde(default = "default_max_queued_requests")]
    pub max_queued_requests: usize,
    /// Seeds a text generator's sampling.
    pub seed: Option<u64>,
    /// A speech recognizer's: a Silero VAD v5 snapshot, a directory or a cached repository such as `onnx-community/silero-vad`, that its realtime sessions find turns with; without one, turns end by `commit`.
    pub voice_activity: Option<String>,
}

impl ModelConfig {
    /// Creates a config for the snapshot `model` with every other field at its default.
    #[must_use]
    pub fn new(model: &str) -> Self {
        Self {
            model: Some(model.to_owned()),
            ..Self::empty()
        }
    }

    /// Creates a config for the exported program in `directory` with every other field at its default.
    #[must_use]
    pub fn program(directory: PathBuf) -> Self {
        Self {
            program: Some(directory),
            ..Self::empty()
        }
    }

    /// Creates a config for the ONNX file at `path` with every other field at its default.
    #[must_use]
    pub fn file(path: PathBuf) -> Self {
        Self {
            file: Some(path),
            ..Self::empty()
        }
    }

    fn empty() -> Self {
        Self {
            model: None,
            program: None,
            file: None,
            processor: None,
            dims: BTreeMap::new(),
            ranges: BTreeMap::new(),
            inputs: BTreeMap::new(),
            tune: TuneConfig::default(),
            name: None,
            task: None,
            data_type: DataTypeChoice::default(),
            quantize: None,
            experts: ExpertPlacement::Device,
            device: default_device(),
            split: Split::Model,
            data_parallel_size: default_data_parallel_size(),
            eager: false,
            max_model_len: None,
            max_num_seqs: None,
            cache_tokens: None,
            gpu_memory_utilization: default_gpu_memory_utilization(),
            max_queued_requests: default_max_queued_requests(),
            seed: None,
            voice_activity: None,
        }
    }

    /// Returns the name requests use: `name`, or else `model` as given, the program directory's name, or the file's stem.
    #[must_use]
    pub fn served_name(&self) -> String {
        if let Some(name) = &self.name {
            return name.clone();
        }

        let path = match (&self.program, &self.file) {
            (Some(directory), _) => directory.file_name(),
            (None, Some(file)) => file.file_stem(),
            (None, None) => return self.model.clone().unwrap_or_else(|| "model".to_owned()),
        };
        path.map_or_else(
            || "model".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
    }

    pub fn get_source(&self) -> Result<ModelSource<'_>, ConfigError> {
        let source = match (&self.model, &self.program, &self.file) {
            (Some(model), None, None) => ModelSource::Snapshot(model),
            (None, Some(program), None) => ModelSource::Program(program),
            (None, None, Some(file)) => ModelSource::Onnx(file),
            _ => return Err(ConfigError::Source),
        };
        let snapshot = matches!(source, ModelSource::Snapshot(_));
        let file = matches!(source, ModelSource::Onnx(_));
        let given = [
            (
                "processor",
                self.processor.is_some() && snapshot,
                "program and file",
            ),
            ("dims", !self.dims.is_empty() && !file, "file"),
            ("ranges", !self.ranges.is_empty() && !file, "file"),
            ("inputs", !self.inputs.is_empty() && !file, "file"),
            (
                "tune",
                self.tune != TuneConfig::default() && !file && !snapshot,
                "file and snapshot",
            ),
            ("tune.inputs", self.tune.inputs.is_some() && !file, "file"),
            (
                "data_type",
                self.data_type != DataTypeChoice::Auto && !snapshot,
                "snapshot",
            ),
            ("quantize", self.quantize.is_some() && !snapshot, "snapshot"),
            ("eager", self.eager && !snapshot, "snapshot"),
            ("split", self.split != Split::Model && !snapshot, "snapshot"),
            (
                "data_parallel_size",
                self.data_parallel_size != default_data_parallel_size() && !snapshot,
                "snapshot",
            ),
            (
                "max_model_len",
                self.max_model_len.is_some() && file,
                "snapshot and program",
            ),
            (
                "max_num_seqs",
                self.max_num_seqs.is_some() && file,
                "snapshot and program",
            ),
            (
                "cache_tokens",
                self.cache_tokens.is_some() && !snapshot,
                "snapshot",
            ),
            (
                "gpu_memory_utilization",
                self.gpu_memory_utilization != default_gpu_memory_utilization() && !snapshot,
                "snapshot",
            ),
            ("seed", self.seed.is_some() && file, "snapshot and program"),
        ];
        if let Some(&(option, _, models)) = given.iter().find(|(_, misplaced, _)| *misplaced) {
            return Err(ConfigError::Misplaced { option, models });
        }
        Ok(source)
    }

    /// Returns the devices `device` names, in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a device is not `cpu`, `cuda`, or `cuda:N`.
    pub fn get_devices(&self) -> Result<Vec<Device>, ConfigError> {
        self.device.split(',').map(parse_device).collect()
    }

    /// Returns the devices of each of the `data_parallel_size` copies of the model, `device`'s devices divided in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a device is not `cpu`, `cuda`, or `cuda:N`, or if `data_parallel_size` does not divide the devices evenly.
    pub fn get_copies(&self) -> Result<Vec<Vec<Device>>, ConfigError> {
        let devices = self.get_devices()?;
        let copies = self.data_parallel_size;
        if copies == 0 || devices.len() % copies != 0 {
            return Err(ConfigError::Copies {
                devices: devices.len(),
                copies,
            });
        }

        Ok(devices
            .chunks(devices.len() / copies)
            .map(<[Device]>::to_vec)
            .collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSource<'a> {
    Snapshot(&'a str),
    Program(&'a Path),
    Onnx(&'a Path),
}

fn default_device() -> String {
    "cuda:0".to_owned()
}

const fn default_data_parallel_size() -> usize {
    1
}

const fn default_gpu_memory_utilization() -> f64 {
    0.9
}

const fn default_max_queued_requests() -> usize {
    64
}

/// Parses `cpu`, `cuda`, or `cuda:N` as a device; `cuda` is device 0.
///
/// # Errors
///
/// Returns [`ConfigError::Device`] for any other text.
pub fn parse_device(device: &str) -> Result<Device, ConfigError> {
    match device {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::Cuda(0)),
        other => other
            .strip_prefix("cuda:")
            .and_then(|index| index.parse().ok())
            .map(Device::Cuda)
            .ok_or_else(|| ConfigError::Device(other.to_owned())),
    }
}

/// Why a config could not be read.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("failed to read {}", path.display())]
    Read {
        /// The config file.
        path: PathBuf,
        /// The error reading it.
        #[source]
        source: io::Error,
    },
    /// The file is not valid TOML or not a valid config.
    #[error("failed to parse {}", path.display())]
    Parse {
        /// The config file.
        path: PathBuf,
        /// The error parsing it.
        #[source]
        source: Box<TomlError>,
    },
    /// A device other than `cpu`, `cuda`, or `cuda:N`.
    #[error("device {0}, rather than cpu, cuda, or cuda:N")]
    Device(String),
    #[error("a model of other than exactly one of model, program, and file")]
    Source,
    #[error("{devices} devices, which a data_parallel_size of {copies} does not divide evenly")]
    Copies { devices: usize, copies: usize },
    #[error("{option} applies to {models} models")]
    Misplaced {
        option: &'static str,
        models: &'static str,
    },
}

/// The type weights load in: the snapshot's own, or one named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataTypeChoice {
    /// The type the config says the weights are stored in: BF16 or F16 as stored, F32 otherwise.
    #[default]
    Auto,
    /// 32-bit floats.
    F32,
    /// 16-bit IEEE floats.
    F16,
    /// 16-bit brain floats.
    Bf16,
}

impl DataTypeChoice {
    /// Returns the data type to load `source`'s weights in.
    ///
    /// # Errors
    ///
    /// Returns an error if `Auto` cannot read the snapshot's config.
    pub fn resolve(self, source: &Source) -> singe_model::Result<DataType> {
        Ok(match self {
            Self::F32 => DataType::F32,
            Self::F16 => DataType::F16,
            Self::Bf16 => DataType::Bf16,
            Self::Auto => source.default_data_type()?,
        })
    }
}
