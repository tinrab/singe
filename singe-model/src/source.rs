//! Where a model is read from: a directory in one of the formats [`format`](crate::format) reads, and the options a load takes.

use std::{
    collections::BTreeMap,
    env,
    fmt::{Display, Formatter, Result as FmtResult},
    fs,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use bytesize::ByteSize;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use singe::{
    DataType, Device,
    distributed::{DeviceSet, Rank},
};

use crate::{
    error::{Error, Result},
    format::{NativeConfig, gguf::GgufFiles},
    function::TensorFunction,
    processor::text::special_token,
    quantization::Quantize,
};

/// The layout of a model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Singe's own: its configs and state names, written by `format::native::save`.
    Native,
    /// A Hugging Face snapshot `transformers` reads, whose `config.json` names a `model_type`, or a GGUF file read as the snapshot it was converted from.
    Transformers,
    /// A Hugging Face snapshot `diffusers` reads, whose `config.json` names a `_class_name`, or a pipeline of them, whose `model_index.json` names its class and its components' directories.
    Diffusers,
    /// A snapshot of ONNX files alone under `onnx/`, as `onnx-community` publishes them, with no config; its kind is `onnx`.
    Onnx,
    /// A Hugging Face snapshot of `AutoGluon`'s `Tab2D`, which Mitra is, whose `config.json` names its `task` and its sizes but no model; its kind is `tab2d`.
    AutoGluon,
}

/// A model directory, its format, its model kind, and the external function that stands in for its weights, when one is attached.
#[derive(Debug, Clone)]
pub struct Source {
    directory: PathBuf,
    format: Format,
    /// The model kind: a native config's `model`, a `model_type`, or a `_class_name`.
    kind: String,
    function: Option<Arc<dyn TensorFunction>>,
    /// The GGUF file the source reads, and the snapshot files rebuilt from its metadata, which stand in for the directory's.
    gguf: Option<Arc<GgufFiles>>,
}

impl Source {
    /// Opens `directory`, telling its format from its `config.json`, or from a `diffusers` pipeline's `model_index.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file it reads, `config.json` or else `model_index.json`, cannot be read or parsed, or if it names no model kind.
    /// A directory with neither file but an `onnx` directory opens as [`Format::Onnx`], and one with neither but a single GGUF file, or a GGUF file itself, as [`Source::open_gguf`] opens it.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref().to_owned();
        if directory.is_file() && is_gguf(&directory) {
            return Self::open_gguf(directory);
        }

        let (config, index) = (
            directory.join("config.json"),
            directory.join("model_index.json"),
        );
        if !config.exists() && !index.exists() && directory.join("onnx").is_dir() {
            return Ok(Self {
                directory,
                format: Format::Onnx,
                kind: "onnx".to_owned(),
                function: None,
                gguf: None,
            });
        }

        if !config.exists() && !index.exists() {
            let files = gguf_files(&directory)?;
            if let [file] = files.as_slice() {
                return Self::open_gguf(file);
            }
        }

        let config = if config.exists() || !index.exists() {
            read_json::<Value>(&config)?
        } else {
            read_json::<Value>(&index)?
        };
        let field = |name: &str| config[name].as_str().map(str::to_owned);
        let (format, kind) = if config.get("singe").is_some() {
            (Format::Native, NativeConfig::read(&directory)?.model)
        } else if let Some(kind) = field("model_type") {
            (Format::Transformers, kind)
        } else if let Some(kind) = field("_class_name") {
            (Format::Diffusers, kind)
        } else if config["task"].is_string() && config["n_layers"].is_number() {
            (Format::AutoGluon, "tab2d".to_owned())
        } else {
            return Err(Error::unsupported(format!(
                "a model directory whose config names no model: {}",
                directory.display()
            )));
        };
        Ok(Self {
            directory,
            format,
            kind,
            function: None,
            gguf: None,
        })
    }

    /// Opens the GGUF file at `path` as the `transformers` snapshot it was converted from, whose files [`GgufFiles`] rebuilds from its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, or holds an architecture or tokenizer Singe does not read.
    pub fn open_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let files = GgufFiles::read(path)?;
        Ok(Self {
            directory: path.parent().map_or_else(PathBuf::new, Path::to_owned),
            format: Format::Transformers,
            kind: files.kind().to_owned(),
            function: None,
            gguf: Some(Arc::new(files)),
        })
    }

    /// Opens `name`: a model directory, a GGUF file, or a Hugging Face repository, as `owner/name` or `owner/name@revision`, whose snapshot the local cache holds.
    /// A repository of GGUF files names one as llama.cpp does, `owner/name:Q4_K_M`, by the text its file name ends with before `.gguf`, in any case.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if `name` is a path that cannot be read, which a name starting with `/`, `.`, or `~`, ending in `.gguf`, or with more than one `/` is.
    /// Returns [`Error::NotCached`] or [`Error::RevisionNotCached`] if the cache holds no snapshot of the repository, and [`Error::GgufNotCached`] if the snapshot holds no such GGUF file.
    /// Returns an error if `name` is neither a path nor a repository, or if [`Source::open`] fails on the directory.
    pub fn find(name: &str) -> Result<Self> {
        let path = Path::new(name);
        if path.exists() {
            return Self::open(path);
        }

        if is_path(name) {
            fs::metadata(path).map_err(Error::io(path))?;
            return Self::open(path);
        }

        let (name, quantization) = match name.rsplit_once(':') {
            Some((name, quantization)) if !quantization.contains('/') => (name, Some(quantization)),
            _ => (name, None),
        };
        let (repository, revision) = name.split_once('@').unwrap_or((name, "main"));
        if !repository.contains('/') {
            return Err(Error::invalid(format!(
                "model {name}, which is neither a path that exists nor a repository named as owner/name"
            )));
        }

        let cache = hugging_face_cache().ok_or_else(|| {
            Error::invalid(format!(
                "model {name}, with no Hugging Face cache to look in, since none of HF_HUB_CACHE, HF_HOME, and HOME is set"
            ))
        })?;
        let snapshot = cached_snapshot(repository, revision).ok_or_else(|| {
            if revision != "main" && cached_repository(&cache, repository).is_dir() {
                Error::RevisionNotCached {
                    repository: repository.to_owned(),
                    revision: revision.to_owned(),
                    cache,
                }
            } else {
                Error::NotCached {
                    repository: repository.to_owned(),
                    cache,
                }
            }
        })?;
        let Some(quantization) = quantization else {
            return Self::open(snapshot);
        };
        let suffix = format!("{}.gguf", quantization.to_lowercase());
        let held = gguf_files(&snapshot)?;
        let files = held
            .iter()
            .filter(|file| {
                file.file_name()
                    .and_then(|file| file.to_str())
                    .is_some_and(|file| file.to_lowercase().ends_with(&suffix))
            })
            .collect::<Vec<_>>();
        match files.as_slice() {
            [file] => Self::open_gguf(file),
            [] => Err(Error::GgufNotCached {
                repository: repository.to_owned(),
                quantization: quantization.to_owned(),
                held: held
                    .iter()
                    .filter_map(|file| file.file_name()?.to_str().map(str::to_owned))
                    .collect(),
            }),
            _ => Err(Error::invalid(format!(
                "model {name}:{quantization}, whose snapshot holds {} GGUF files ending in {suffix}",
                files.len()
            ))),
        }
    }

    /// Opens the component `name` of a `diffusers` pipeline, such as its `unet` or `vae`, as its own source.
    ///
    /// # Errors
    ///
    /// Returns an error if `model_index.json` cannot be read or does not list `name`, or if [`Source::open`] fails on the component's directory.
    pub fn component(&self, name: &str) -> Result<Self> {
        let index = self.json::<Value>("model_index.json")?;
        if !index[name].is_array() {
            return Err(Error::unsupported(format!(
                "a pipeline without the component {name}"
            )));
        }

        Self::open(self.directory.join(name))
    }

    /// Returns this source read from its subdirectory `name`, with the same format and kind, for a pipeline's directory such as `tokenizer` that holds only a processor's config.
    #[must_use]
    pub fn subdirectory(&self, name: &str) -> Self {
        Self {
            directory: self.directory.join(name),
            format: self.format,
            kind: self.kind.clone(),
            function: self.function.clone(),
            gguf: None,
        }
    }

    #[must_use]
    pub fn with_function(self, function: Arc<dyn TensorFunction>) -> Self {
        Self {
            function: Some(function),
            ..self
        }
    }

    #[must_use]
    pub fn function(&self) -> Option<&Arc<dyn TensorFunction>> {
        self.function.as_ref()
    }

    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Returns the GGUF file the source reads in place of a snapshot's checkpoint, if it reads one.
    #[must_use]
    pub fn gguf(&self) -> Option<&Path> {
        self.gguf.as_deref().map(GgufFiles::path)
    }

    /// Returns the file a GGUF file's metadata stands in for at `path`, if the source reads one and rebuilt that file.
    fn rebuilt(&self, path: &Path) -> Option<&Value> {
        self.gguf.as_deref()?.file(path.to_str()?)
    }

    #[must_use]
    pub const fn format(&self) -> Format {
        self.format
    }

    /// Returns the model kind the registry looks up.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Reads the JSON file at `path` inside the directory, or the one a GGUF file's metadata stands in for.
    pub fn json<T: DeserializeOwned>(&self, path: impl AsRef<Path>) -> Result<T> {
        if self.gguf.is_none() {
            return read_json(&self.directory.join(path));
        }
        self.optional_json(path.as_ref())?.ok_or_else(|| {
            Error::invalid(format!(
                "a model without {}",
                self.directory.join(path).display()
            ))
        })
    }

    /// Reads the JSON file at `path` inside the directory, or the one a GGUF file's metadata stands in for, or returns `None` if there is neither.
    pub fn optional_json<T: DeserializeOwned>(&self, path: impl AsRef<Path>) -> Result<Option<T>> {
        let path = path.as_ref();
        if self.gguf.is_some() {
            return self
                .rebuilt(path)
                .map(|value| T::deserialize(value).map_err(Error::json(&self.directory.join(path))))
                .transpose();
        }

        let path = self.directory.join(path);
        if !path.exists() {
            return Ok(None);
        }
        read_json(&path).map(Some)
    }

    /// Reads the text file at `path` inside the directory, or the JSON one a GGUF file's metadata stands in for.
    pub fn text(&self, path: impl AsRef<Path>) -> Result<String> {
        let path = path.as_ref();
        if let Some(value) = self.rebuilt(path) {
            return Ok(value.to_string());
        }

        let path = self.directory.join(path);
        fs::read_to_string(&path).map_err(Error::io(&path))
    }

    /// Returns the `transformers` classes a config's `architectures` names, whose weights the snapshot holds, or no classes for another format.
    pub fn classes(&self) -> Result<Vec<String>> {
        if self.format != Format::Transformers {
            return Ok(Vec::new());
        }

        let config = self.json::<Value>("config.json")?;
        Ok(config["architectures"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect())
    }

    /// Returns whether the directory holds `path`, or for a GGUF file, whether its metadata stands in for it.
    #[must_use]
    pub fn has(&self, path: impl AsRef<Path>) -> bool {
        if self.gguf.is_some() {
            return self.rebuilt(path.as_ref()).is_some();
        }
        self.directory.join(path).exists()
    }

    /// Returns the most tokens a sequence holds, prompt included: a config's `max_position_embeddings`, or its `n_positions` as GPT-2 names it, or either field of its `text_config`.
    /// Returns `None` without a `config.json` or either field.
    pub fn context_length(&self) -> Result<Option<usize>> {
        let Some(config) = self.optional_json::<Value>("config.json")? else {
            return Ok(None);
        };
        Ok([&config, &config["text_config"]]
            .into_iter()
            .flat_map(|fields| ["max_position_embeddings", "n_positions"].map(|key| &fields[key]))
            .find_map(Value::as_u64)
            .and_then(|length| usize::try_from(length).ok()))
    }

    /// Returns how the checkpoint quantizes its weights, if it does: the `quant_method` of `config.json`'s `quantization_config`, and for a GGUF file, how many tensors each ggml type holds, such as `gguf (q4_k: 168, q6_k: 29)`.
    pub fn quantization(&self) -> Result<Option<String>> {
        let Some(config) = self.optional_json::<Value>("config.json")? else {
            return Ok(None);
        };
        let quantization = &config["quantization_config"];
        let Some(method) = quantization["quant_method"].as_str() else {
            return Ok(None);
        };
        let Some(types) = quantization["types"].as_object() else {
            return Ok(Some(method.to_owned()));
        };
        let mut counts = BTreeMap::<&str, usize>::new();
        for kind in types.values().filter_map(Value::as_str) {
            *counts.entry(kind).or_default() += 1;
        }

        let counts = counts
            .iter()
            .map(|(kind, count)| format!("{kind}: {count}"))
            .collect::<Vec<_>>();
        Ok(Some(format!("{method} ({})", counts.join(", "))))
    }

    /// Returns the type a config says its weights are stored in, such as `bfloat16`: a native config's, or `config.json`'s `torch_dtype` or `dtype`, or its `text_config`'s.
    pub fn stored_data_type(&self) -> Result<Option<String>> {
        if self.format == Format::Native {
            return Ok(Some(NativeConfig::read(&self.directory)?.data_type));
        }

        let Some(config) = self.optional_json::<Value>("config.json")? else {
            return Ok(None);
        };
        Ok([&config, &config["text_config"]]
            .into_iter()
            .flat_map(|fields| ["torch_dtype", "dtype"].map(|key| &fields[key]))
            .find_map(Value::as_str)
            .map(str::to_owned))
    }

    /// Returns the float type a load defaults to: [`DataType::Bf16`] or [`DataType::F16`] when the config says the weights are stored as `bfloat16` or `float16`, [`DataType::F32`] otherwise.
    pub fn default_data_type(&self) -> Result<DataType> {
        Ok(match self.stored_data_type()?.as_deref() {
            Some("bfloat16") => DataType::Bf16,
            Some("float16") => DataType::F16,
            _ => DataType::F32,
        })
    }

    /// Returns the tokens that end generation.
    /// A native config records them.
    /// Otherwise they are the `eos_token_id` of the first of `generation_config.json`, a `transformers` config, and its `text_config` that names one, and the tokenizer's end token, which chat models such as Qwen3.5 name only there.
    pub fn stop_tokens(&self) -> Result<Vec<i64>> {
        if self.format == Format::Native {
            return Ok(NativeConfig::read(&self.directory)?.stop_tokens);
        }

        let generation = self.optional_json::<Value>("generation_config.json")?;
        let config = match self.format {
            Format::Transformers => Some(self.json::<Value>("config.json")?),
            _ => None,
        };
        let tokens = generation
            .iter()
            .chain(
                config
                    .iter()
                    .flat_map(|config| [config, &config["text_config"]]),
            )
            .map(|fields| &fields["eos_token_id"])
            .find(|tokens| !tokens.is_null());
        let mut tokens = tokens.and_then(token_ids).unwrap_or_default();
        if let Some(token) = self.tokenizer_end_token()?
            && !tokens.contains(&token)
        {
            tokens.push(token);
        }
        Ok(tokens)
    }

    /// Returns the id of `tokenizer_config.json`'s `eos_token` among `tokenizer.json`'s added tokens, if both files name it.
    fn tokenizer_end_token(&self) -> Result<Option<i64>> {
        let Some(config) = self.optional_json::<Value>("tokenizer_config.json")? else {
            return Ok(None);
        };
        let Some(name) = special_token(&config, "eos_token") else {
            return Ok(None);
        };
        // Only the added tokens are read, so the vocabulary and merges, most of the file, are skipped rather than built into values.
        let Some(tokenizer) = self.optional_json::<AddedTokenFields>("tokenizer.json")? else {
            return Ok(None);
        };
        Ok(tokenizer
            .added_tokens
            .iter()
            .find(|token| token.content == name)
            .map(|token| token.id))
    }
}

/// Returns the GGUF files in `directory`, sorted.
fn gguf_files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut files = fs::read_dir(directory)
        .map_err(Error::io(directory))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_gguf(path))
        .collect::<Vec<_>>();
    files.sort();
    Ok(files)
}

fn cached_repository(cache: &Path, repository: &str) -> PathBuf {
    cache.join(format!("models--{}", repository.replace('/', "--")))
}

fn is_path(name: &str) -> bool {
    let repository = name.split(['@', ':']).next().unwrap_or(name);
    name.starts_with(['/', '.', '~'])
        || Path::new(repository)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        || repository.matches('/').count() > 1
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "gguf")
}

/// The added tokens of a `tokenizer.json`.
#[derive(Deserialize)]
struct AddedTokenFields {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: i64,
    content: String,
}

/// Returns the Hugging Face cache, as `huggingface_hub` finds it: `HF_HUB_CACHE`, or `hub` under `HF_HOME` or `~/.cache/huggingface`.
fn hugging_face_cache() -> Option<PathBuf> {
    env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| {
        env::var_os("HF_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| Path::new(&home).join(".cache/huggingface")))
            .map(|home| home.join("hub"))
    })
}

/// Returns the cached snapshot of `repository` that `refs/<revision>` names, as `huggingface_hub` resolves a revision offline, such as `refs/refs/pr/3` for `refs/pr/3`.
/// Without such a ref, `revision` names the snapshot itself, as a commit hash does.
#[must_use]
pub fn cached_snapshot(repository: &str, revision: &str) -> Option<PathBuf> {
    let directory = cached_repository(&hugging_face_cache()?, repository);
    let commit = fs::read_to_string(directory.join("refs").join(revision))
        .map_or_else(|_| revision.to_owned(), |commit| commit.trim().to_owned());
    let snapshot = directory.join("snapshots").join(commit);
    snapshot.is_dir().then_some(snapshot)
}

pub(crate) fn token_ids(value: &Value) -> Option<Vec<i64>> {
    match value {
        Value::Number(token) => Some(token.as_i64().into_iter().collect()),
        Value::Array(tokens) => Some(tokens.iter().filter_map(Value::as_i64).collect()),
        _ => None,
    }
}

pub(crate) fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text = fs::read_to_string(path).map_err(Error::io(path))?;
    serde_json::from_str(&text).map_err(Error::json(path))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ExpertPlacement {
    #[default]
    Device,
    Host {
        cache_bytes: usize,
    },
    File {
        cache_bytes: usize,
    },
}

impl ExpertPlacement {
    #[must_use]
    pub const fn cache_bytes(self) -> Option<usize> {
        match self {
            Self::Device => None,
            Self::Host { cache_bytes } | Self::File { cache_bytes } => Some(cache_bytes),
        }
    }
}

impl FromStr for ExpertPlacement {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        if text == "device" {
            return Ok(Self::Device);
        }

        let refused = || {
            Error::invalid(format!(
                "experts placed at `{text}`, not `device`, `host:SIZE`, or `file:SIZE`"
            ))
        };
        let (place, size) = text.split_once(':').ok_or_else(refused)?;
        let cache_bytes = size
            .parse::<ByteSize>()
            .ok()
            .and_then(|size| usize::try_from(size.as_u64()).ok())
            .ok_or_else(refused)?;
        match place {
            "host" => Ok(Self::Host { cache_bytes }),
            "file" => Ok(Self::File { cache_bytes }),
            _ => Err(refused()),
        }
    }
}

impl TryFrom<String> for ExpertPlacement {
    type Error = Error;

    fn try_from(text: String) -> Result<Self> {
        text.parse()
    }
}

impl Display for ExpertPlacement {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        let (place, bytes) = match *self {
            Self::Device => return formatter.write_str("device"),
            Self::Host { cache_bytes } => ("host", cache_bytes),
            Self::File { cache_bytes } => ("file", cache_bytes),
        };
        let size = ByteSize::b(u64::try_from(bytes).unwrap_or(u64::MAX));
        write!(formatter, "{place}:{}", size.display().iec_short())
    }
}

impl From<ExpertPlacement> for String {
    fn from(placement: ExpertPlacement) -> Self {
        placement.to_string()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    #[default]
    Model,
    Layers,
    Context,
}

impl FromStr for Split {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "model" => Ok(Self::Model),
            "layers" => Ok(Self::Layers),
            "context" => Ok(Self::Context),
            other => Err(Error::invalid(format!(
                "a split by `{other}`, not `model`, `layers` or `context`"
            ))),
        }
    }
}

/// Where a load puts a model's weights, in what type, whether it joins sibling projections, what it rounds a dense checkpoint's decoder weights to, and where a mixture of experts keeps its routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    pub device: Device,
    pub data_type: DataType,
    /// Whether each group of sibling projections is stored joined, so eager layers run it as one matmul.
    /// An export, which traces its graphs and runs no layer eagerly, keeps each weight apart.
    pub join_projections: bool,
    pub quantize: Option<Quantize>,
    pub experts: ExpertPlacement,
    /// The devices a text generation model splits over, in rank order, each holding a share of its weights, as `split` says.
    /// With fewer than two, the model loads on `device` alone.
    pub devices: DeviceSet,
    /// How a text generation model splits over `devices`.
    /// With [`Split::Model`], Llama and Qwen3 split their attention, its cache, their feed-forward layers, and their vocabulary; DeepSeek-V3, Qwen3.5, and Granite-4.0-H split their experts, feed-forward layers, and vocabulary, and split each attention, latent attention, delta net, or Mamba-2 mixer and its cache by heads when the devices divide its heads; a layer they do not divide, and latent attention's cache, stay whole on every device; and every other decoder splits by layers.
    /// With [`Split::Layers`], every decoder gives each device a range of its layers and their caches, the first device also the embeddings, and the last the final norm and the head, and each step passes its hidden state from each device to the next.
    /// With [`Split::Context`], every device holds the whole model, and each sequence's attention cache is dealt out a token to each device in turn, so a sequence can hold as many tokens as all the devices' caches.
    /// Each device runs only the tokens it caches, so a prompt's work divides among the devices; each attention gathers every device's queries, attends them over its own cache, and merges the devices' parts back to the device that runs each token.
    /// A decoder with a Mamba-2 mixer or a delta net, whose state follows every token in turn, runs every token on every device instead.
    /// Only attention over a plain key and value cache splits so, without a sliding window or relative-position bias.
    pub split: Split,
    /// The rank whose share of the model this load reads, which a split model's loads on each rank set.
    pub rank: Option<Rank>,
}

impl LoadOptions {
    #[must_use]
    pub const fn new(device: Device, data_type: DataType) -> Self {
        Self {
            device,
            data_type,
            join_projections: true,
            quantize: None,
            experts: ExpertPlacement::Device,
            devices: DeviceSet::empty(),
            split: Split::Model,
            rank: None,
        }
    }

    /// Loads on `devices`' first, or splits a text generation model over `devices`, in order, when there are several.
    ///
    /// # Errors
    ///
    /// Returns an error if `devices` is empty, or if several devices are not distinct CUDA devices in ascending order.
    pub fn on_devices(devices: &[Device], data_type: DataType) -> Result<Self> {
        let &device = devices
            .first()
            .ok_or_else(|| Error::invalid("a load on no devices"))?;
        let devices = if devices.len() > 1 {
            DeviceSet::create(devices)?
        } else {
            DeviceSet::empty()
        };
        Ok(Self {
            devices,
            ..Self::new(device, data_type)
        })
    }
}
