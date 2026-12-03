//! The model formats Singe reads: its own, Hugging Face's `transformers` and `diffusers` snapshots, whose names and configs importers turn into Singe's, and GGUF files, read as the `transformers` snapshots they were converted from.

pub mod diffusers;
pub mod gguf;
mod native;
mod rule;
pub mod transformers;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use singe::{
    Device,
    nn::{
        Checkpoint, CheckpointOptions, ExpertCache, ExpertFiles, ExpertSource, FileTensor,
        LoadPlan, Model, ModelState, StatePiece, StateSlice, TensorSource,
    },
};

pub(crate) use self::native::NativeConfig;
pub use self::rule::{Matched, RuleSet, join};
use crate::{
    error::{Error, Result},
    head::Head,
    quantization::{self, StoredQuantization},
    source::{ExpertPlacement, Format, LoadOptions, Source},
    utility::to_usize,
};

const EXPERTS_GATE_UP: &str = ".experts.gate_up.";

const EXPERTS_DOWN: &str = ".experts.down.";

const EXPERT_PARTS: &[&str] = &["weight", "weight_scale", "weight_zero_point"];

/// Returns the safetensors files a snapshot stores its checkpoint in under `stem`: the shards `{stem}.safetensors.index.json` names, or else `{stem}.safetensors`.
/// When only `{stem}.fp16.safetensors` exists, returns that file.
/// Returns [`Error::MissingWeights`] when any of the files is missing.
pub(crate) fn safetensors_files(directory: &Path, stem: &str) -> Result<Vec<PathBuf>> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }

    let index = directory.join(format!("{stem}.safetensors.index.json"));
    let files = if index.exists() {
        let text = fs::read_to_string(&index).map_err(Error::io(&index))?;
        let index: Index = serde_json::from_str(&text).map_err(Error::json(&index))?;
        index
            .weight_map
            .into_values()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|file| directory.join(file))
            .collect::<Vec<_>>()
    } else {
        // A snapshot that ships only half-precision weights stores them as the `fp16` variant.
        let single = directory.join(format!("{stem}.safetensors"));
        let half = directory.join(format!("{stem}.fp16.safetensors"));
        vec![if !single.exists() && half.exists() {
            half
        } else {
            single
        }]
    };
    let missing = files
        .iter()
        .filter(|file| !file.exists())
        .filter_map(|file| file.file_name()?.to_str().map(str::to_owned))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(Error::MissingWeights {
            directory: directory.to_owned(),
            files: missing,
        });
    }

    Ok(files)
}

fn loads_quantized(config: &Value) -> bool {
    match config {
        Value::Object(fields) => {
            ["quantization", "quantized_layers"]
                .iter()
                .any(|key| fields.get(*key).is_some_and(|scheme| !scheme.is_null()))
                || fields.values().any(loads_quantized)
        }
        Value::Array(values) => values.iter().any(loads_quantized),
        _ => false,
    }
}

/// How a native directory stores each part's state: `{part}.safetensors`, or `{part}.flashpack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Safetensors,
    Flashpack,
}

impl WeightFormat {
    /// Returns the name of the file that holds `part`'s state.
    #[must_use]
    pub fn file(self, part: &str) -> String {
        match self {
            Self::Safetensors => format!("{part}.safetensors"),
            Self::Flashpack => format!("{part}.flashpack"),
        }
    }
}

/// A reader of one model from a source: its Singe config, and the state of each of its parts.
/// It records both, so [`Loader::save`] can write what it loaded in Singe's format.
#[derive(Debug)]
pub struct Loader<'a> {
    source: &'a Source,
    options: LoadOptions,
    checkpoint: Option<Checkpoint<'static>>,
    /// The stored names that a part read or a rule skipped.
    consumed: BTreeSet<String>,
    config: Option<Value>,
    parts: Vec<(String, ModelState)>,
}

impl<'a> Loader<'a> {
    #[must_use]
    pub const fn new(source: &'a Source, options: LoadOptions) -> Self {
        Self {
            source,
            options,
            checkpoint: None,
            consumed: BTreeSet::new(),
            config: None,
            parts: Vec::new(),
        }
    }

    #[must_use]
    pub const fn source(&self) -> &'a Source {
        self.source
    }

    #[must_use]
    pub const fn options(&self) -> LoadOptions {
        self.options
    }

    /// Reads the model's Singe config: a native directory's own, or what `import` makes of another format's files.
    pub fn config<C: Serialize + DeserializeOwned>(
        &mut self,
        import: impl FnOnce(&Source) -> Result<C>,
    ) -> Result<C> {
        let config = match self.source.format() {
            Format::Native => {
                transformers::parse(NativeConfig::read(self.source.directory())?.config)?
            }
            _ => import(self.source)?,
        };
        let mut value =
            serde_json::to_value(&config).map_err(Error::json_value("record the model config"))?;
        // A dense checkpoint loads quantized when the options ask; one stored quantized keeps its own scheme.
        let config = match self.options.quantize {
            Some(quantize)
                if self.source.format() == Format::Transformers
                    && self.source.quantization()?.is_none() =>
            {
                quantization::quantize_decoders(&mut value, quantize.scheme())?;
                serde_json::from_value(value.clone())
                    .map_err(Error::json_value("read the quantized model config"))?
            }
            _ => config,
        };
        self.config = Some(value);
        Ok(config)
    }

    /// Loads part `part` of the model, whose layers and state `model` builds on metadata.
    /// A native directory stores each part under Singe's names in `{part}.flashpack` or `{part}.safetensors`, read in that order; another format's checkpoint goes through `rules`.
    pub fn load<L>(&mut self, part: &str, model: &Model<L>, rules: &RuleSet) -> Result<Model<L>> {
        if self.options.rank.is_some_and(|rank| rank.count > 1)
            && model.state().slices().is_empty()
            && model.state().elsewhere().is_empty()
        {
            return Err(Error::unsupported(format!(
                "{} models split over ranks",
                self.source.kind()
            )));
        }

        let options = CheckpointOptions {
            device: Some(self.options.device),
            convert: true,
            place: match self.options.experts {
                ExpertPlacement::Device => None,
                ExpertPlacement::Host { .. } => Some(experts_on_host),
                ExpertPlacement::File { .. } => Some(experts_unread),
            },
        };
        let from_files = matches!(self.options.experts, ExpertPlacement::File { .. });
        let mut files = HashMap::new();
        let state = if self.source.format() == Format::Native {
            let directory = self.source.directory();
            let flashpack = directory.join(WeightFormat::Flashpack.file(part));
            let file = if flashpack.exists() {
                flashpack
            } else {
                directory.join(WeightFormat::Safetensors.file(part))
            };
            let checkpoint = Checkpoint::open([file])?;
            let mut plan = LoadPlan::identity(&checkpoint);
            plan.retain(|target| !model.state().is_elsewhere(target));
            if from_files {
                files = expert_files(&checkpoint, &plan, model.state().slices())?;
            }
            model.state().load_checkpoint(&checkpoint, &plan, options)?
        } else {
            let quantization = self.stored_quantization()?;
            let quantize = self.options.quantize;
            let checkpoint = self.checkpoint()?;
            let (mut plan, matched) = rules.plan(checkpoint.names())?;
            // Other pipeline stages read what their own layers hold, and the checkpoint counts it read all the same.
            plan.retain(|target| !model.state().is_elsewhere(target));
            let plan = match (quantization, quantize) {
                (Some(quantization), _) => quantization.rewrite(plan, checkpoint)?,
                (None, Some(quantize)) => {
                    let state = model.state();
                    quantization::rounded_plan(plan, quantize.scheme(), |layer| {
                        state
                            .named_tensor(&format!("{layer}.weight_scale"))
                            .is_some()
                    })?
                }
                (None, None) => plan,
            };
            let matched = matched.into_iter().map(str::to_owned).collect::<Vec<_>>();
            if from_files {
                files = expert_files(checkpoint, &plan, model.state().slices())?;
            }

            let state = model.state().load_checkpoint(checkpoint, &plan, options)?;
            self.consumed.extend(matched);
            state
        };
        // Each sibling group of projections is stored once, joined, so eager layers multiply by it in one call.
        let state = if self.options.join_projections {
            state.join_projection_rows()?
        } else {
            state
        };
        let state = match self.options.experts.cache_bytes() {
            Some(bytes) => cache_experts(state, files, bytes)?,
            None => state,
        };
        self.parts.push((part.to_owned(), state.clone()));
        Ok(model.with_state(state)?)
    }

    /// Reads how a `transformers` checkpoint or a GGUF file quantizes its linear weights, refusing a quantized checkpoint whose model config did not record a scheme to load it with.
    fn stored_quantization(&self) -> Result<Option<StoredQuantization>> {
        if self.source.format() != Format::Transformers {
            return Ok(None);
        }

        let config = self.source.optional_json::<Value>("config.json")?;
        let Some(quantization) = config
            .as_ref()
            .and_then(|config| config.get("quantization_config"))
            .filter(|quantization| !quantization.is_null())
        else {
            return Ok(None);
        };
        let Some(mut stored) = StoredQuantization::read(quantization)? else {
            return Ok(None);
        };
        if let StoredQuantization::Gguf { quantized, .. } = &mut stored {
            *quantized = self
                .config
                .as_ref()
                .and_then(|config| config.get("quantized_layers"))
                .and_then(Value::as_object)
                .map_or_else(BTreeSet::new, |layers| layers.keys().cloned().collect());
        }

        // A GGUF file's blocks load dense into a layer the model did not make quantized.
        if !self.config.as_ref().is_some_and(loads_quantized)
            && !matches!(stored, StoredQuantization::Gguf { .. })
        {
            return Err(Error::unsupported(format!(
                "a quantized checkpoint ({}) of a model that loads dense weights only",
                quantization
                    .get("quant_method")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown method")
            )));
        }
        Ok(Some(stored))
    }

    /// Opens the source's checkpoint on first use, and keeps it for the parts after.
    fn checkpoint(&mut self) -> Result<&Checkpoint<'static>> {
        match &mut self.checkpoint {
            Some(checkpoint) => Ok(checkpoint),
            empty @ None => {
                if let Some(path) = self.source.gguf() {
                    let checkpoint = Checkpoint::open([path])?.renamed(gguf::transformers_name)?;
                    return Ok(empty.insert(checkpoint));
                }

                let stem = match self.source.format() {
                    Format::Diffusers => "diffusion_pytorch_model",
                    _ => "model",
                };
                let files = safetensors_files(self.source.directory(), stem)?;
                Ok(empty.insert(Checkpoint::open(files)?))
            }
        }
    }

    /// Checks that every tensor in the source's checkpoint was read by a part or skipped by a rule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnmappedTensors`] if the checkpoint stores a tensor that no part read and no rule skipped.
    pub fn finish(&mut self) -> Result<()> {
        let Some(checkpoint) = &self.checkpoint else {
            return Ok(());
        };
        let unread = checkpoint
            .names()
            .into_iter()
            .filter(|name| !self.consumed.contains(*name))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if unread.is_empty() {
            Ok(())
        } else {
            Err(Error::UnmappedTensors(unread))
        }
    }

    pub fn load_whole<L>(&mut self, model: &Model<L>, rules: &RuleSet) -> Result<Model<L>> {
        let model = self.load("model", model, rules)?;
        self.finish()?;
        Ok(model)
    }

    /// Writes what this loader read to `directory` in Singe's format, as model `model` serving `head`, each part's state in `weights`, and returns each part with the file it wrote.
    ///
    /// # Errors
    ///
    /// Returns an error if the loader has not read a config, if `directory` is inside the source directory, or if the load options' data type is not `bf16`, `f16`, or `f32`.
    pub fn save(
        &self,
        directory: &Path,
        model: &str,
        head: Head,
        weights: WeightFormat,
    ) -> Result<Vec<(String, PathBuf)>> {
        let config = self
            .config
            .as_ref()
            .ok_or_else(|| Error::invalid("saving a model before reading its config"))?;
        if self.source.gguf().is_some() {
            return Err(Error::unsupported("saving a model read from a GGUF file"));
        }
        native::save(
            self.source,
            directory,
            (model, head),
            (config, self.options.data_type),
            (&self.parts, weights),
        )
    }
}

fn is_expert(name: &str) -> bool {
    name.contains(EXPERTS_GATE_UP) || name.contains(EXPERTS_DOWN)
}

fn experts_on_host(name: &str) -> Option<Device> {
    is_expert(name).then_some(Device::Cpu)
}

fn experts_unread(name: &str) -> Option<Device> {
    is_expert(name).then_some(Device::Meta)
}

fn expert_files(
    checkpoint: &Checkpoint<'_>,
    plan: &LoadPlan,
    slices: &HashMap<String, StateSlice>,
) -> Result<HashMap<String, Vec<Vec<FileTensor>>>> {
    let mut files = HashMap::new();
    for target in plan
        .targets()
        .into_iter()
        .filter(|target| is_expert(target))
    {
        let experts = match plan.source(&target) {
            Some(TensorSource::Stored(name)) => {
                let packed = checkpoint.get_file_tensor(name)?;
                let count = packed.shape().dimensions().first().copied().unwrap_or(0);
                (0..count)
                    .map(|expert| Ok(vec![packed.narrow(expert, 1)?]))
                    .collect::<Result<Vec<_>>>()?
            }
            Some(TensorSource::Pieces(pieces)) => expert_pieces(checkpoint, &target, pieces)?,
            _ => {
                return Err(Error::unsupported(format!(
                    "keeping `{target}` in the checkpoint's files, which derives it from what it stores"
                )));
            }
        };
        let experts = match slices.get(&target) {
            None => experts,
            Some(slice) => {
                let Some(range) = slice.range().filter(|_| slice.axis == 0) else {
                    return Err(Error::unsupported(format!(
                        "`{target}` in its files split other than by expert"
                    )));
                };
                experts
                    .into_iter()
                    .skip(to_usize(range.start, "first expert")?)
                    .take(to_usize(range.end - range.start, "expert count")?)
                    .collect()
            }
        };
        files.insert(target, experts);
    }
    Ok(files)
}

fn expert_pieces(
    checkpoint: &Checkpoint<'_>,
    target: &str,
    pieces: &[StatePiece],
) -> Result<Vec<Vec<FileTensor>>> {
    let mut placed = BTreeMap::<i64, Vec<(i64, FileTensor)>>::new();
    for piece in pieces {
        let &[expert, row, 0] = piece.origin.as_slice() else {
            return Err(Error::unsupported(format!(
                "reading `{target}` from pieces other than whole rows of an expert"
            )));
        };
        placed
            .entry(expert)
            .or_default()
            .push((row, checkpoint.get_file_tensor(&piece.name)?));
    }

    let mut experts = Vec::with_capacity(placed.len());
    for (index, (expert, mut parts)) in placed.into_iter().enumerate() {
        if usize::try_from(expert).ok() != Some(index) {
            return Err(Error::unsupported(format!(
                "`{target}` without expert {index}"
            )));
        }

        parts.sort_by_key(|&(row, _)| row);
        let mut next = 0;
        for (row, part) in &parts {
            let columns = part
                .shape()
                .dimensions()
                .last()
                .copied()
                .unwrap_or(1)
                .max(1);
            if *row != next {
                return Err(Error::unsupported(format!(
                    "`{target}` with a gap or overlap in expert {expert}'s rows"
                )));
            }

            next += i64::try_from(part.shape().element_count()).unwrap_or(i64::MAX) / columns;
        }

        experts.push(parts.into_iter().map(|(_, part)| part).collect());
    }
    Ok(experts)
}

fn cache_experts(
    state: ModelState,
    mut files: HashMap<String, Vec<Vec<FileTensor>>>,
    bytes: usize,
) -> Result<ModelState> {
    let mut layers = state
        .bindings()
        .filter_map(|(binding, _)| {
            let layer = binding
                .name()
                .strip_suffix(&format!("{EXPERTS_GATE_UP}weight"))?;
            // A layer's experts are banked part by part, in the order `ExpertWeight::keys` gives them: each projection's values, scale, and zero point.
            let parts = [EXPERTS_GATE_UP, EXPERTS_DOWN]
                .into_iter()
                .flat_map(|projection| {
                    EXPERT_PARTS
                        .iter()
                        .map(move |part| format!("{layer}{projection}{part}"))
                })
                .filter(|name| state.named_tensor(name).is_some())
                .collect::<Vec<_>>();
            Some((binding.name().to_owned(), parts))
        })
        .collect::<Vec<_>>();
    if layers.is_empty() {
        return Ok(state);
    }

    layers.sort();
    let names = layers
        .iter()
        .flat_map(|(_, parts)| parts.iter().cloned())
        .collect::<Vec<_>>();
    let (state, mut tensors) = state.without(&names)?;
    let mut source = |name: &str| -> Result<ExpertSource> {
        let tensor = tensors
            .remove(name)
            .ok_or_else(|| Error::invalid(format!("expert state `{name}`")))?;
        let Some(experts) = files.remove(name) else {
            return Ok(ExpertSource::Host(tensor));
        };
        Ok(ExpertSource::File(ExpertFiles::create(
            tensor.data_type(),
            tensor.shape().clone(),
            experts,
        )?))
    };
    let layers = layers
        .iter()
        .map(|(layer, parts)| {
            let parts = parts
                .iter()
                .map(|part| source(part))
                .collect::<Result<Vec<_>>>()?;
            Ok((layer.clone(), parts))
        })
        .collect::<Result<Vec<_>>>()?;
    let cache = ExpertCache::create(state.device()?, layers, bytes)?;
    Ok(state.with_expert_cache(cache))
}
