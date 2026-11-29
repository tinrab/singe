//! A GGUF file read as the `transformers` snapshot it was converted from: a `config.json`, a `tokenizer.json`, and the other files a snapshot holds, rebuilt from the file's metadata, and its tensors under `transformers`' names.
//!
//! The rebuilding follows `transformers`' own GGUF loading: `integrations/ggml.py` for the config, `modeling_gguf_pytorch_utils.py` for the tensor names and Llama's permuted query and key rows, and `integrations/gguf/gguf_tokenizer_mapping.py` for the tokenizer.
//! Its `config.json` records each tensor's ggml type as a `quantization_config` of method `gguf`, which [`crate::quantization`] reads.
//!
//! [`build`] writes the other way, a `transformers` snapshot as a GGUF file, with the keys and names llama.cpp's `convert_hf_to_gguf.py` writes.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use serde_json::{Map, Value, json};
use singe::{
    DataType, Error as SingeError, Result as SingeResult, Tensor,
    data_type::{bf16, f16},
    nn::{
        Checkpoint,
        checkpoint::gguf::{self, GgmlType, GgufEntry, GgufHeader, GgufValue},
    },
};

use crate::{
    Format, Source,
    error::{Error, Result},
    format::safetensors_files,
};

/// The architectures Singe reads from GGUF files, by their `general.architecture`, which is also their `transformers` model type, and the class of each.
const ARCHITECTURES: &[(&str, &str)] = &[
    ("llama", "LlamaForCausalLM"),
    ("qwen2", "Qwen2ForCausalLM"),
    ("qwen3", "Qwen3ForCausalLM"),
];

/// GGUF's names for the parts of a block, and `transformers`' (`gguf-py/gguf/tensor_mapping.py`).
const BLOCK_NAMES: &[(&str, &str)] = &[
    ("attn_norm", "input_layernorm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("ffn_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];

/// The `tokenizer.ggml.token_type` of a token of the vocabulary.
const NORMAL: i32 = 1;

/// The `tokenizer.ggml.token_type` of a control token, which becomes a special token.
const CONTROL: i32 = 3;

/// The `tokenizer.ggml.token_type` of a user-defined token, which becomes an added token that is not special, such as `<think>`.
const USER_DEFINED: i32 = 4;

/// The `tokenizer.ggml.token_type` of a row of the embeddings no token names.
const UNUSED: i32 = 5;

/// The split before byte-level encoding of the vocabularies `tokenizer.ggml.pre` names that Singe reads, as `transformers` sets them.
const SPLITS: &[(&str, &str)] = &[(
    "qwen2",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)];

/// The `general.file_type` llama.cpp gives a file whose matrices are all of one ggml type (`LLAMA_FTYPE_MOSTLY_*`).
const FILE_TYPES: &[(GgmlType, u32)] = &[
    (GgmlType::F16, 1),
    (GgmlType::Q8_0, 7),
    (GgmlType::Bf16, 32),
];

/// The files a GGUF file stands in for, by their names in a snapshot, and the file itself.
#[derive(Debug)]
pub struct GgufFiles {
    path: PathBuf,
    kind: String,
    files: BTreeMap<String, Value>,
}

impl GgufFiles {
    /// Reads the GGUF file at `path` and rebuilds the snapshot files it stands in for.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, or if its architecture or tokenizer is not one Singe reads.
    pub fn read(path: &Path) -> Result<Self> {
        let header = GgufHeader::read(path)?;
        let architecture = string(&header, "general.architecture")?;
        let &(kind, class) = ARCHITECTURES
            .iter()
            .find(|(name, _)| *name == architecture)
            .ok_or_else(|| {
                Error::unsupported(format!("GGUF files of the `{architecture}` architecture"))
            })?;
        let tokens = strings(&header, "tokenizer.ggml.tokens")?;
        let mut files = BTreeMap::new();
        files.insert(
            "config.json".to_owned(),
            config(&header, kind, class, tokens.len())?,
        );
        files.insert("tokenizer.json".to_owned(), tokenizer(&header, &tokens)?);
        files.insert(
            "tokenizer_config.json".to_owned(),
            tokenizer_config(&header, &tokens),
        );
        files.insert(
            "generation_config.json".to_owned(),
            json!({
                "bos_token_id": integer(&header, "tokenizer.ggml.bos_token_id"),
                "eos_token_id": integer(&header, "tokenizer.ggml.eos_token_id"),
            }),
        );
        Ok(Self {
            path: path.to_owned(),
            kind: kind.to_owned(),
            files,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the `transformers` model type the file holds.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Returns the rebuilt file `name`, such as `config.json`.
    #[must_use]
    pub fn file(&self, name: &str) -> Option<&Value> {
        self.files.get(name)
    }
}

/// Returns the `transformers` name of the GGUF tensor `name`, or `name` itself for one `transformers` has no name for, which the load then reports as unread.
#[must_use]
pub fn transformers_name(name: &str) -> String {
    match name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
        "output_norm.weight" => return "model.norm.weight".to_owned(),
        "output.weight" => return "lm_head.weight".to_owned(),
        _ => {}
    }

    let Some(rest) = name.strip_prefix("blk.") else {
        return name.to_owned();
    };
    let Some((layer, part)) = rest.split_once('.') else {
        return name.to_owned();
    };
    let Some((part, suffix)) = part.rsplit_once('.') else {
        return name.to_owned();
    };
    BLOCK_NAMES
        .iter()
        .find(|(gguf, _)| *gguf == part)
        .map_or_else(
            || name.to_owned(),
            |(_, renamed)| format!("model.layers.{layer}.{renamed}.{suffix}"),
        )
}

fn value<'a>(header: &'a GgufHeader, key: &str) -> Result<&'a GgufValue> {
    header
        .get(key)
        .ok_or_else(|| Error::invalid(format!("a GGUF file without `{key}`")))
}

fn string<'a>(header: &'a GgufHeader, key: &str) -> Result<&'a str> {
    value(header, key)?
        .as_str()
        .ok_or_else(|| Error::invalid(format!("GGUF `{key}` that is not a string")))
}

fn strings(header: &GgufHeader, key: &str) -> Result<Vec<String>> {
    value(header, key)?
        .as_array()
        .and_then(|values| {
            values
                .iter()
                .map(|value| value.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| Error::invalid(format!("GGUF `{key}` that is not a list of strings")))
}

fn integer(header: &GgufHeader, key: &str) -> Option<i64> {
    header.get(key).and_then(GgufValue::as_i64)
}

fn number(header: &GgufHeader, key: &str) -> Option<f64> {
    header.get(key).and_then(GgufValue::as_f64)
}

/// Builds `config.json` from `{architecture}.*` keys, as `GGUF_CONFIG_MAPPING` renames them, with each quantized tensor's ggml type in its `quantization_config`.
fn config(header: &GgufHeader, kind: &str, class: &str, vocabulary: usize) -> Result<Value> {
    let key = |name: &str| format!("{kind}.{name}");
    let required = |name: &str| {
        integer(header, &key(name))
            .ok_or_else(|| Error::invalid(format!("a GGUF file without `{}`", key(name))))
    };
    let heads = required("attention.head_count")?;
    let kv_heads = integer(header, &key("attention.head_count_kv")).unwrap_or(heads);
    let names = header
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect::<BTreeSet<_>>();
    let mut config = Map::new();
    config.insert("model_type".to_owned(), json!(kind));
    config.insert("architectures".to_owned(), json!([class]));
    config.insert(
        "hidden_size".to_owned(),
        json!(required("embedding_length")?),
    );
    config.insert(
        "intermediate_size".to_owned(),
        json!(required("feed_forward_length")?),
    );
    config.insert(
        "num_hidden_layers".to_owned(),
        json!(required("block_count")?),
    );
    config.insert("num_attention_heads".to_owned(), json!(heads));
    config.insert("num_key_value_heads".to_owned(), json!(kv_heads));
    config.insert("vocab_size".to_owned(), json!(vocabulary));
    // Blocks name no floating type, so a load defaults to BF16 rather than F32.
    config.insert("torch_dtype".to_owned(), json!("bfloat16"));
    // llama.cpp writes the output projection only when it is not the token embeddings.
    config.insert(
        "tie_word_embeddings".to_owned(),
        json!(!names.contains("output.weight")),
    );
    for (gguf, name) in [
        ("context_length", "max_position_embeddings"),
        ("attention.key_length", "head_dim"),
        ("rope.dimension_count", "head_dim"),
    ] {
        if let Some(value) = integer(header, &key(gguf)) {
            config.entry(name).or_insert(json!(value));
        }
    }

    for (gguf, name) in [
        ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        ("rope.freq_base", "rope_theta"),
    ] {
        if let Some(value) = number(header, &key(gguf)) {
            config.insert(name.to_owned(), json!(value));
        }
    }

    for (gguf, name) in [
        ("bos_token_id", "bos_token_id"),
        ("eos_token_id", "eos_token_id"),
        ("padding_token_id", "pad_token_id"),
    ] {
        config.insert(
            name.to_owned(),
            json!(integer(header, &format!("tokenizer.ggml.{gguf}"))),
        );
    }

    if let Some(scaling) = string(header, &key("rope.scaling.type"))
        .ok()
        .filter(|scaling| *scaling != "none")
    {
        return Err(Error::unsupported(format!(
            "GGUF files with `{scaling}` rotary scaling"
        )));
    }

    let types = header
        .tensors
        .iter()
        .filter(|tensor| tensor.ggml_type.data_type().is_none())
        .map(|tensor| {
            (
                transformers_name(&tensor.name),
                json!(tensor.ggml_type.name()),
            )
        })
        .collect::<Map<_, _>>();
    let mut quantization = Map::new();
    quantization.insert("quant_method".to_owned(), json!("gguf"));
    quantization.insert("types".to_owned(), Value::Object(types));
    // llama.cpp interleaves the halves of each of Llama's query and key heads for its rotary embedding.
    if kind == "llama" {
        quantization.insert("permuted_heads".to_owned(), json!([heads, kv_heads]));
    }

    config.insert(
        "quantization_config".to_owned(),
        Value::Object(quantization),
    );
    Ok(Value::Object(config))
}

/// Builds `tokenizer.json` for a byte-level BPE vocabulary, `tokenizer.ggml.model` `gpt2`, as `transformers`' `byte_level_tokenizer` and `set_split_regex` do.
fn tokenizer(header: &GgufHeader, tokens: &[String]) -> Result<Value> {
    let model = string(header, "tokenizer.ggml.model")?;
    if model != "gpt2" {
        return Err(Error::unsupported(format!(
            "GGUF files with a `{model}` tokenizer"
        )));
    }

    let alphabet = byte_alphabet();
    let spelled = |token: &str| token.chars().all(|character| alphabet.contains(&character));
    let vocab = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| {
            let token = if spelled(token) {
                token.clone()
            } else {
                token
                    .bytes()
                    .map(|byte| alphabet[usize::from(byte)])
                    .collect()
            };
            (token, json!(id))
        })
        .collect::<Map<_, _>>();
    let merges = strings(header, "tokenizer.ggml.merges")?;
    let types = header
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_array)
        .unwrap_or_default();
    let added = tokens
        .iter()
        .zip(types)
        .enumerate()
        .filter_map(|(id, (token, kind))| {
            let special = match kind.as_i64().and_then(|kind| i32::try_from(kind).ok()) {
                // A control token outside the byte alphabet is one llama.cpp mislabels, which `transformers` leaves out.
                Some(CONTROL) if spelled(token) => true,
                Some(USER_DEFINED) => false,
                _ => return None,
            };
            Some(json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": special,
            }))
        })
        .collect::<Vec<_>>();
    let pre = header
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .unwrap_or_default();
    let pre_tokenizer = match SPLITS.iter().find(|(name, _)| *name == pre) {
        Some((_, split)) => json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            ],
        }),
        None => {
            json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true})
        }
    };
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        },
    }))
}

/// Builds `tokenizer_config.json`: the chat template, and the special tokens by their text.
fn tokenizer_config(header: &GgufHeader, tokens: &[String]) -> Value {
    let token = |key: &str| {
        integer(header, &format!("tokenizer.ggml.{key}"))
            .and_then(|id| usize::try_from(id).ok())
            .and_then(|id| tokens.get(id))
            .map_or(Value::Null, |token| json!(token))
    };
    json!({
        "chat_template": header.get("tokenizer.chat_template").and_then(GgufValue::as_str),
        "bos_token": token("bos_token_id"),
        "eos_token": token("eos_token_id"),
        "unk_token": token("unknown_token_id"),
        "pad_token": token("padding_token_id"),
        "add_bos_token": header.get("tokenizer.ggml.add_bos_token").and_then(GgufValue::as_bool).unwrap_or(false),
    })
}

/// Returns the characters GPT-2's byte-level encoding spells each byte with, by byte (`bytes_to_unicode`).
fn byte_alphabet() -> Vec<char> {
    let printable = |byte: u32| {
        (u32::from(b'!')..=u32::from(b'~')).contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte)
    };
    let mut next = 256;
    (0..256_u32)
        .map(|byte| {
            let code = if printable(byte) {
                byte
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(code).unwrap_or_default()
        })
        .collect()
}

/// Writes the `transformers` snapshot `source`, a dense Llama, Qwen2 or Qwen3 model, as a GGUF file at `output`: its matrices in `matrices` (`F16`, `BF16` or `Q8_0`), its norms in `F32`, and its config and tokenizer as the metadata llama.cpp reads.
/// A matrix whose rows do not split into `Q8_0` blocks of 32 is written in `F16`; Llama's query and key rows are interleaved per head, as llama.cpp's rotary embedding reads them.
/// Returns the number of tensors written.
///
/// # Errors
///
/// Returns an error if the source is not a dense snapshot of those models, if its tokenizer is not a byte-level BPE whose pre-tokenizer GGUF names, or if a tensor cannot be read or written.
pub fn build(source: &Source, output: &Path, matrices: GgmlType) -> Result<usize> {
    let &(_, file_type) = FILE_TYPES
        .iter()
        .find(|(ggml_type, _)| *ggml_type == matrices)
        .ok_or_else(|| Error::unsupported(format!("GGUF files of {} matrices", matrices.name())))?;
    if source.format() != Format::Transformers || source.gguf().is_some() {
        return Err(Error::unsupported(
            "GGUF files built from other than a transformers snapshot",
        ));
    }

    let config: Value = source.json("config.json")?;
    if !config["quantization_config"].is_null() {
        return Err(Error::unsupported(
            "GGUF files built from a quantized checkpoint",
        ));
    }

    if !config["rope_scaling"].is_null() {
        return Err(Error::unsupported(
            "GGUF files of models with rotary scaling",
        ));
    }

    let kind = config["model_type"].as_str().unwrap_or_default();
    let &(architecture, _) = ARCHITECTURES
        .iter()
        .find(|(name, _)| *name == kind)
        .ok_or_else(|| Error::unsupported(format!("GGUF files of `{kind}` models")))?;

    let number = |key: &str| {
        config[key]
            .as_i64()
            .ok_or_else(|| Error::invalid(format!("a config without `{key}`")))
    };
    let heads = number("num_attention_heads")?;
    let kv_heads = config["num_key_value_heads"].as_i64().unwrap_or(heads);
    let width = number("hidden_size")?;
    let head_dim = config["head_dim"].as_i64().unwrap_or(width / heads);
    let tokens = tokens(source, number("vocab_size")?)?;
    let key = |name: &str| format!("{architecture}.{name}");
    let count = |value: i64| {
        u32::try_from(value)
            .map(GgufValue::U32)
            .map_err(|_| Error::invalid(format!("a config value of {value}")))
    };
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_owned(),
        GgufValue::String(architecture.to_owned()),
    );
    metadata.insert("general.file_type".to_owned(), GgufValue::U32(file_type));
    metadata.insert("general.quantization_version".to_owned(), GgufValue::U32(2));
    for (name, value) in [
        ("context_length", number("max_position_embeddings")?),
        ("embedding_length", width),
        ("block_count", number("num_hidden_layers")?),
        ("feed_forward_length", number("intermediate_size")?),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        (
            "vocab_size",
            i64::try_from(tokens.tokens.len()).unwrap_or(i64::MAX),
        ),
    ] {
        metadata.insert(key(name), count(value)?);
    }

    // Llama's head width is the rotation's, and Qwen's may differ from the width over the heads.
    let head_keys: &[&str] = if architecture == "llama" {
        &["rope.dimension_count"]
    } else {
        &["attention.key_length", "attention.value_length"]
    };
    for name in head_keys {
        metadata.insert(key(name), count(head_dim)?);
    }

    let theta = config["rope_theta"]
        .as_f64()
        .or_else(|| config["rope_parameters"]["rope_theta"].as_f64())
        .unwrap_or(10_000.0);
    let eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6);
    metadata.insert(key("rope.freq_base"), GgufValue::F32(theta as f32));
    metadata.insert(
        key("attention.layer_norm_rms_epsilon"),
        GgufValue::F32(eps as f32),
    );
    tokens.insert(source, &config, &mut metadata)?;

    let checkpoint = Checkpoint::open(safetensors_files(source.directory(), "model")?)?;
    let tied = config["tie_word_embeddings"].as_bool().unwrap_or(false);
    let (mut sources, mut entries) = (Vec::new(), Vec::new());
    for name in checkpoint.names() {
        if name.ends_with("rotary_emb.inv_freq") || (tied && name == "lm_head.weight") {
            continue;
        }

        let renamed = gguf_name(name).ok_or_else(|| {
            Error::unsupported(format!("tensor `{name}`, which GGUF has no name for"))
        })?;
        let shape = checkpoint.get_shape(name)?;
        let ggml_type = match shape.dimensions() {
            [_, columns] if matrices != GgmlType::Q8_0 || columns % 32 == 0 => matrices,
            [_, _] => GgmlType::F16,
            _ => GgmlType::F32,
        };
        let permuted = if architecture == "llama" {
            permuted_heads(name, [heads, kv_heads])
        } else {
            None
        };
        sources.push((name, permuted));
        entries.push(GgufEntry {
            name: renamed,
            shape,
            ggml_type,
        });
    }

    gguf::write(output, &metadata, &entries, |index| {
        let (name, permuted) = sources[index];
        let entry = &entries[index];
        let mut values = checkpoint
            .get_tensor(name, DataType::F32)?
            .to_vec::<f32>()?;
        if let (Some(heads), Some(&rows)) = (permuted, entry.shape.dimensions().first()) {
            let (rows, heads) = (rows.unsigned_abs() as usize, heads.unsigned_abs() as usize);
            let width = values.len() / rows.max(1);
            values = interleaved_rows(rows, heads)
                .iter()
                .flat_map(|&row| &values[row * width..(row + 1) * width])
                .copied()
                .collect();
        }
        Ok(encoded(&values, entry.ggml_type))
    })?;
    Ok(entries.len())
}

/// Returns the GGUF name of the `transformers` tensor `name`, the inverse of [`transformers_name`], or `None` for one GGUF has no name for.
fn gguf_name(name: &str) -> Option<String> {
    match name {
        "model.embed_tokens.weight" => return Some("token_embd.weight".to_owned()),
        "model.norm.weight" => return Some("output_norm.weight".to_owned()),
        "lm_head.weight" => return Some("output.weight".to_owned()),
        _ => {}
    }

    let (layer, part) = name.strip_prefix("model.layers.")?.split_once('.')?;
    let (part, suffix) = part.rsplit_once('.')?;
    let (gguf, _) = BLOCK_NAMES.iter().find(|(_, renamed)| *renamed == part)?;
    Some(format!("blk.{layer}.{gguf}.{suffix}"))
}

/// Returns the heads of the `transformers` tensor `name` when it is a query or key projection, whose rows llama.cpp interleaves per head for Llama, given the model's query and key-value `heads`.
pub(crate) fn permuted_heads(name: &str, [heads, kv_heads]: [i64; 2]) -> Option<i64> {
    if name.contains(".self_attn.q_proj.") {
        Some(heads)
    } else if name.contains(".self_attn.k_proj.") {
        Some(kv_heads)
    } else {
        None
    }
}

/// Returns the source row of each row of a Llama query or key projection of `rows` rows over `heads` heads in llama.cpp's order, which interleaves the halves of each head's rows (`LlamaModel.permute` in `convert_hf_to_gguf.py`).
fn interleaved_rows(rows: usize, heads: usize) -> Vec<usize> {
    let half = rows / heads / 2;
    (0..rows)
        .map(|row| {
            let (head, within) = (row / (2 * half), row % (2 * half));
            head * 2 * half + (within % 2) * half + within / 2
        })
        .collect()
}

/// Returns the source row of each row of a query or key projection of `rows` rows over `heads` heads in `transformers`' order, the inverse of [`interleaved_rows`] (`reverse_permute_weights` in `modeling_gguf_pytorch_utils.py`).
pub(crate) fn deinterleaved_rows(rows: usize, heads: usize) -> Vec<usize> {
    let half = rows / heads / 2;
    (0..rows)
        .map(|row| {
            let (head, within) = (row / (2 * half), row % (2 * half));
            let (part, index) = (within / half, within % half);
            head * 2 * half + index * 2 + part
        })
        .collect()
}

/// Returns `tensor`, a query or key projection's weight or bias, with its rows in [`deinterleaved_rows`]' order.
pub(crate) fn deinterleaved(tensor: &Tensor, heads: i64) -> SingeResult<Tensor> {
    let dimensions = tensor.shape().dimensions().to_vec();
    let Some((&rows, rest)) = dimensions.split_first() else {
        return Err(SingeError::invalid_argument("permuted rows of a scalar"));
    };
    let mut split = vec![heads, rows / heads / 2, 2];
    split.extend(rest);
    tensor
        .reshape(split)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(dimensions)
}

/// Returns `values` as `ggml_type` stores them: plain little-endian values, or `Q8_0` blocks of an `F16` scale, the largest magnitude over 127, and 32 rounded `i8` values (`quantize_row_q8_0_ref` in `ggml-quants.c`).
fn encoded(values: &[f32], ggml_type: GgmlType) -> Vec<u8> {
    match ggml_type {
        GgmlType::F16 => values
            .iter()
            .flat_map(|&value| f16::from_f32(value).to_bits().to_le_bytes())
            .collect(),
        GgmlType::Bf16 => values
            .iter()
            .flat_map(|&value| bf16::from_f32(value).to_bits().to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => values
            .chunks(32)
            .flat_map(|block| {
                let largest = block
                    .iter()
                    .fold(0.0_f32, |largest, value| largest.max(value.abs()));
                let scale = largest / 127.0;
                let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                f16::from_f32(scale)
                    .to_bits()
                    .to_le_bytes()
                    .into_iter()
                    .chain(
                        block
                            .iter()
                            .map(|&value| ((value * inverse).round() as i8).cast_unsigned()),
                    )
                    .collect::<Vec<_>>()
            })
            .collect(),
        _ => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    }
}

/// A byte-level BPE vocabulary as GGUF stores it: each token by id with its type, and the merges.
struct GgufTokens {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
    pre: &'static str,
}

/// Reads `tokenizer.json`'s vocabulary, added tokens and merges, with the embeddings' `rows` rows named, those no token names as `[PAD{id}]` of type [`UNUSED`], as `convert_hf_to_gguf.py` names them.
fn tokens(source: &Source, rows: i64) -> Result<GgufTokens> {
    let tokenizer: Value = source.json("tokenizer.json")?;
    let model = &tokenizer["model"];
    if model["type"].as_str() != Some("BPE") {
        return Err(Error::unsupported(
            "GGUF files of a tokenizer other than BPE",
        ));
    }

    let pre_tokenizer = &tokenizer["pre_tokenizer"];
    let byte_level = |value: &Value| value["type"] == "ByteLevel";
    let pre = match pre_tokenizer["pretokenizers"].as_array().map(Vec::as_slice) {
        Some([split, level])
            if byte_level(level)
                && SPLITS
                    .iter()
                    .any(|(_, regex)| split["pattern"]["Regex"] == *regex) =>
        {
            "qwen2"
        }
        Some([digits, level])
            if byte_level(level)
                && digits["type"] == "Digits"
                && digits["individual_digits"] == true =>
        {
            "smollm"
        }
        _ if byte_level(pre_tokenizer) => "gpt2",
        _ => {
            return Err(Error::unsupported(format!(
                "GGUF files of a tokenizer whose pre-tokenizer is {pre_tokenizer}"
            )));
        }
    };

    let rows = usize::try_from(rows).unwrap_or_default();
    let mut named = vec![None; rows];
    let mut place = |id: Option<u64>, token: &str, kind: i32| {
        let id = id
            .and_then(|id| usize::try_from(id).ok())
            .unwrap_or(usize::MAX);
        if id >= named.len() {
            named.resize(id + 1, None);
        }

        named[id] = Some((token.to_owned(), kind));
    };
    for (token, id) in model["vocab"].as_object().into_iter().flatten() {
        place(id.as_u64(), token, NORMAL);
    }

    for added in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        let kind = if added["special"] == true {
            CONTROL
        } else {
            USER_DEFINED
        };
        place(
            added["id"].as_u64(),
            added["content"].as_str().unwrap_or_default(),
            kind,
        );
    }

    let (tokens, types) = named
        .into_iter()
        .enumerate()
        .map(|(id, token)| token.unwrap_or_else(|| (format!("[PAD{id}]"), UNUSED)))
        .unzip();
    let merges = model["merges"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|merge| match merge {
            Value::Array(pair) => pair
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" "),
            other => other.as_str().unwrap_or_default().to_owned(),
        })
        .collect();
    Ok(GgufTokens {
        tokens,
        types,
        merges,
        pre,
    })
}

impl GgufTokens {
    /// Adds the `tokenizer.*` keys: the vocabulary, the special tokens `tokenizer_config.json` names, or else the config's ids, and the chat template.
    fn insert(
        self,
        source: &Source,
        config: &Value,
        metadata: &mut BTreeMap<String, GgufValue>,
    ) -> Result<()> {
        let settings: Value = source
            .optional_json("tokenizer_config.json")?
            .unwrap_or_default();
        let id_of = |name: &str| {
            let text = match &settings[name] {
                Value::String(text) => Some(text.as_str()),
                Value::Object(token) => token["content"].as_str(),
                _ => None,
            };
            text.and_then(|text| self.tokens.iter().position(|token| token == text))
                .and_then(|id| u32::try_from(id).ok())
        };
        let config_id = |name: &str| {
            match &config[name] {
                Value::Array(ids) => ids.first().and_then(Value::as_u64),
                id => id.as_u64(),
            }
            .and_then(|id| u32::try_from(id).ok())
        };
        // Each special token by its name in `tokenizer_config.json`, `config.json`, and the GGUF file.
        for (name, config_name, key) in [
            ("bos_token", "bos_token_id", "bos_token_id"),
            ("eos_token", "eos_token_id", "eos_token_id"),
            ("pad_token", "pad_token_id", "padding_token_id"),
        ] {
            if let Some(id) = id_of(name).or_else(|| config_id(config_name)) {
                metadata.insert(format!("tokenizer.ggml.{key}"), GgufValue::U32(id));
            }
        }

        metadata.insert(
            "tokenizer.ggml.add_bos_token".to_owned(),
            GgufValue::Bool(settings["add_bos_token"] == true),
        );
        let template = match settings["chat_template"].as_str() {
            Some(template) => Some(template.to_owned()),
            None if source.has("chat_template.jinja") => Some(source.text("chat_template.jinja")?),
            None => None,
        };
        if let Some(template) = template {
            metadata.insert(
                "tokenizer.chat_template".to_owned(),
                GgufValue::String(template),
            );
        }

        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            GgufValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            GgufValue::String(self.pre.to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            GgufValue::Array(self.tokens.into_iter().map(GgufValue::String).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            GgufValue::Array(self.types.into_iter().map(GgufValue::I32).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            GgufValue::Array(self.merges.into_iter().map(GgufValue::String).collect()),
        );
        Ok(())
    }
}
