//! The tokenizers `transformers` converts a snapshot's slow-tokenizer files to when it has no `tokenizer.json`: BERT's `WordPiece` from `vocab.txt`, CLIP's and `RoBERTa`'s byte-level BPE from `vocab.json` and `merges.txt`, and `XLM-RoBERTa`'s Unigram from `sentencepiece.bpe.model`.
//! ESM's `vocab.txt` is no `WordPiece` vocabulary, so it builds the tokenizer `EsmTokenizer` tokenizes as, and `BigBird`'s `spiece.model` the one `BigBirdTokenizer` builds.
//! Mistral's `tekken.json` becomes the byte-level BPE tokenizer `transformers`' `MistralConverter` builds.

use std::{collections::HashMap, fs, str::FromStr};

use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::{
    error::{Error, Result},
    processor::{base64, sentencepiece, text::special_token},
    source::Source,
};

pub(crate) fn convert(source: &Source) -> Result<Tokenizer> {
    // A config that names no tokenizer class leaves it to the model's type, as `AutoTokenizer` chooses.
    let model_type = source
        .optional_json("config.json")?
        .and_then(|config: Value| config["model_type"].as_str().map(str::to_owned));
    let class = tokenizer_config(source)?["tokenizer_class"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| {
            (model_type.as_deref() == Some("big_bird")).then(|| "BigBirdTokenizer".to_owned())
        })
        .unwrap_or_default();
    if source.has("tekken.json") {
        tekken(source)
    } else if source.has("vocab.txt") && class == "EsmTokenizer" {
        esm(source)
    } else if source.has("vocab.txt") {
        wordpiece(source)
    } else if source.has("merges.txt") {
        byte_level_bpe(source)
    } else if source.has("sentencepiece.bpe.model") {
        xlm_roberta(source)
    } else if source.has("spiece.model") && class == "BigBirdTokenizer" {
        big_bird(source)
    } else {
        Err(Error::unsupported(
            "a snapshot without tokenizer.json, tekken.json, vocab.txt, merges.txt, sentencepiece.bpe.model, or BigBird's spiece.model",
        ))
    }
}

pub(crate) fn tokenizer_config(source: &Source) -> Result<Value> {
    Ok(source
        .optional_json("tokenizer_config.json")?
        .unwrap_or(Value::Null))
}

pub(crate) fn special_or(config: &Value, name: &str, default: &str) -> String {
    special_token(config, name).unwrap_or(default).to_owned()
}

fn build(tokenizer: &Value, what: &'static str) -> Result<Tokenizer> {
    Tokenizer::from_str(&tokenizer.to_string()).map_err(|source| Error::Tokenizer { what, source })
}

/// Builds the tokenizer `transformers`' `BertConverter` makes of a slow `BertTokenizer`: `vocab.txt`'s `WordPiece` vocabulary, with the casing, accents, and special tokens `tokenizer_config.json` gives.
fn wordpiece(source: &Source) -> Result<Tokenizer> {
    let config = tokenizer_config(source)?;
    let flag = |name: &str| config[name].as_bool().unwrap_or(true);
    let (unknown, separator, padding, classifier, mask) = (
        special_or(&config, "unk_token", "[UNK]"),
        special_or(&config, "sep_token", "[SEP]"),
        special_or(&config, "pad_token", "[PAD]"),
        special_or(&config, "cls_token", "[CLS]"),
        special_or(&config, "mask_token", "[MASK]"),
    );

    let path = source.directory().join("vocab.txt");
    let text = fs::read_to_string(&path).map_err(Error::io(&path))?;
    let mut vocabulary = Map::new();
    // A token listed twice takes its later id, as `transformers`' `load_vocab` reads it.
    for (id, token) in text.lines().enumerate() {
        vocabulary.insert(token.to_owned(), json!(id));
    }

    let id = |token: &str| vocabulary_id(&vocabulary, "vocab.txt", token);
    let added = [&padding, &unknown, &classifier, &separator, &mask]
        .into_iter()
        .map(|token| Ok(added_token(id(token)?, token, false)))
        .collect::<Result<Vec<_>>>()?;
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": flag("tokenize_chinese_chars"),
            "strip_accents": config["strip_accents"].as_bool(),
            "lowercase": flag("do_lower_case"),
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                special_piece(&classifier, 0), sequence_piece("A", 0), special_piece(&separator, 0),
            ],
            "pair": [
                special_piece(&classifier, 0), sequence_piece("A", 0), special_piece(&separator, 0),
                sequence_piece("B", 1), special_piece(&separator, 1),
            ],
            "special_tokens": {
                &classifier: template_token(&classifier, id(&classifier)?),
                &separator: template_token(&separator, id(&separator)?),
            },
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {
            "type": "WordPiece",
            "unk_token": unknown,
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocabulary,
        },
    });
    build(&tokenizer, "build a WordPiece tokenizer from vocab.txt")
}

/// Builds the tokenizer `EsmTokenizer` tokenizes as: every vocabulary token split out of the text first, the longest first, as its trie of unsplittable tokens does, and what remains split at whitespace and looked up whole, between `<cls>` and `<eos>`.
fn esm(source: &Source) -> Result<Tokenizer> {
    let config = tokenizer_config(source)?;
    let names = [
        "cls_token",
        "eos_token",
        "pad_token",
        "unk_token",
        "mask_token",
    ];
    let defaults = ["<cls>", "<eos>", "<pad>", "<unk>", "<mask>"];
    let special = names
        .iter()
        .zip(defaults)
        .map(|(name, default)| special_or(&config, name, default))
        .collect::<Vec<_>>();
    let (classifier, end, unknown) = (&special[0], &special[1], &special[3]);

    let path = source.directory().join("vocab.txt");
    let text = fs::read_to_string(&path).map_err(Error::io(&path))?;
    let mut vocabulary = Map::new();
    let mut added = Vec::new();
    for (id, token) in text.lines().map(str::trim).enumerate() {
        vocabulary.insert(token.to_owned(), json!(id));
        let mut entry = added_token(id, token, false);
        entry["special"] = json!(special.iter().any(|name| name == token));
        added.push(entry);
    }

    let id = |token: &str| vocabulary_id(&vocabulary, "vocab.txt", token);
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [special_piece(classifier, 0), sequence_piece("A", 0), special_piece(end, 0)],
            "pair": [
                special_piece(classifier, 0), sequence_piece("A", 0), special_piece(end, 0),
                sequence_piece("B", 1), special_piece(end, 1),
            ],
            "special_tokens": {
                classifier: template_token(classifier, id(classifier)?),
                end: template_token(end, id(end)?),
            },
        },
        "model": {"type": "WordLevel", "unk_token": unknown, "vocab": vocabulary},
    });
    build(&tokenizer, "build ESM's tokenizer from vocab.txt")
}

fn byte_level_bpe(source: &Source) -> Result<Tokenizer> {
    let config = tokenizer_config(source)?;
    let class = config["tokenizer_class"].as_str().unwrap_or_default();
    if ["Bart", "Roberta", "Tapex"]
        .iter()
        .any(|prefix| class.starts_with(prefix))
    {
        return roberta_bpe(source, &config);
    }

    if !class.starts_with("CLIP") {
        return Err(Error::unsupported(format!(
            "a {class} snapshot with merges.txt but no tokenizer.json"
        )));
    }

    clip_bpe(source, &config)
}

/// Builds CLIP's byte-level BPE tokenizer from `vocab.json` and `merges.txt` as `transformers`' `CLIPTokenizer` builds it: text normalized, lowercased, and split into words, each word's last piece marked with `</w>`, between `<|startoftext|>` and `<|endoftext|>`.
fn clip_bpe(source: &Source, config: &Value) -> Result<Tokenizer> {
    let (start, end, unknown) = (
        special_or(config, "bos_token", "<|startoftext|>"),
        special_or(config, "eos_token", "<|endoftext|>"),
        special_or(config, "unk_token", "<|endoftext|>"),
    );
    let (vocabulary, merges) = bpe_files(source)?;
    let id = |token: &str| vocabulary_id(&vocabulary, "vocab.json", token);
    let added = [&start, &end]
        .into_iter()
        .map(|token| Ok(added_token(id(token)?, token, false)))
        .collect::<Result<Vec<_>>>()?;
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "NFC"},
                {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
                {"type": "Lowercase"},
            ],
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
                    },
                    "behavior": "Removed",
                    "invert": true,
                },
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            ],
        },
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": [&end, id(&end)?],
            "cls": [&start, id(&start)?],
            "trim_offsets": false,
            "add_prefix_space": false,
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": bpe_model(Some(unknown.as_str()), "</w>", &vocabulary, &merges),
    });
    build(
        &tokenizer,
        "build CLIP's BPE tokenizer from vocab.json and merges.txt",
    )
}

/// Builds `RoBERTa`'s byte-level BPE tokenizer, which BART and TAPEX share, from `vocab.json` and `merges.txt` as `transformers`' `RobertaTokenizer` builds it: bytes as characters, words with their leading space, between `<s>` and `</s>`.
fn roberta_bpe(source: &Source, config: &Value) -> Result<Tokenizer> {
    let (vocabulary, merges) = bpe_files(source)?;
    let id = |token: &str| vocabulary_id(&vocabulary, "vocab.json", token);
    let (start, end, unknown, padding, mask) = (
        special_or(config, "bos_token", "<s>"),
        special_or(config, "eos_token", "</s>"),
        special_or(config, "unk_token", "<unk>"),
        special_or(config, "pad_token", "<pad>"),
        special_or(config, "mask_token", "<mask>"),
    );
    let added = [&start, &padding, &end, &unknown, &mask]
        .into_iter()
        .map(|token| Ok(added_token(id(token)?, token, token == &mask)))
        .collect::<Result<Vec<_>>>()?;
    let add_prefix_space = config["add_prefix_space"].as_bool().unwrap_or(false);
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": add_prefix_space, "trim_offsets": true, "use_regex": true},
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": [&end, id(&end)?],
            "cls": [&start, id(&start)?],
            "trim_offsets": true,
            "add_prefix_space": add_prefix_space,
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": bpe_model(None, "", &vocabulary, &merges),
    });
    build(
        &tokenizer,
        "build RoBERTa's BPE tokenizer from vocab.json and merges.txt",
    )
}

/// Builds `XLM-RoBERTa`'s tokenizer as `transformers`' converter builds it from `sentencepiece.bpe.model`: fairseq's four special tokens first, the model's pieces but its own first three, and `<mask>` last, under a Unigram model with the model's normalizer and `▁` for spaces.
fn xlm_roberta(source: &Source) -> Result<Tokenizer> {
    let model = sentencepiece::read(&source.directory().join("sentencepiece.bpe.model"))?;
    let mut vocabulary = ["<s>", "<pad>", "</s>", "<unk>"]
        .iter()
        .map(|token| json!([token, 0.0]))
        .collect::<Vec<_>>();
    vocabulary.extend(
        model
            .pieces
            .iter()
            .skip(3)
            .map(|piece| json!([piece.text, piece.score])),
    );
    vocabulary.push(json!(["<mask>", 0.0]));
    let mask = vocabulary.len() - 1;
    let mut normalizers = vec![
        json!({"type": "Replace", "pattern": {"String": "``"}, "content": "\""}),
        json!({"type": "Replace", "pattern": {"String": "''"}, "content": "\""}),
    ];
    normalizers.push(if model.charsmap.is_empty() {
        json!({"type": "NFKC"})
    } else {
        json!({"type": "Precompiled", "precompiled_charsmap": base64::encode(&model.charsmap)})
    });
    normalizers.push(json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}));
    let metaspace =
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true});
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": [
            added_token(0, "<s>", false), added_token(1, "<pad>", false),
            added_token(2, "</s>", false), added_token(3, "<unk>", false),
            added_token(mask, "<mask>", true),
        ],
        "normalizer": {"type": "Sequence", "normalizers": normalizers},
        "pre_tokenizer": metaspace,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [special_piece("<s>", 0), sequence_piece("A", 0), special_piece("</s>", 0)],
            "pair": [
                special_piece("<s>", 0), sequence_piece("A", 0), special_piece("</s>", 0),
                special_piece("</s>", 0), sequence_piece("B", 0), special_piece("</s>", 0),
            ],
            "special_tokens": {
                "<s>": template_token("<s>", 0),
                "</s>": template_token("</s>", 2),
            },
        },
        "decoder": metaspace,
        "model": {"type": "Unigram", "unk_id": 3, "vocab": vocabulary, "byte_fallback": false},
    });
    build(
        &tokenizer,
        "build XLM-RoBERTa's tokenizer from sentencepiece.bpe.model",
    )
}

/// Builds `BigBird`'s Unigram tokenizer from `spiece.model` as `transformers`' `BigBirdTokenizer` builds it: runs of spaces become one `▁`, words split at `▁` with one before the first, every piece but the normal ones an added token, between `[CLS]` and `[SEP]`.
fn big_bird(source: &Source) -> Result<Tokenizer> {
    let config = tokenizer_config(source)?;
    let names = [
        "pad_token",
        "eos_token",
        "bos_token",
        "cls_token",
        "sep_token",
        "mask_token",
        "unk_token",
    ];
    let defaults = ["<pad>", "</s>", "<s>", "[CLS]", "[SEP]", "[MASK]", "<unk>"];
    let special = names
        .iter()
        .zip(defaults)
        .map(|(name, default)| special_or(&config, name, default))
        .collect::<Vec<_>>();
    let (classifier, separator, unknown) = (&special[3], &special[4], &special[6]);
    let model = sentencepiece::read(&source.directory().join("spiece.model"))?;
    let vocabulary = model
        .pieces
        .iter()
        .map(|piece| json!([piece.text, piece.score]))
        .collect::<Vec<_>>();
    let id = |token: &str| {
        model
            .pieces
            .iter()
            .position(|piece| piece.text == token)
            .ok_or_else(|| Error::unsupported(format!("a spiece.model without {token}")))
    };
    let added = model
        .pieces
        .iter()
        .enumerate()
        .filter(|(_, piece)| !piece.is_normal)
        .map(|(index, piece)| {
            let mut entry = added_token(index, &piece.text, false);
            entry["special"] = json!(special.contains(&piece.text));
            // The unknown piece alone matches normalized text, as the reference's added tokens have it.
            entry["normalized"] = json!(&piece.text == unknown);
            entry
        })
        .collect::<Vec<_>>();
    let metaspace =
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true});
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Strip", "strip_left": false, "strip_right": false},
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "▁"},
        ]},
        "pre_tokenizer": metaspace,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [special_piece(classifier, 0), sequence_piece("A", 0), special_piece(separator, 0)],
            "pair": [
                special_piece(classifier, 0), sequence_piece("A", 0), special_piece(separator, 0),
                sequence_piece("B", 1), special_piece(separator, 1),
            ],
            "special_tokens": {
                classifier: template_token(classifier, id(classifier)?),
                separator: template_token(separator, id(separator)?),
            },
        },
        "decoder": metaspace,
        "model": {"type": "Unigram", "unk_id": id(unknown)?, "vocab": vocabulary, "byte_fallback": false},
    });
    build(&tokenizer, "build BigBird's tokenizer from spiece.model")
}

fn tekken(source: &Source) -> Result<Tokenizer> {
    let file: Value = source.json("tekken.json")?;
    let invalid = |what: &str| Error::unsupported(format!("a tekken.json {what}"));
    let config = &file["config"];
    let pattern = config["pattern"]
        .as_str()
        .ok_or_else(|| invalid("without a pattern"))?;
    let mut specials = file["special_tokens"]
        .as_array()
        .ok_or_else(|| invalid("without special_tokens"))?
        .iter()
        .map(|entry| Some((entry["rank"].as_u64()?, entry["token_str"].as_str()?)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| invalid("with a special token that has no rank or text"))?;
    specials.sort_unstable();
    if !specials
        .iter()
        .enumerate()
        .all(|(index, (rank, _))| usize::try_from(*rank).is_ok_and(|rank| rank == index))
    {
        return Err(invalid(
            "whose special tokens' ranks are not 0, 1, 2, and so on",
        ));
    }

    let special_count = config["default_num_special_tokens"]
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(specials.len());
    let special_tokens = specials
        .iter()
        .map(|(_, token)| (*token).to_owned())
        .chain((specials.len()..special_count).map(|id| format!("<SPECIAL_{id}>")))
        .collect::<Vec<_>>();
    let entries = file["vocab"]
        .as_array()
        .ok_or_else(|| invalid("without a vocab"))?;
    // The padded tail of the vocabulary past `default_vocab_size` is dropped, as `mistral_common` drops it.
    let kept = config["default_vocab_size"]
        .as_u64()
        .and_then(|size| usize::try_from(size).ok())
        .map_or(entries.len(), |size| {
            size.saturating_sub(special_count).min(entries.len())
        });
    let tokens = entries[..kept]
        .iter()
        .map(|entry| entry["token_bytes"].as_str().and_then(base64::decode))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| invalid("with a token that is not base64"))?;
    let ranks = tokens
        .iter()
        .enumerate()
        .map(|(rank, token)| (token.as_slice(), rank))
        .collect::<HashMap<_, _>>();
    let alphabet = byte_alphabet();
    let spell = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|&byte| alphabet[usize::from(byte)])
            .collect()
    };
    let mut vocabulary = tokens
        .iter()
        .enumerate()
        .map(|(rank, token)| (spell(token), json!(rank + special_count)))
        .collect::<Map<_, _>>();
    for (id, token) in special_tokens.iter().enumerate() {
        vocabulary.insert(token.clone(), json!(id));
    }

    // Each token's merges are the splits into two tokens, by the ranks of the left then the right piece; tokens come in rank order, as `MistralConverter` sorts them.
    let mut merges = Vec::new();
    for token in tokens.iter().filter(|token| token.len() > 1) {
        let mut splits = (1..token.len())
            .filter_map(|index| {
                let (left, right) = token.split_at(index);
                Some((*ranks.get(left)?, *ranks.get(right)?, left, right))
            })
            .collect::<Vec<_>>();
        splits.sort_unstable_by_key(|&(left, right, ..)| (left, right));
        merges.extend(
            splits
                .into_iter()
                .map(|(.., left, right)| vec![spell(left), spell(right)]),
        );
    }

    let added = special_tokens
        .iter()
        .enumerate()
        .map(|(id, token)| added_token(id, token, false))
        .collect::<Vec<_>>();
    let mut model = bpe_model(None, "", &vocabulary, &merges);
    model["ignore_merges"] = json!(true);
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            ],
        },
        "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": model,
    });
    build(&tokenizer, "build Mistral's tokenizer from tekken.json")
}

/// Returns the characters GPT-2's byte-level encoding spells each byte with, by byte (`bytes_to_unicode`).
pub(crate) fn byte_alphabet() -> Vec<char> {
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

/// Returns the id `vocabulary`, read from `file`, gives `token`, or an error naming `file` if it has none.
fn vocabulary_id(vocabulary: &Map<String, Value>, file: &str, token: &str) -> Result<usize> {
    vocabulary
        .get(token)
        .and_then(Value::as_u64)
        .and_then(|id| usize::try_from(id).ok())
        .ok_or_else(|| Error::unsupported(format!("a {file} without {token}")))
}

/// Returns the special token `token` as `tokenizer.json` lists an added token.
fn added_token(id: usize, token: &str, lstrip: bool) -> Value {
    json!({
        "id": id, "content": token, "single_word": false,
        "lstrip": lstrip, "rstrip": false, "normalized": false, "special": true,
    })
}

fn special_piece(id: &str, type_id: u32) -> Value {
    json!({"SpecialToken": {"id": id, "type_id": type_id}})
}

fn sequence_piece(id: &str, type_id: u32) -> Value {
    json!({"Sequence": {"id": id, "type_id": type_id}})
}

fn template_token(token: &str, id: usize) -> Value {
    json!({"id": token, "ids": [id], "tokens": [token]})
}

fn bpe_model(
    unknown: Option<&str>,
    end_of_word_suffix: &str,
    vocabulary: &Map<String, Value>,
    merges: &[Vec<String>],
) -> Value {
    json!({
        "type": "BPE",
        "dropout": null,
        "unk_token": unknown,
        "continuing_subword_prefix": "",
        "end_of_word_suffix": end_of_word_suffix,
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
        "vocab": vocabulary,
        "merges": merges,
    })
}

/// A byte-level BPE snapshot's vocabulary and its merges' pairs.
type BpeVocabulary = (Map<String, Value>, Vec<Vec<String>>);

/// Reads a byte-level BPE snapshot's `vocab.json`, and the merges of its `merges.txt`, whose first line may name the format's version.
fn bpe_files(source: &Source) -> Result<BpeVocabulary> {
    let vocabulary = source
        .optional_json("vocab.json")?
        .ok_or_else(|| Error::unsupported("a BPE snapshot without vocab.json"))?;
    let path = source.directory().join("merges.txt");
    let text = fs::read_to_string(&path).map_err(Error::io(&path))?;
    let merges = text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(|line| line.split(' ').map(str::to_owned).collect())
        .collect();
    Ok((vocabulary, merges))
}
