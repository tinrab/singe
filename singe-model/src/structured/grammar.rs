use std::{
    collections::HashMap,
    error::Error as StdError,
    fmt::{self, Debug, Formatter},
    sync::{Arc, Mutex, PoisonError},
};

use llguidance::{
    Matcher, ParserFactory,
    api::{ParserLimits, TopLevelGrammar},
    token_bytes_from_tokenizer_json,
    toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv},
};
use serde_json::{Value, json};
use singe::generation::{Constraint, ConstraintSource};

use crate::{
    error::{Error, Result},
    processor::text::TextTokenizer,
    structured::reasoning::{Reasoning, ReasoningGate},
};

const CACHED_GRAMMARS: usize = 256;

pub struct GrammarCompiler {
    factory: ParserFactory,
    environment: TokEnv,
    vocabulary: usize,
    eos: Arc<[TokenId]>,
    compiled: Mutex<HashMap<String, Grammar>>,
}

#[derive(Clone)]
pub struct Grammar {
    start: Arc<Mutex<Matcher>>,
    environment: TokEnv,
    vocabulary: usize,
    eos: Arc<[TokenId]>,
}

struct TokenizerBytes {
    tokenizer: TextTokenizer,
    trie: TokTrie,
}

impl GrammarCompiler {
    pub fn create(tokenizer: &TextTokenizer, stop_tokens: &[i64]) -> Result<Self> {
        let json = tokenizer.to_json()?;
        let decoder = &json["decoder"];
        let byte_level = decoder["type"] == "ByteLevel"
            || decoder["decoders"].as_array().is_some_and(|decoders| {
                decoders.iter().any(|decoder| {
                    matches!(decoder["type"].as_str(), Some("ByteLevel" | "ByteFallback"))
                })
            });
        if !byte_level {
            return Err(Error::unsupported(
                "structured output for a tokenizer that does not decode to bytes",
            ));
        }

        let mut words = token_bytes_from_tokenizer_json(&json).map_err(grammar_error)?;
        for token in json["added_tokens"].as_array().into_iter().flatten() {
            let (Some(id), Some(content)) = (token["id"].as_u64(), token["content"].as_str())
            else {
                continue;
            };
            let Some(word) = usize::try_from(id).ok().and_then(|id| words.get_mut(id)) else {
                continue;
            };
            if is_markup(content) && word.first() != Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                word.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            }
        }

        for (id, word) in words.iter_mut().enumerate() {
            if word.is_empty() {
                word.push(TokTrie::SPECIAL_TOKEN_MARKER);
                word.extend_from_slice(format!("<[unused {id}]>").as_bytes());
            }
        }

        let vocabulary = words.len();
        let eos = stop_tokens
            .iter()
            .filter_map(|&token| TokenId::try_from(token).ok())
            .filter(|&token| usize::try_from(token).is_ok_and(|token| token < vocabulary))
            .collect::<Vec<_>>();
        let &first = eos.first().ok_or_else(|| {
            Error::unsupported("structured output for a model without stop tokens")
        })?;
        let size =
            u32::try_from(vocabulary).map_err(|_| Error::invalid("a vocabulary past u32"))?;
        let trie = TokTrie::from(&TokRxInfo::new(size, first), &words).with_eos_tokens(&eos);
        let environment: TokEnv = Arc::new(TokenizerBytes {
            tokenizer: tokenizer.clone(),
            trie,
        });
        let mut factory = ParserFactory::new_simple(&environment).map_err(grammar_error)?;
        factory.quiet();
        *factory.limits_mut() = ParserLimits {
            max_grammar_size: 1 << 17,
            max_lexer_states: 1 << 15,
            verbose_errors: false,
            ..ParserLimits::default()
        };
        Ok(Self {
            factory,
            environment,
            vocabulary,
            eos: eos.into(),
            compiled: Mutex::new(HashMap::new()),
        })
    }

    pub fn compile(&self, lark: &str) -> Result<Grammar> {
        if let Some(grammar) = self
            .compiled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(lark)
        {
            return Ok(grammar.clone());
        }

        let matcher = Matcher::new(
            self.factory
                .create_parser(TopLevelGrammar::from_lark(lark.to_owned())),
        );
        if let Some(error) = matcher.get_error() {
            let error = error.lines().next().unwrap_or_default();
            return Err(Error::invalid(format!(
                "a grammar that does not compile: {error}"
            )));
        }

        let grammar = Grammar {
            start: Arc::new(Mutex::new(matcher)),
            environment: Arc::clone(&self.environment),
            vocabulary: self.vocabulary,
            eos: Arc::clone(&self.eos),
        };
        let mut compiled = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        if compiled.len() >= CACHED_GRAMMARS {
            compiled.clear();
        }

        compiled.insert(lark.to_owned(), grammar.clone());
        drop(compiled);
        Ok(grammar)
    }

    #[must_use]
    pub fn reasoning_constraint(&self, reasoning: Reasoning) -> ConstraintSource {
        let environment = Arc::clone(&self.environment);
        ConstraintSource::new(move || {
            Ok(Box::new(ReasoningConstraint {
                gate: ReasoningGate::new(reasoning, Arc::clone(&environment)),
            }))
        })
    }
}

impl Grammar {
    #[must_use]
    pub fn constraint(&self, reasoning: Option<Reasoning>) -> ConstraintSource {
        let grammar = self.clone();
        ConstraintSource::new(move || {
            let matcher = grammar
                .start
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .deep_clone();
            Ok(Box::new(GrammarConstraint {
                matcher,
                gate: reasoning.map(|reasoning| {
                    ReasoningGate::new(reasoning, Arc::clone(&grammar.environment))
                }),
                vocabulary: grammar.vocabulary,
                eos: Arc::clone(&grammar.eos),
            }))
        })
    }
}

struct GrammarConstraint {
    matcher: Matcher,
    gate: Option<ReasoningGate>,
    vocabulary: usize,
    eos: Arc<[TokenId]>,
}

struct ReasoningConstraint {
    gate: ReasoningGate,
}

impl Constraint for GrammarConstraint {
    fn allowed(&mut self, stop_tokens: &[i64], allowed: &mut [u32]) -> singe::Result<bool> {
        if let Some(gate) = self.gate.as_ref().filter(|gate| gate.is_spent()) {
            set(allowed, gate.markers().end, true);
            return Ok(true);
        }

        if self.gate.as_ref().is_some_and(ReasoningGate::is_inside) {
            for token in 0..self.vocabulary.min(allowed.len() * 32) {
                allowed[token / 32] |= 1 << (token % 32);
            }

            for &token in stop_tokens {
                set(allowed, token, false);
            }
            return Ok(true);
        }

        if let Some(error) = self.matcher.get_error() {
            return Err(singe::Error::constraint(error));
        }

        if self.matcher.is_stopped() {
            for &token in stop_tokens {
                set(allowed, token, true);
            }
            return Ok(true);
        }

        let mask = self.matcher.compute_mask().map_err(constraint_error)?;
        for (word, &bits) in allowed.iter_mut().zip(mask.as_slice()) {
            *word = bits;
        }

        for &token in self.eos.iter() {
            set(allowed, i64::from(token), false);
        }

        if self.matcher.is_accepting().map_err(constraint_error)? {
            for &token in stop_tokens {
                set(allowed, token, true);
            }
        }

        if let Some(gate) = self.gate.as_ref().filter(|gate| gate.is_before()) {
            set(allowed, gate.markers().start, true);
        }
        Ok(true)
    }

    fn accept(&mut self, token: i64) -> singe::Result<()> {
        if self.gate.as_mut().is_some_and(|gate| gate.accept(token)) {
            return Ok(());
        }

        let token = TokenId::try_from(token).map_err(|_| {
            singe::Error::constraint(format!("token {token} is outside the vocabulary"))
        })?;
        self.matcher.consume_token(token).map_err(constraint_error)
    }
}

impl Constraint for ReasoningConstraint {
    fn allowed(&mut self, _stop_tokens: &[i64], allowed: &mut [u32]) -> singe::Result<bool> {
        if !self.gate.is_spent() {
            return Ok(false);
        }

        set(allowed, self.gate.markers().end, true);
        Ok(true)
    }

    fn accept(&mut self, token: i64) -> singe::Result<()> {
        self.gate.accept(token);
        Ok(())
    }
}

impl TokenizerEnv for TokenizerBytes {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.tokenizer
                .encode(text, false)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|token| TokenId::try_from(token).ok())
                .collect()
        })
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

impl Debug for GrammarCompiler {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrammarCompiler")
            .field("vocabulary", &self.vocabulary)
            .finish_non_exhaustive()
    }
}

impl Debug for Grammar {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grammar").finish_non_exhaustive()
    }
}

#[must_use]
pub fn json_schema(schema: &Value) -> Value {
    with_style(
        schema,
        json!({
            "whitespace_flexible": false,
            "item_separator": ", ",
            "key_separator": ": ",
        }),
    )
}

#[must_use]
pub fn json_grammar(schema: &Value) -> String {
    let schema = with_style(
        schema,
        json!({
            "whitespace_pattern": "[\\x20\\x0A\\x0D\\x09]{1,64}",
        }),
    );
    format!("start: %json {schema}\n")
}

#[must_use]
pub fn regex_grammar(regex: &str) -> String {
    format!("start: /{}/\n", regex.replace('/', "\\/"))
}

pub fn choice_grammar(choices: &[String]) -> Result<String> {
    let alternatives = choices
        .iter()
        .map(|choice| lark_string(choice))
        .collect::<Result<Vec<_>>>()?
        .join(" | ");
    Ok(format!("start: {alternatives}\n"))
}

pub(crate) fn lark_string(text: &str) -> Result<String> {
    serde_json::to_string(text).map_err(Error::json_value("write a grammar string"))
}

fn with_style(schema: &Value, style: Value) -> Value {
    let mut schema = match schema {
        Value::Object(fields) => fields.clone(),
        Value::Bool(true) | Value::Null => serde_json::Map::new(),
        other => return other.clone(),
    };
    schema.insert("x-guidance".to_owned(), style);
    Value::Object(schema)
}

pub(crate) fn is_markup(content: &str) -> bool {
    content.len() > 2
        && ((content.starts_with('<') && content.ends_with('>'))
            || (content.starts_with('[') && content.ends_with(']')))
}

fn set(allowed: &mut [u32], token: i64, value: bool) {
    let Some(token) = usize::try_from(token).ok() else {
        return;
    };
    if let Some(word) = allowed.get_mut(token / 32) {
        if value {
            *word |= 1 << (token % 32);
        } else {
            *word &= !(1 << (token % 32));
        }
    }
}

fn grammar_error(error: impl Into<Box<dyn StdError>>) -> Error {
    Error::Grammar(error.into().to_string())
}

fn constraint_error(error: impl Into<Box<dyn StdError>>) -> singe::Error {
    singe::Error::constraint(error.into().to_string())
}
