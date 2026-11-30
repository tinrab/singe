use llguidance::toktrie::{TokEnv, TokTrie, TokenId};

use crate::{
    error::Result,
    processor::{chat::ChatTemplate, text::TextTokenizer},
};

const START: &str = "<think>";
const END: &str = "</think>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningMarkers {
    pub start: i64,
    pub end: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningStart {
    Inside,
    Closed,
    Before,
}

impl ReasoningMarkers {
    pub fn find(template: &ChatTemplate, tokenizer: &TextTokenizer) -> Option<Self> {
        if !(template.source().contains(START) && template.source().contains(END)) {
            return None;
        }

        Some(Self {
            start: tokenizer.token_id(START).ok()?,
            end: tokenizer.token_id(END).ok()?,
        })
    }

    pub fn start_of(&self, prompt: &[i64], tokenizer: &TextTokenizer) -> Result<ReasoningStart> {
        let Some(last) = prompt
            .iter()
            .rposition(|&token| token == self.start || token == self.end)
        else {
            return Ok(ReasoningStart::Before);
        };
        if !tokenizer
            .decode(&prompt[last + 1..], false)?
            .trim()
            .is_empty()
        {
            return Ok(ReasoningStart::Before);
        }

        Ok(if prompt[last] == self.start {
            ReasoningStart::Inside
        } else {
            ReasoningStart::Closed
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reasoning {
    pub markers: ReasoningMarkers,
    pub start: ReasoningStart,
    pub budget: Option<usize>,
}

pub(crate) struct ReasoningGate {
    markers: ReasoningMarkers,
    phase: ReasoningStart,
    budget: Option<usize>,
    spent: usize,
    unfinished: u32,
    environment: TokEnv,
}

impl ReasoningGate {
    pub(crate) fn new(reasoning: Reasoning, environment: TokEnv) -> Self {
        Self {
            markers: reasoning.markers,
            phase: reasoning.start,
            budget: reasoning.budget,
            spent: 0,
            unfinished: 0,
            environment,
        }
    }

    pub(crate) fn is_inside(&self) -> bool {
        self.phase == ReasoningStart::Inside
    }

    pub(crate) fn is_before(&self) -> bool {
        self.phase == ReasoningStart::Before
    }

    pub(crate) const fn markers(&self) -> ReasoningMarkers {
        self.markers
    }

    pub(crate) fn is_spent(&self) -> bool {
        self.is_inside()
            && self.unfinished == 0
            && self.budget.is_some_and(|budget| self.spent >= budget)
    }

    pub(crate) fn accept(&mut self, token: i64) -> bool {
        match self.phase {
            ReasoningStart::Closed => false,
            ReasoningStart::Before if token == self.markers.start => {
                self.phase = ReasoningStart::Inside;
                true
            }
            ReasoningStart::Before => {
                self.phase = ReasoningStart::Closed;
                false
            }
            ReasoningStart::Inside if token == self.markers.end => {
                self.phase = ReasoningStart::Closed;
                true
            }
            ReasoningStart::Inside => {
                self.spent += 1;
                self.read(token);
                true
            }
        }
    }

    fn read(&mut self, token: i64) {
        let Ok(token) = TokenId::try_from(token) else {
            return;
        };
        let bytes = self.environment.tok_trie().token(token);
        if bytes.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
            self.unfinished = 0;
            return;
        }

        // A budget must not end reasoning inside a character that spans tokens.
        // A lead byte with N leading ones starts a character of N bytes, and each continuation byte finishes one of them.
        for byte in bytes {
            self.unfinished = match byte.leading_ones() {
                0 => 0,
                1 => self.unfinished.saturating_sub(1),
                lead => lead - 1,
            };
        }
    }
}
