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
