//! A task token, such as `<CAPTION>` or `<OD>`, stands for a fixed question, and answers keep the location tokens that boxes are written in.

pub mod answers;

use serde_json::Value;

use crate::{
    error::{Error, Result},
    source::Source,
};

/// The tokens of a task with no input of its own, and the question it stands for.
const TASKS: &[(&str, &str)] = &[
    ("<OCR>", "What is the text in the image?"),
    (
        "<OCR_WITH_REGION>",
        "What is the text in the image, with regions?",
    ),
    ("<CAPTION>", "What does the image describe?"),
    (
        "<DETAILED_CAPTION>",
        "Describe in detail what is shown in the image.",
    ),
    (
        "<MORE_DETAILED_CAPTION>",
        "Describe with a paragraph what is shown in the image.",
    ),
    (
        "<OD>",
        "Locate the objects with category name in the image.",
    ),
    (
        "<DENSE_REGION_CAPTION>",
        "Locate the objects in the image, with their descriptions.",
    ),
    (
        "<REGION_PROPOSAL>",
        "Locate the region proposals in the image.",
    ),
];

/// The tokens of a task that reads the rest of the prompt, and the question it goes into.
const INPUT_TASKS: &[(&str, &str)] = &[
    (
        "<CAPTION_TO_PHRASE_GROUNDING>",
        "Locate the phrases in the caption: {input}",
    ),
    (
        "<REFERRING_EXPRESSION_SEGMENTATION>",
        "Locate {input} in the image with mask",
    ),
    (
        "<REGION_TO_SEGMENTATION>",
        "What is the polygon mask of region {input}",
    ),
    (
        "<OPEN_VOCABULARY_DETECTION>",
        "Locate {input} in the image.",
    ),
    ("<REGION_TO_CATEGORY>", "What is the region {input}?"),
    (
        "<REGION_TO_DESCRIPTION>",
        "What does the region {input} describe?",
    ),
    ("<REGION_TO_OCR>", "What text is in the region {input}?"),
];

/// Florence-2's prompts, as `Florence2Processor` builds them: the image's placeholders, then the question a task token stands for, or the text itself, between the tokenizer's start and end tokens.
#[derive(Debug, Clone)]
pub struct Florence2Prompts {
    image_rows: usize,
    /// The phrases phrase grounding never reports, from the processor's config.
    banned_phrases: Vec<String>,
}

impl Florence2Prompts {
    /// Returns the prompts of a snapshot whose processor is `Florence2Processor`, or `None` for another.
    pub fn load(source: &Source) -> Result<Option<Self>> {
        let processor: Value = source
            .optional_json("preprocessor_config.json")?
            .unwrap_or_default();
        if processor["processor_class"].as_str() != Some("Florence2Processor") {
            return Ok(None);
        }

        let rows = processor["image_seq_length"]
            .as_u64()
            .and_then(|rows| usize::try_from(rows).ok())
            .ok_or_else(|| {
                Error::unsupported("a Florence-2 processor without `image_seq_length`")
            })?;
        let banned_phrases = source
            .optional_json::<Value>("processor_config.json")?
            .and_then(|processor| {
                processor["post_processor_config"]["phrase_grounding"]["banned_grounding_tokens"]
                    .as_array()
                    .map(|phrases| {
                        phrases
                            .iter()
                            .filter_map(|phrase| phrase.as_str().map(str::to_owned))
                            .collect()
                    })
            })
            .unwrap_or_default();
        Ok(Some(Self {
            image_rows: rows,
            banned_phrases,
        }))
    }

    /// Returns the text to tokenize, without the tokenizer's own special tokens, for `prompt`, a task token or a question.
    pub fn text(&self, prompt: &str) -> Result<String> {
        let question = match TASKS.iter().find(|&&(task, _)| prompt.contains(task)) {
            Some(&(task, _)) if prompt != task => {
                return Err(Error::invalid(format!(
                    "the task token {task} with other text"
                )));
            }
            Some(&(_, asked)) => asked.to_owned(),
            None => prompt.to_owned(),
        };
        let question = match INPUT_TASKS
            .iter()
            .find(|&&(task, _)| question.contains(task))
        {
            Some(&(task, asked)) => asked.replace("{input}", question.replace(task, "").trim()),
            None => question,
        };
        Ok(format!(
            "{}<s>{question}</s>",
            "<image>".repeat(self.image_rows)
        ))
    }

    /// Returns the answer to `prompt` parsed for its task, on an image of `width × height`, or `None` when its task's answer is text.
    #[must_use]
    pub fn parsed(
        &self,
        prompt: &str,
        answer: &str,
        size: (u32, u32),
    ) -> Option<answers::ParsedAnswer> {
        let task = TASKS
            .iter()
            .map(|&(task, _)| task)
            .chain(INPUT_TASKS.iter().map(|&(task, _)| task))
            .find(|task| prompt.starts_with(task))?;
        answers::parsed(task, answer, size, &self.banned_phrases)
    }

    /// Returns a generated answer, decoded with its special tokens, without the start, end, and padding tokens and the space around it, as `post_process_generation` cleans it before parsing.
    #[must_use]
    pub fn answer(text: &str) -> String {
        text.replace("<s>", "")
            .replace("</s>", "")
            .replace("<pad>", "")
            .trim()
            .to_owned()
    }
}
