//! `POST /v1/chat/completions`: the request, its messages, and the response, whole or streamed in chunks.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::api::{Stop, Usage, completion::GenerationFields};

/// A chat completion request: a conversation the model's chat template renders into a prompt.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    /// The served model's name, as `/v1/models` lists it.
    pub model: String,
    /// The conversation, oldest message first; an empty list is refused with 400.
    pub messages: Vec<ChatMessage>,
    /// The most tokens to generate; it takes precedence over `max_tokens`, and without either the completion may fill the model's context.
    pub max_completion_tokens: Option<usize>,
    /// The sampling, stopping, and streaming fields text completions share.
    #[serde(flatten)]
    pub generation: GenerationFields,
    /// Whether to return each generated token's log probability.
    #[serde(default)]
    pub logprobs: bool,
    /// How many likeliest alternatives to return with each token's log probability, in [0, 20]; it needs `logprobs`.
    pub top_logprobs: Option<usize>,
    /// Tools the model may call, each `{"type": "function", "function": {"name", "description", "parameters"}}`, passed to the chat template as `tools`.
    pub tools: Option<Vec<Value>>,
    /// `"none"`, `"auto"`, `"required"`, or `{"type": "function", "function": {"name"}}`; `auto` when `tools` are given and `none` otherwise.
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub thinking_token_budget: Option<usize>,
    /// The output's format: `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}`, whose schema the output follows.
    pub response_format: Option<Value>,
    /// Arguments the chat template reads, such as Qwen3's `enable_thinking`.
    #[serde(default)]
    pub chat_template_kwargs: Map<String, Value>,
    /// Whether the rendered prompt ends with the template's opening of an assistant turn; defaults to `true`.
    pub add_generation_prompt: Option<bool>,
    /// The fields the server does not read, logged by name and otherwise ignored.
    #[serde(flatten)]
    pub unknown: Map<String, Value>,
}

/// One message of a conversation.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    /// `system`, `user`, `assistant`, or `tool`, or `developer`, which the template reads as `system`; other roles are refused with 400.
    pub role: String,
    /// The message's text; a missing content is empty text.
    pub content: Option<MessageContent>,
    /// A name for the message's author, or the tool a `tool` message comes from.
    pub name: Option<String>,
    /// Tool calls an assistant message made, whose `arguments` are a JSON object or a string holding one.
    pub tool_calls: Option<Vec<Value>>,
    /// The tool call a `tool` message answers.
    pub tool_call_id: Option<String>,
    #[serde(alias = "reasoning")]
    pub reasoning_content: Option<String>,
}

/// A message's content, as a string or as a list of parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// The whole content as one string.
    Text(String),
    /// Content parts, whose texts join with newlines.
    Parts(Vec<ContentPart>),
}

/// One part of a message's content, tagged by its `type`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// A `text` part.
    Text {
        /// The part's text.
        text: String,
    },
    /// An `image_url` part.
    /// Models that read images take it, and text-generation models refuse it with 400.
    ImageUrl {
        /// The image the part refers to.
        image_url: MediaUrl,
    },
    VideoUrl {
        video_url: MediaUrl,
    },
    AudioUrl {
        audio_url: MediaUrl,
    },
    /// An `input_audio` part.
    /// Models that read audio take it, and text-generation models refuse it with 400.
    InputAudio {
        /// The audio the part carries.
        input_audio: InputAudio,
    },
}

/// The medium of an `image_url`, `video_url`, or `audio_url` content part.
#[derive(Debug, Clone, Deserialize)]
pub struct MediaUrl {
    /// An `http(s)` or `file://` URL the server fetches under its media policy, or a `data:` URL holding the medium.
    pub url: String,
    /// OpenAI's level of detail to read an image at, such as `low` or `high`.
    pub detail: Option<String>,
}

/// The audio of an `input_audio` content part.
#[derive(Debug, Clone, Deserialize)]
pub struct InputAudio {
    /// The audio file's bytes, base64-encoded.
    pub data: String,
    /// The audio file's format, such as `wav` or `mp3`.
    pub format: String,
}

/// A whole chat completion, the response when the request does not stream.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletion {
    /// `chatcmpl-` followed by the request's `X-Request-Id`, or a new id without one.
    pub id: String,
    /// Always `chat.completion`.
    pub object: &'static str,
    /// When the response was created, in seconds since the Unix epoch.
    pub created: u64,
    /// The served model's name.
    pub model: String,
    /// The generated messages, one per choice `n` asks for.
    pub choices: Vec<ChatChoice>,
    /// The prompt's and the completion's token counts.
    pub usage: Usage,
}

/// One generated message of a [`ChatCompletion`].
#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    /// The choice's position in `choices`.
    pub index: usize,
    /// The generated message.
    pub message: AssistantMessage,
    /// Why generation ended: `stop` at a stop token or string, `length` at the token limit, `tool_calls` after calls the model chose to make.
    pub finish_reason: &'static str,
    /// The log probabilities of the message's tokens, its reasoning and reasoning markers included, when the request asks for them.
    pub logprobs: Option<ChatLogprobs>,
}

/// The log probabilities of a message's tokens; a stop token, which the message leaves out, is left out here too.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatLogprobs {
    /// Each token's log probability, in order.
    pub content: Vec<ChatTokenLogprob>,
}

/// One token's log probability, with its likeliest alternatives.
#[derive(Debug, Clone, Serialize)]
pub struct ChatTokenLogprob {
    /// The token's text.
    pub token: String,
    /// Its log probability under the model's distribution, before penalties, bias, and temperature.
    pub logprob: f32,
    /// The UTF-8 bytes of its text.
    pub bytes: Vec<u8>,
    /// The likeliest tokens, as many as `top_logprobs` asks.
    pub top_logprobs: Vec<TopLogprob>,
}

/// One of the likeliest tokens at a position.
#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    /// The token's text.
    pub token: String,
    /// Its log probability.
    pub logprob: f32,
    /// The UTF-8 bytes of its text.
    pub bytes: Vec<u8>,
}

/// The message a model generated.
#[derive(Debug, Clone, Serialize)]
pub struct AssistantMessage {
    /// Always `assistant`.
    pub role: &'static str,
    /// The generated text outside reasoning and tool calls, `null` when the model only called tools.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeltaToolCall {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: DeltaFunctionCall,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeltaFunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}

/// One server-sent event of a streamed chat completion.
/// Each choice's first chunk carries the role, later ones the text, then one the finish reason; choices interleave, and, when `stream_options.include_usage` is set, a last chunk carries the usage with no choices.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    /// The same id in every chunk of a response, as [`ChatCompletion::id`] forms it.
    pub id: String,
    /// Always `chat.completion.chunk`.
    pub object: &'static str,
    /// When the response was created, in seconds since the Unix epoch, the same in every chunk.
    pub created: u64,
    /// The served model's name.
    pub model: String,
    /// The chunk's changes to the message, empty in the usage chunk.
    pub choices: Vec<ChunkChoice>,
    /// The token counts, set only in the usage chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// One choice's change in a [`ChatCompletionChunk`].
#[derive(Debug, Clone, Serialize)]
pub struct ChunkChoice {
    /// The choice's position in a whole completion's `choices`.
    pub index: usize,
    /// What the chunk adds to the message.
    pub delta: Delta,
    /// Why generation ended, set only in the chunk that ends the choice; see [`ChatChoice::finish_reason`].
    pub finish_reason: Option<&'static str>,
    /// The log probabilities of the tokens the chunk adds, when the request asks for them.
    pub logprobs: Option<ChatLogprobs>,
}

/// The part of the message a chunk adds; fields a chunk does not change are left out.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Delta {
    /// `assistant` in the first chunk only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    /// Text to append to the message's content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}

impl ChatCompletionRequest {
    /// Returns the request's stop strings, empty when it gives none.
    #[must_use]
    pub fn stops(&self) -> Vec<String> {
        Stop::strings(self.generation.stop.as_ref())
    }
}
