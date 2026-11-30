//! `POST /v1/embeddings`: texts, token ids, images, videos, and audio through a model's embedder.
//! A sentence embedder gives its pooled vectors, and a dual encoder gives unit vectors from either tower.

use axum::{Json, extract::State};
use singe_model::{
    processor::{base64, video::Video},
    task::{
        Task,
        embedder::{self, EmbeddingInput as ModelInput},
    },
};

use crate::{
    api::{
        chat::{ChatMessage, ContentPart, MessageContent},
        embedding::{
            Embedding, EmbeddingInput, EmbeddingItem, EmbeddingList, EmbeddingRequest,
            EmbeddingUsage, EmbeddingVector, EncodingFormat,
        },
        warn_unknown,
    },
    error::{ApiError, ApiResult},
    fetch::FetchedPart,
    handler::ApiJson,
    registry::Served,
};

const ENDPOINT: &str = "/v1/embeddings";

const TASKS: &[Task] = &[
    Task::SentenceSimilarity,
    Task::ZeroShotImageClassification,
    Task::ZeroShotAudioClassification,
];

enum Item {
    Text(String),
    Tokens(Vec<i64>),
    Part(ContentPart),
}

enum Pending {
    Ready(ModelInput),
    Video(Vec<u8>),
}

/// Serves `POST /v1/embeddings`: embeds each input of `input`, or the one part of `messages`, as floats or as base64 of little-endian `f32` values.
/// The `dimensions` field truncates each vector and normalizes it again.
///
/// # Errors
///
/// Returns a 404 error for an unknown model, 422 for a model of another task, 503 while it loads, 429 when its queue is full, and 400 for an empty input, zero `dimensions`, a request with both or neither of `input` and `messages`, a message of several parts, or a kind of input the model does not embed.
/// Fetching and decoding media return their own errors.
pub async fn create(
    State(served): State<Served>,
    ApiJson(request): ApiJson<EmbeddingRequest>,
) -> ApiResult<Json<EmbeddingList>> {
    warn_unknown(ENDPOINT, &request.unknown);
    let model = served.get(&request.model)?;
    let worker = model.pipeline(TASKS, ENDPOINT)?;
    let items = match (request.input, request.messages) {
        (Some(input), None) => items(input),
        (None, Some(messages)) => vec![message_item(&messages)?],
        _ => {
            return Err(ApiError::invalid_field(
                "input",
                "a request with both or neither of `input` and `messages`",
            ));
        }
    };
    if items.is_empty() {
        return Err(ApiError::invalid_field("input", "an empty input"));
    }

    if request.dimensions == Some(0) {
        return Err(ApiError::invalid_field("dimensions", "zero dimensions"));
    }

    let mut prompt_tokens = 0;
    let mut pending = Vec::with_capacity(items.len());
    for item in items {
        let part = match item {
            Item::Text(text) => FetchedPart::Text(text),
            Item::Tokens(tokens) => {
                if tokens.is_empty() {
                    return Err(ApiError::invalid_field("input", "an empty input"));
                }

                prompt_tokens += tokens.len();
                pending.push(Pending::Ready(ModelInput::Tokens(tokens)));
                continue;
            }
            Item::Part(part) => served.media().part(&part).await?,
        };
        pending.push(match part {
            FetchedPart::Text(text) => {
                if text.is_empty() {
                    return Err(ApiError::invalid_field("input", "an empty input"));
                }

                if let Some(tokenizer) = &model.tokenizer {
                    prompt_tokens += tokenizer.encode(&text, true)?.len();
                }
                Pending::Ready(ModelInput::Text(text))
            }
            FetchedPart::Image(image) => Pending::Ready(ModelInput::Image(image)),
            FetchedPart::Audio(audio) => Pending::Ready(ModelInput::Audio(audio)),
            FetchedPart::Video(bytes) => Pending::Video(bytes),
        });
    }

    let decoder = served.media().video_decoder();
    let vectors = worker
        .call(move |pipeline| {
            let embedder = pipeline.embedder().ok_or_else(|| {
                ApiError::internal("a model of an embedding task without an embedder")
            })?;
            let frames = embedder.video_frames();
            let inputs = pending
                .into_iter()
                .map(|pending| match pending {
                    Pending::Ready(input) => Ok(input),
                    Pending::Video(bytes) => {
                        Video::decode(&bytes, frames, decoder, embedder.device())
                            .map(|(video, _)| ModelInput::Video(video))
                            .map_err(|error| ApiError::unsupported_media(error.to_string()))
                    }
                })
                .collect::<ApiResult<Vec<_>>>()?;
            Ok(embedder.embed(&inputs)?)
        })
        .await?;

    let format = request.encoding_format.unwrap_or_default();
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| {
            let vector = embedder::truncated(vector, request.dimensions);
            let embedding = match format {
                EncodingFormat::Float => EmbeddingVector::Float(vector),
                EncodingFormat::Base64 => {
                    let bytes = vector
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<_>>();
                    EmbeddingVector::Base64(base64::encode(&bytes))
                }
            };
            Embedding {
                object: "embedding",
                index,
                embedding,
            }
        })
        .collect();
    Ok(Json(EmbeddingList {
        object: "list",
        data,
        model: model.name.clone(),
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    }))
}

fn items(input: EmbeddingInput) -> Vec<Item> {
    match input {
        EmbeddingInput::Text(text) => vec![Item::Text(text)],
        EmbeddingInput::Tokens(tokens) => vec![Item::Tokens(tokens)],
        EmbeddingInput::TokenLists(lists) => lists.into_iter().map(Item::Tokens).collect(),
        EmbeddingInput::Texts(texts) => texts.into_iter().map(Item::Text).collect(),
        EmbeddingInput::Part(part) => vec![Item::Part(part)],
        EmbeddingInput::Items(items) => items
            .into_iter()
            .map(|item| match item {
                EmbeddingItem::Text(text) => Item::Text(text),
                EmbeddingItem::Part(part) => Item::Part(part),
            })
            .collect(),
    }
}

fn message_item(messages: &[ChatMessage]) -> ApiResult<Item> {
    let [message] = messages else {
        return Err(ApiError::invalid_field(
            "messages",
            "other than one message, where an embedding takes one input",
        ));
    };
    if message.role != "user" {
        return Err(ApiError::invalid_field(
            "messages",
            format!("a message of role {}, rather than user", message.role),
        ));
    }

    match &message.content {
        Some(MessageContent::Text(text)) => Ok(Item::Text(text.clone())),
        Some(MessageContent::Parts(parts)) => match parts.as_slice() {
            [part] => Ok(Item::Part(part.clone())),
            _ => Err(ApiError::invalid_field(
                "messages",
                "a message of other than one part, where each input embeds alone",
            )),
        },
        None => Err(ApiError::invalid_field("messages", "an empty input")),
    }
}
