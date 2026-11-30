use std::sync::Arc;

use axum::{
    Json,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde_json::{Map, Value};
use singe::{Device, Error as SingeError};
use singe_model::{
    BatchOptions, TokenSink,
    processor::{
        audio::Audio,
        chat::{Content, Message, Part},
        image::Image,
        video::Video,
    },
    task::{
        AnyPipeline, Task,
        multimodal::{
            audio_text_to_text::AudioTextToTextPipeline,
            image_text_to_text::{ImageTextToTextPipeline, Media},
            video_text_to_text::VideoTextToTextPipeline,
        },
    },
};
use tokio::{sync::mpsc, task::JoinHandle};

use crate::{
    api::{
        Usage,
        chat::{
            AssistantMessage, ChatChoice, ChatCompletion, ChatCompletionChunk,
            ChatCompletionRequest, ChatMessage, ChunkChoice, Delta, MessageContent,
        },
        now,
    },
    error::{ApiError, ApiResult},
    fetch::{FetchedPart, MediaFetcher},
    generation::format,
    handler::{blocking, request_id, stream::stream},
    registry::{Served, ServedModel},
};

const ENDPOINT: &str = "/v1/chat/completions";

const TASKS: &[Task] = &[
    Task::ImageTextToText,
    Task::VideoTextToText,
    Task::AudioTextToText,
];

const DEFAULT_MAX_TOKENS: usize = 512;

const CLIP_FRAMES: usize = 32;

enum Decoded {
    Images(Vec<Image>),
    Clip(Video, f64),
    Audio(Audio, String),
}

struct Reply {
    tokens: Vec<i64>,
    limit: usize,
}

impl Reply {
    fn finish_reason(&self) -> &'static str {
        if self.tokens.len() >= self.limit {
            "length"
        } else {
            "stop"
        }
    }
}

pub async fn create(
    served: &Served,
    model: Arc<ServedModel>,
    headers: &HeaderMap,
    request: ChatCompletionRequest,
) -> ApiResult<Response> {
    model.pipeline(TASKS, ENDPOINT)?;
    let task = Task::from_id(&model.task)?;
    check_supported(&request)?;
    let tokenizer = model
        .tokenizer
        .clone()
        .ok_or_else(|| ApiError::internal("a media chat model without a tokenizer"))?;
    let fields = &request.generation;
    let limit = request
        .max_completion_tokens
        .or(fields.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if limit == 0 {
        return Err(ApiError::invalid_field(
            "max_tokens",
            "a limit of zero tokens",
        ));
    }

    let (conversation, decoded) =
        conversation(served.media(), &request.messages, task, model.device).await?;
    let mut options = BatchOptions::new(limit, true);
    options.generation.sampling = format::sampling_options(
        fields.temperature.unwrap_or(0.0),
        fields.top_p.unwrap_or(1.0),
        fields.top_k,
        fields.min_p.unwrap_or(0.0),
    )?;
    options.generation.stop_tokens = fields
        .stop_token_ids
        .iter()
        .copied()
        .filter(|&token| token >= 0)
        .collect();
    let (sender, mut receiver) = mpsc::unbounded_channel();
    options.sink = Some(TokenSink::new(move |token| {
        sender
            .send(token)
            .map_err(|_| SingeError::invalid_argument("a reply whose reader left"))
    }));
    let arguments = request.chat_template_kwargs.clone();
    let running = Arc::clone(&model);
    let generation = tokio::spawn(async move {
        running
            .pipeline(TASKS, ENDPOINT)?
            .call(move |pipeline| {
                respond(&**pipeline, &conversation, decoded, &arguments, &options)
            })
            .await
    });

    let skip_special_tokens = fields.skip_special_tokens.unwrap_or(true);
    let id = format!("chatcmpl-{}", request_id(headers));
    let created = now();
    if !fields.stream {
        let mut tokens = Vec::new();
        while let Some(token) = receiver.recv().await {
            tokens.push(token);
        }

        finished(generation).await?;
        let reply = Reply { tokens, limit };
        let content = tokenizer.decode(&reply.tokens, skip_special_tokens)?;
        return Ok(Json(ChatCompletion {
            id,
            object: "chat.completion",
            created,
            model: model.name.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant",
                    content: Some(content),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                },
                finish_reason: reply.finish_reason(),
                logprobs: None,
            }],
            usage: Usage::new(0, 0, reply.tokens.len()),
        })
        .into_response());
    }

    let include_usage = fields.include_usage();
    let name = model.name.clone();
    Ok(stream(move |events| async move {
        let chunk = |delta: Delta, finish_reason: Option<&'static str>| ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: name.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
                logprobs: None,
            }],
            usage: None,
        };
        let first = Delta {
            role: Some("assistant"),
            content: Some(String::new()),
            ..Delta::default()
        };
        if !events.json(&chunk(first, None)).await {
            return;
        }

        let streamed: ApiResult<Reply> = async {
            let mut text = tokenizer.stream(skip_special_tokens);
            let mut tokens = Vec::new();
            while let Some(token) = receiver.recv().await {
                tokens.push(token);
                if let Some(piece) = text.push(token)? {
                    let delta = Delta {
                        content: Some(piece),
                        ..Delta::default()
                    };
                    if !events.json(&chunk(delta, None)).await {
                        return Err(ApiError::invalid("a stream whose reader left"));
                    }
                }
            }

            finished(generation).await?;
            Ok(Reply { tokens, limit })
        }
        .await;
        let reply = match streamed {
            Ok(reply) => reply,
            Err(error) => {
                events.error(&error).await;
                return;
            }
        };

        if !events
            .json(&chunk(Delta::default(), Some(reply.finish_reason())))
            .await
        {
            return;
        }

        let usage = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: name.clone(),
            choices: Vec::new(),
            usage: Some(Usage::new(0, 0, reply.tokens.len())),
        };
        if include_usage && !events.json(&usage).await {
            return;
        }

        events.done().await;
    }))
}

async fn finished(generation: JoinHandle<ApiResult<()>>) -> ApiResult<()> {
    generation
        .await
        .map_err(|_| ApiError::internal("the generation task failed"))?
}

fn respond(
    pipeline: &dyn AnyPipeline,
    messages: &[Message],
    decoded: Decoded,
    arguments: &Map<String, Value>,
    options: &BatchOptions,
) -> ApiResult<()> {
    match decoded {
        Decoded::Images(images) => {
            let pipeline = pipeline
                .downcast::<ImageTextToTextPipeline>()
                .ok_or_else(mismatched)?;
            pipeline.generate(messages, &Media::Images(images), arguments, options)?;
        }
        Decoded::Clip(video, fps) => {
            let pipeline = pipeline
                .downcast::<VideoTextToTextPipeline>()
                .ok_or_else(mismatched)?;
            let media = Media::Clip { video, fps };
            pipeline
                .inner()
                .generate(messages, &media, arguments, options)?;
        }
        Decoded::Audio(audio, instruction) => {
            let pipeline = pipeline
                .downcast::<AudioTextToTextPipeline>()
                .ok_or_else(mismatched)?;
            pipeline.respond(&audio, &instruction, options)?;
        }
    }
    Ok(())
}

fn mismatched() -> ApiError {
    ApiError::internal("a model whose pipeline is not its task's")
}

async fn conversation(
    fetcher: &MediaFetcher,
    messages: &[ChatMessage],
    task: Task,
    device: Device,
) -> ApiResult<(Vec<Message>, Decoded)> {
    if messages.is_empty() {
        return Err(ApiError::invalid_field(
            "messages",
            "a conversation without messages",
        ));
    }

    let mut converted = Vec::with_capacity(messages.len());
    let mut texts = Vec::new();
    let mut images = Vec::new();
    let mut clips = Vec::new();
    let mut audios = Vec::new();
    for message in messages {
        let role = match message.role.as_str() {
            "developer" => "system",
            role @ ("system" | "user" | "assistant") => role,
            other => {
                return Err(ApiError::invalid_field(
                    "messages",
                    format!("a message of role {other}, which media chat does not read"),
                ));
            }
        };
        let content = match &message.content {
            None => Content::Empty,
            Some(MessageContent::Text(text)) => {
                texts.push(text.clone());
                Content::Text(text.clone())
            }
            Some(MessageContent::Parts(parts)) => {
                let mut converted = Vec::with_capacity(parts.len());
                for part in parts {
                    converted.push(match fetcher.part(part).await? {
                        FetchedPart::Text(text) => {
                            texts.push(text.clone());
                            Part::Text { text }
                        }
                        FetchedPart::Image(image) => {
                            images.push(image);
                            Part::Image {
                                image: String::new(),
                            }
                        }
                        FetchedPart::Video(bytes) => {
                            let decoder = fetcher.video_decoder();
                            let (video, fps) = blocking(move || {
                                Video::decode(&bytes, CLIP_FRAMES, decoder, device)
                                    .map_err(|error| ApiError::unsupported_media(error.to_string()))
                            })
                            .await?;
                            clips.push((video, fps));
                            Part::Video {
                                video: Vec::new(),
                                fps,
                            }
                        }
                        FetchedPart::Audio(audio) => {
                            audios.push(audio);
                            Part::Audio {
                                audio: String::new(),
                            }
                        }
                    });
                }
                Content::Parts(converted)
            }
        };
        converted.push(Message::new(role, content));
    }

    let refused = |kind: &str| {
        Err(ApiError::invalid_field(
            "messages",
            format!("{kind}, which {} models do not read", task.id()),
        ))
    };
    let decoded = match task {
        Task::ImageTextToText => {
            if !clips.is_empty() {
                return refused("video parts");
            }

            if !audios.is_empty() {
                return refused("audio parts");
            }
            Decoded::Images(images)
        }
        Task::VideoTextToText => {
            if !images.is_empty() {
                return refused("image parts");
            }

            if !audios.is_empty() {
                return refused("audio parts");
            }

            let Ok([(video, fps)]) = <[_; 1]>::try_from(clips) else {
                return Err(ApiError::invalid_field(
                    "messages",
                    "a conversation of other than one clip",
                ));
            };
            Decoded::Clip(video, fps)
        }
        _ => {
            if !images.is_empty() {
                return refused("image parts");
            }

            if !clips.is_empty() {
                return refused("video parts");
            }

            let Ok([audio]) = <[_; 1]>::try_from(audios) else {
                return Err(ApiError::invalid_field(
                    "messages",
                    "a conversation of other than one audio clip",
                ));
            };
            Decoded::Audio(audio, texts.join("\n"))
        }
    };
    Ok((converted, decoded))
}

fn check_supported(request: &ChatCompletionRequest) -> ApiResult<()> {
    let fields = &request.generation;
    fields.check_supported()?;
    let refused = [
        (
            "tools",
            request
                .tools
                .as_ref()
                .is_some_and(|tools| !tools.is_empty()),
        ),
        ("tool_choice", request.tool_choice.is_some()),
        ("response_format", request.response_format.is_some()),
        ("logprobs", request.logprobs),
        ("top_logprobs", request.top_logprobs.is_some()),
        (
            "thinking_token_budget",
            request.thinking_token_budget.is_some(),
        ),
        (
            "add_generation_prompt",
            request.add_generation_prompt == Some(false),
        ),
        ("n", fields.choices() != 1),
        ("stop", fields.stop.is_some()),
        ("ignore_eos", fields.ignore_eos),
        ("seed", fields.seed.is_some()),
        ("presence_penalty", fields.presence_penalty.is_some()),
        ("frequency_penalty", fields.frequency_penalty.is_some()),
        ("repetition_penalty", fields.repetition_penalty.is_some()),
        ("logit_bias", fields.logit_bias.is_some()),
        ("min_tokens", fields.min_tokens.is_some()),
        ("structured_outputs", fields.structured_outputs.is_some()),
    ];
    match refused.iter().find(|(_, set)| *set) {
        Some((field, _)) => Err(ApiError::invalid_field(
            field,
            format!("`{field}`, which media chat models do not support"),
        )),
        None => Ok(()),
    }
}
