# singe-server

<div align="center">
🚨🚨🚧 WORK IN PROGRESS 🚧🚨🚨
</div>
<br/>

<!-- [![Rust](https://github.com/tinrab/singe/workflows/Rust/badge.svg)](https://github.com/tinrab/singe/actions) -->

[![Latest version](https://img.shields.io/crates/v/singe-server.svg)](https://crates.io/crates/singe-server)
[![Documentation](https://docs.rs/singe-server/badge.svg)](https://docs.rs/singe-server)
![License](https://img.shields.io/crates/l/singe-server.svg)

An HTTP server for [`singe-model`](../singe-model) models, with OpenAI-compatible endpoints.
To run a server without writing code, use `singe serve` from [`singe-cli`](../singe-cli).

## Endpoints

| Endpoint                        | Tasks                                                                                     |
| ------------------------------- | ----------------------------------------------------------------------------------------- |
| `POST /v1/chat/completions`     | `text-generation`, `image-text-to-text`, `video-text-to-text`, `audio-text-to-text`       |
| `POST /v1/completions`          | `text-generation`                                                                         |
| `POST /tokenize`, `/detokenize` | `text-generation`                                                                         |
| `POST /v1/embeddings`           | `sentence-similarity`, `zero-shot-image-classification`, `zero-shot-audio-classification` |
| `POST /v1/rerank`               | `text-ranking`                                                                            |
| `POST /v1/audio/transcriptions` | `automatic-speech-recognition`                                                            |
| `POST /v1/audio/speech`         | `text-to-audio`                                                                           |
| `POST /v1/images/generations`   | `text-to-image`                                                                           |
| `POST /v1/images/edits`         | `image-text-to-image`                                                                     |
| `GET /v1/realtime/{model}`      | `text-generation`, `automatic-speech-recognition`, `text-to-audio`                        |
| `POST /v1/tasks/{task}`         | Every task with a pipeline                                                                |
| `POST /v2/models/{model}/infer` | ONNX files and exported programs served without a task                                    |
| `GET /v1/models`, `/v1/tasks`   | Lists the served models and tasks                                                         |
| `GET /health`, `/version`       | Reports whether the models are ready, and the server's version                            |

The OpenAI endpoints also take vLLM's extensions, such as `chat_template_kwargs`, `top_k`, and `structured_outputs`.
`/v1/tasks/{task}` takes and returns what [transformers](https://github.com/huggingface/transformers)' `pipeline(task)` does, with media as `data:` URLs or base64.
[`singe-cli`](../singe-cli/README.md#serve) has example requests.

## Example

```rust,no_run
use singe_server::{
    config::{ModelConfig, ServerConfig},
    server,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = ServerConfig {
        models: vec![ModelConfig::new("Qwen/Qwen3-0.6B")],
        ..ServerConfig::default()
    };
    server::serve(config).await?;
    Ok(())
}
```

This serves Qwen3-0.6B on `127.0.0.1:8000` until SIGINT or SIGTERM.
Models are read from the local Hugging Face cache, so [download them](https://huggingface.co/docs/hub/en/models-downloading) first.

### Adding routes

`server::app` builds the same router without serving it, so it merges with routes of your own:

```rust,no_run
use axum::routing::get;
use singe_server::{
    config::{ModelConfig, ServerConfig},
    fetch::MediaFetcher,
    registry::Served,
    server,
};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = ServerConfig {
        models: vec![ModelConfig::new("Qwen/Qwen3-0.6B")],
        ..ServerConfig::default()
    };
    let models = config
        .models
        .iter()
        .map(server::load_model)
        .collect::<Result<Vec<_>, _>>()?;
    let served = Served::create(models, MediaFetcher::new(config.media.clone())?)?;
    let app = server::app(served, &config)?.route("/hello", get(|| async { "hello" }));
    axum::serve(TcpListener::bind("127.0.0.1:8000").await?, app).await?;
    Ok(())
}
```

## Configuration

`ServerConfig` is built in code or read from TOML with `ServerConfig::read`, the file `singe serve --config` takes.
Every field has a default.

```toml
port = 8000
api_keys = ["change-me"]

[media]
allowed_domains = ["example.com"]

[[models]]
name = "chat"
model = "Qwen/Qwen3-0.6B"
max_model_len = 8192
max_num_seqs = 8
gpu_memory_utilization = 0.5
device = "cuda:0,cuda:1"

[[models]]
name = "asr"
model = "nvidia/parakeet-tdt-0.6b-v3"
voice_activity = "onnx-community/silero-vad"
```

A text generator splits over the devices `device` lists, by tensors or experts where it can and by layers otherwise, or always by layers with `split = "layers"`.
`data_parallel_size` serves several copies of it, dividing the devices among them.
[`config.rs`](src/config.rs) documents every field.
Media URLs in requests may name any public `http` or `https` address unless `[media]` restricts them, and `file://` URLs only under `allowed_local_path`.

## Realtime connections

`GET /v1/realtime/{model}` opens a WebSocket.
Messages are JSON objects tagged by `type`, and audio is sent as binary frames of 16-bit little-endian mono PCM.

| Model              | Client sends                                            | Server sends                                                         |
| ------------------ | ------------------------------------------------------- | -------------------------------------------------------------------- |
| Text generator     | `generate` with chat `messages` or a `prompt`, `cancel` | `delta` messages with the text, then `done`                          |
| Speech recognizer  | audio frames, `configure`, `commit`, `clear`            | `speech_started`, `speech_stopped`, and a `transcript` for each turn |
| Speech synthesizer | `speak` with the `text`                                 | `audio_start`, the audio as binary frames, then `audio_end`          |

A recognizer's turns end at pauses when its model has a `voice_activity` detector, and otherwise at `commit`.
Browsers send their API key as the WebSocket subprotocol `singe-api-key.KEY`.
`api::realtime` defines the messages, and a `RealtimeRunner` serves connections for a model of your own.

## Examples

- [`custom`](examples/custom.rs) serves a model of your own on a `Worker`, through the task API with a `TaskRunner` and through a route of its own.
- [`voice`](examples/voice.rs) chains a speech recognizer, a chat model, and a speech synthesizer into a voice assistant on one realtime connection.

```sh
cargo run --release -p singe-server --example voice -- \
  nvidia/parakeet-tdt-0.6b-v3 Qwen/Qwen3-0.6B facebook/mms-tts-eng onnx-community/silero-vad
```

## Cargo features

The default feature, `full`, turns on every model, the CUDA backend, ONNX files, and video decoding.

| Feature     | What it turns on                                                   |
| ----------- | ------------------------------------------------------------------ |
| `models`    | Every model of `singe-model`                                       |
| `cuda_13_4` | The CUDA 13.4 backend                                              |
| `onnx`      | Serving ONNX files                                                 |
| `video`     | Decoding video files with FFmpeg                                   |
| `nvdec`     | Decoding video on the GPU with NVDEC, with `video` and `cuda_13_4` |
| `full`      | Every feature above                                                |

To serve fewer models, turn off the default features and turn on the ones you need in [`singe-model`](../singe-model/README.md#cargo-features).
