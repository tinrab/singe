# singe-cli

<div align="center">
🚨🚨🚧 WORK IN PROGRESS 🚧🚨🚨
</div>
<br/>

<!-- [![Rust](https://github.com/tinrab/singe/workflows/Rust/badge.svg)](https://github.com/tinrab/singe/actions) -->

[![Latest version](https://img.shields.io/crates/v/singe-cli.svg)](https://crates.io/crates/singe-cli)
![License](https://img.shields.io/crates/l/singe-cli.svg)

The command-line tool of [Singe](../singe), a machine learning framework that sets tensors ablaze.

| Command           | Description                                                                  |
| ----------------- | ---------------------------------------------------------------------------- |
| `singe serve`     | Serve models over HTTP with OpenAI-compatible endpoints                      |
| `singe embed`     | Compute embeddings of texts, images, videos, and audio files                 |
| `singe export`    | Export a model as a CUDA C++ program or an ONNX file                         |
| `singe inspect`   | Show a model's format, task, and endpoints without loading its weights       |
| `singe tasks`     | List every task and the endpoints that serve it                              |
| `singe flashpack` | Work with the [Flashpack](https://github.com/fal-ai/flashpack) format by FAL |
| `singe gguf`      | Convert models to GGUF files                                                 |

Run `singe <command> --help` to see a command's options.

## Install

```sh
cargo install --git https://github.com/tinrab/singe singe-cli
```

From a checkout of the repository, `cargo install --path singe-cli` does the same.

## Getting models

`singe` reads models from the local [Hugging Face cache](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache) and never downloads them.
[Download a model](https://huggingface.co/docs/hub/en/models-downloading) first, for example with the [`hf` command](https://huggingface.co/docs/huggingface_hub/en/guides/cli):

```sh
uvx hf download Qwen/Qwen3-0.6B
```

A model is named by its repository, as `Qwen/Qwen3-0.6B`, by `owner/name:QUANT` for one of a repository's GGUF files, as `Qwen/Qwen3-0.6B-GGUF:Q8_0`, or by a path to a model directory or a GGUF file.
`singe inspect Qwen/Qwen3-0.6B` says what a model would serve, without loading it.

## Serve

`singe serve` serves one or more models over HTTP, on `127.0.0.1:8000` by default.
Run `singe serve --help` to see available options.

### Serve a chat model

```sh
singe serve Qwen/Qwen3-0.6B
```

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Name three rivers in Europe."}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The endpoints follow OpenAI's API, so OpenAI clients work with the base URL `http://127.0.0.1:8000/v1`.

### Serve other models

Each model serves the endpoints of its task, which `singe inspect MODEL` shows, such as embeddings, transcriptions, and speech:

```sh
curl http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "sentence-transformers/all-MiniLM-L6-v2", "input": ["The cat sat on the mat.", "A dog barked."]}'

curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=openai/whisper-tiny -F file=@speech.wav

curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "facebook/mms-tts-eng", "input": "Hello from Singe."}' -o hello.wav
```

`POST /v1/tasks/<task>` runs any task, with the inputs and outputs of [transformers](https://github.com/huggingface/transformers)' `pipeline(task)`:

```sh
curl http://127.0.0.1:8000/v1/tasks/text-classification \
  -H 'Content-Type: application/json' \
  -d '{"inputs": ["I loved this film.", "The plot made no sense."]}'
```

`--task` serves a model for a task other than its default, and `singe tasks` lists them all.

### Serve several models

`NAME=MODEL` gives a model the name requests use:

```sh
singe serve chat=Qwen/Qwen3-0.6B embed=sentence-transformers/all-MiniLM-L6-v2
```

A chat model reserves up to 90% of GPU memory for its cache; lower `--gpu-memory-utilization` to fit other models beside it.

### Configuration file

To give each model its own options, list them in a TOML file:

```toml
port = 8000
api_keys = ["change-me"]

[[models]]
name = "chat"
model = "Qwen/Qwen3-0.6B"
gpu_memory_utilization = 0.5

[[models]]
name = "rerank"
model = "cross-encoder/ms-marco-MiniLM-L6-v2"
task = "text-ranking"
```

```sh
singe serve --config server.toml
```

[`singe-server`](../singe-server/README.md#configuration) lists every setting.

### Realtime

Chat models, speech recognizers, and speech synthesizers also stream over a WebSocket at `/v1/realtime/<model>`, whose messages [`singe-server`](../singe-server/README.md#realtime-connections) describes.

## Export

`singe export` writes a model as a standalone CUDA C++ program, or as an ONNX file.

A CUDA program can be autotuned.
Option `--tune` benchmarks its kernels and library calls on the local GPU and builds in the fastest.
The measurements are saved to `tuning.json`, which `--tune-records` reuses in later exports and in `singe serve`.

### CUDA C++

`--target cuda` writes the program's source, and `--weights` writes its weights beside it, to `model.weights`:

```sh
singe export --target cuda --model Qwen/Qwen3.5-0.8B --task text-generation --output qwen-cuda --weights --build --check
```

`--build` compiles the program with `nvcc`, and `--check` compares its outputs with Singe's.
A text generator's program comes with a runner, which takes the most tokens to generate and a prompt:

```sh
cd qwen-cuda && ./model_generate 64 "Name three rivers in Europe."
```

### ONNX

`--target onnx` writes a model as an ONNX file:

```sh
singe export --target onnx --model sentence-transformers/all-MiniLM-L6-v2 --output minilm-onnx
```

`singe serve --file` serves an ONNX file, with `--range` for the sizes its named dimensions take:

```sh
singe serve --file minilm-onnx/model.onnx --processor sentence-transformers/all-MiniLM-L6-v2 \
  --range batch_size=1..32 --range sequence_length=1..512
```

## Cargo features

The default feature, `full`, turns on every model, the CUDA backend, and video decoding.

| Feature     | What it turns on                                                   |
| ----------- | ------------------------------------------------------------------ |
| `models`    | Every model of `singe-model`                                       |
| `cuda_13_4` | The CUDA 13.4 backend                                              |
| `video`     | Decoding video files with FFmpeg                                   |
| `nvdec`     | Decoding video on the GPU with NVDEC, with `video` and `cuda_13_4` |
| `full`      | Every feature above                                                |
