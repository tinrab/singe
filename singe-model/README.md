# singe-model

## Features

The default feature, `full`, turns on every model and every optional dependency.

| Feature             | What it turns on                                                            |
| ------------------- | --------------------------------------------------------------------------- |
| `model_<module>`    | One model, such as `model_qwen3` or `model_whisper`, and the models it uses |
| `models_<category>` | Every model of one category, such as `models_text` or `models_audio`        |
| `models`            | Every model                                                                 |
| `cuda_13_4`         | The CUDA 13.4 backend                                                       |
| `onnx`              | Reading and writing ONNX files                                              |
| `video`             | Decoding video files with FFmpeg                                            |
| `nvdec`             | Decoding video on the GPU with NVDEC, with `video` and `cuda_13_4`          |
| `full`              | Every feature above                                                         |

A program that serves one model can compile that model alone:

```toml
singe-model = { version = "*", default-features = false, features = [
    "cuda_13_4",
    "model_qwen3",
] }
```

A snapshot of a model the build leaves out fails to load with an error naming its model kind.
A task whose pipeline loads a model's components itself refuses to load without that model's feature.
Without `video`, decoding a video file returns an error.
