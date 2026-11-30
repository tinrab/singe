# singe-cli

## Building with fewer models

The default build compiles every model.
To compile one model, turn off the default features and name the model's feature in `singe-model`:

```sh
cargo install singe-cli --no-default-features --features cuda_13_4,singe-model/model_qwen3
```

Add `video` to decode video files with FFmpeg, and `nvdec` to decode them on the GPU.
