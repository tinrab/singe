# singe-model

<div align="center">
🚨🚨🚧 WORK IN PROGRESS 🚧🚨🚨
</div>
<br/>

<!-- [![Rust](https://github.com/tinrab/singe/workflows/Rust/badge.svg)](https://github.com/tinrab/singe/actions) -->

[![Latest version](https://img.shields.io/crates/v/singe-model.svg)](https://crates.io/crates/singe-model)
[![Documentation](https://docs.rs/singe-model/badge.svg)](https://docs.rs/singe-model)
![License](https://img.shields.io/crates/l/singe-model.svg)

Models built on [Singe](../singe), with the processors and pipelines that run them.

## Models

| Category               | Models                                                                                                                                                                                                                              |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Text                   | BART, BERT, BigBird, BitNet, DeBERTa-v2, DeepSeek-V3, DistilBERT, ESM, Falcon-H1, Gemma 2, GPT-2, Granite 4.0 hybrid, Llama, Longformer, Mamba, Qwen3, Qwen3.5, RecurrentGemma, RoBERTa, T5, LongT5, Switch Transformers            |
| Audio                  | Audio Spectrogram Transformer, CLAP, CSM, DAC, EnCodec, FastSpeech2-Conformer, Mimi, MusicGen, Parakeet (CTC, RNN-T, TDT), Qwen3-ASR, Silero VAD, UnivNet, VITS, Voxtral, Wav2Vec2, Whisper                                         |
| Vision                 | ConvNeXt, ConvNeXt V2, DETR, Deformable DETR, Depth Anything, DINOv2, EfficientLoFTR, EfficientNet, LightGlue, Mask2Former, MobileNetV2, RT-DETR, SAM, SAM 2, SAM 3, SegFormer, SuperGlue, SuperPoint, Swin2SR, UperNet, ViT, YOLOS |
| Video                  | TimeSformer, VideoMAE, V-JEPA 2                                                                                                                                                                                                     |
| Multimodal             | CLIP, ColModernVBERT, Florence-2, Grounding DINO, Janus, Mistral Multimodal Embed, OWL-ViT, SigLIP, SigLIP 2, SmolVLM, vision encoder-decoders such as TrOCR and Donut                                                              |
| Diffusion              | `AutoencoderKL`, `AutoencoderTiny`, Shap-E, `UNet2DModel`, `UNet2DConditionModel`, and the Stable Diffusion pipelines built from them                                                                                               |
| Time series            | Autoformer, Informer, PatchTST, Time Series Transformer, TimesFM 2.5                                                                                                                                                                |
| Tabular                | Mitra                                                                                                                                                                                                                               |
| Reinforcement learning | Decision Transformer                                                                                                                                                                                                                |

## Formats

| Format                                                   | Supported                                                                                                                                                                                                                        |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Transformers](https://huggingface.co/docs/transformers) | Checkpoints from the [Hugging Face Hub](https://huggingface.co/docs/hub/models-the-hub), including FP8, compressed-tensors, AWQ, and GPTQ quantization; dense ones load with their decoder weights rounded to FP8, INT8, or INT4 |
| [Diffusers](https://huggingface.co/docs/diffusers)       | Models and pipelines from the Hugging Face Hub                                                                                                                                                                                   |
| [GGUF](https://huggingface.co/docs/hub/gguf)             | Llama, Qwen2, and Qwen3 files with 4- to 8-bit quantization                                                                                                                                                                      |
| [ONNX](https://onnx.ai)                                  | Loading files and `onnx-community` repositories, and exporting models                                                                                                                                                            |
| [Flashpack](https://github.com/fal-ai/flashpack)         | Loading and saving weights, through a port of Flashpack by FAL                                                                                                                                                                   |

## Example

Fill in a masked word with BERT:

```rust,no_run
use singe::Device;
use singe_model::{
    LoadOptions, Source,
    task::{
        Pipeline as _,
        text::fill_mask::{FillMaskOutput, FillMaskPipeline},
    },
};

fn main() -> anyhow::Result<()> {
    let source = Source::find("google-bert/bert-base-uncased")?;
    let options = LoadOptions::new(Device::Cuda(0), source.default_data_type()?);
    let pipeline = FillMaskPipeline::load(&source, options)?;
    let output = pipeline.run_one(&"Paris is the [MASK] of France.".to_owned(), &Default::default())?;
    if let FillMaskOutput::One(fills) = output {
        for fill in fills {
            println!("{:.3} {}", fill.score, fill.token_str);
        }
    }
    Ok(())
}
```

```text
0.997 capital
0.001 heart
0.000 center
0.000 centre
0.000 city
```

`Source::find` reads a model from the local [Hugging Face cache](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache), so [download it](https://huggingface.co/docs/hub/en/models-downloading) first, or pass a path to a model directory.

## Tasks

Each [task](https://huggingface.co/tasks) has a pipeline in `task`, which takes the same inputs and parameters and returns the same outputs as the [Transformers pipeline](https://huggingface.co/docs/transformers/main_classes/pipelines) of that task.
`task::load` loads any task's pipeline for a model, and its `run_json` runs it on JSON.

## Experts in host memory

A mixture-of-experts model can keep its routed experts in page-locked host memory, or leave them in its checkpoint's files, so a model larger than the GPU runs on it.
`LoadOptions::experts` set to `ExpertPlacement::Host { cache_bytes }` or `ExpertPlacement::File { cache_bytes }` loads everything else onto the device, along with one bank of `cache_bytes` holding expert slots that every layer shares.
Each layer reads back the experts its router chose, copies the ones missing from the bank into slots whose experts have gone longest unused for how often they were used, and runs on the bank.
Experts read from files must be stored as the model holds them, whole or one by one, in any floating type.
The bank holds at least one layer's experts, and loading fails when `cache_bytes` is smaller.
Such a model decodes eagerly, because a compiled step cannot read back its routing.

```sh
cargo run --release -p singe-model --example pipeline -- --task text-generation --snapshot DIR --type bf16 --experts file:2GiB "The capital of France is"
```

## Cargo features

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

To build only the models you need, turn off the default features:

```toml
singe-model = { version = "*", default-features = false, features = ["cuda_13_4", "model_bert"] }
```
