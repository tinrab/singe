"""Voxtral, transcribing clips and answering an instruction about one greedily with `transformers`' `generate`, as `mod.rs` does in Singe.
The reference runs on the host, where the BF16 weights fit; a case Singe loads with `quantize` runs the reference on the decoder weights Singe's rounding gives."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoProcessor, VoxtralForConditionalGeneration

from support import Verification, find_snapshot

DEVICE = "cpu"

# The largest magnitude each format's rounded values take, and the input features a scale covers, or `None` for a row.
FORMATS = {"fp8": (448.0, None), "int8": (127.0, None), "int4": (7.0, 128)}


def round_decoder(model, quantize):
    """Replaces each linear weight of the decoder's blocks by its rounding to `quantize`, dequantized, as `rounded_plan` in `quantization.rs` rounds it: each group's largest magnitude maps to the format's largest value, and integers round half to even."""
    largest, group = FORMATS[quantize]
    for name, module in model.named_modules():
        if "language_model.layers." not in name or not isinstance(
            module, torch.nn.Linear
        ):
            continue
        weight = module.weight.data.float()
        rows, columns = weight.shape
        width = group or columns
        groups = weight.reshape(rows, columns // width, width)
        scale = groups.abs().amax(-1, keepdim=True).clamp(min=1e-30) / largest
        scaled = groups / scale
        if quantize == "fp8":
            values = scaled.to(torch.float8_e4m3fn).float()
        else:
            values = scaled.round().clamp(-largest - 1, largest)
        module.weight.data = (
            (values * scale).reshape(rows, columns).to(module.weight.dtype)
        )


# How the snapshots name their tensors, by `VoxtralForConditionalGeneration`'s names.
STORED_PREFIXES = {
    "audio_tower.": "model.audio_tower.",
    "multi_modal_projector.": "model.multi_modal_projector.",
    "language_model.model.": "model.language_model.",
    "language_model.lm_head.": "lm_head.",
}


def dequantized_state(snapshot, dtype):
    """Reads every tensor of a checkpoint whose linear weights compressed-tensors stores in FP8 with a scale per output feature, each such weight as `weight * weight_scale`.
    `transformers` decompresses this checkpoint's unquantized modules into garbage, so the reference reads it here instead."""
    index = json.loads((Path(snapshot) / "model.safetensors.index.json").read_text())
    names = index["weight_map"]
    state = {}
    for name, file in names.items():
        if name.endswith("_scale"):
            continue
        with safe_open(Path(snapshot) / file, "pt") as shard:
            tensor = shard.get_tensor(name)
        if f"{name}_scale" in names:
            with safe_open(Path(snapshot) / names[f"{name}_scale"], "pt") as shard:
                scale = shard.get_tensor(f"{name}_scale")
            tensor = (tensor.float() * scale.float()).to(dtype)
        prefix = next(prefix for prefix in STORED_PREFIXES if name.startswith(prefix))
        state[STORED_PREFIXES[prefix] + name[len(prefix) :]] = tensor
    return state


def loaded(snapshot, dtype, quantize, stored_fp8=False):
    processor = AutoProcessor.from_pretrained(snapshot)
    # A checkpoint stored in FP8 loads its dequantized weights into the official model, as Singe's weight-only layers compute with them.
    model = VoxtralForConditionalGeneration.from_pretrained(
        find_snapshot("VOXTRAL") if stored_fp8 else snapshot, dtype=dtype
    )
    if stored_fp8:
        model.load_state_dict(dequantized_state(snapshot, dtype), strict=True)
    model = model.to(DEVICE).eval()
    if quantize is not None:
        round_decoder(model, quantize)
    return processor, model


def generated(processor, model, batch, parameters):
    with torch.no_grad():
        tokens = model.generate(
            **batch,
            max_new_tokens=parameters["max_new_tokens"],
            num_beams=1,
            do_sample=False,
        )
    return processor.decode(
        tokens[0, batch["input_ids"].shape[1] :], skip_special_tokens=True
    )


def automatic_speech_recognition(quantize=None, stored_fp8=False):
    def load(snapshot, dtype):
        processor, model = loaded(snapshot, dtype, quantize, stored_fp8)

        def run(paths, parameters):
            outputs = []
            for path in paths:
                batch = processor.apply_transcription_request(
                    audio=path,
                    model_id=str(snapshot),
                    language=parameters.get("language"),
                ).to(DEVICE, dtype=dtype)
                text = generated(processor, model, batch, parameters)
                outputs.append({"text": text.strip()})
            return outputs

        return run

    return load


def audio_text_to_text(quantize=None):
    def load(snapshot, dtype):
        processor, model = loaded(snapshot, dtype, quantize)

        def run(inputs, parameters):
            outputs = []
            for item in inputs:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "path": item["audio"]},
                            {"type": "text", "text": item["text"]},
                        ],
                    }
                ]
                batch = processor.apply_chat_template(
                    messages, tokenize=True, return_dict=True, return_tensors="pt"
                ).to(DEVICE, dtype=dtype)
                outputs.append(
                    {"generated_text": generated(processor, model, batch, parameters)}
                )
            return outputs

        return run

    return load


verification = Verification(__file__)
verification.check("transcription", automatic_speech_recognition("fp8"))
verification.check("detected", automatic_speech_recognition("fp8"))
verification.check("long", automatic_speech_recognition("fp8"))
verification.check("int4", automatic_speech_recognition("int4"))
verification.check("instructed", audio_text_to_text("fp8"))
verification.check("stored_fp8", automatic_speech_recognition(stored_fp8=True))
verification.finish()
