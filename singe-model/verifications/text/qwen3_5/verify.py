"""Qwen3.5, generating greedily after a prompt and about an image, and after a prompt through the mixture-of-experts model, a tiny random checkpoint of it and Qwen3.5-35B-A3B itself in BF16 on the host, with `transformers`' `generate`, as `mod.rs` generates in Singe."""

import tempfile

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, pipeline

from support import DEVICE, Verification, generation, round_decoder


def text_generation(snapshot, dtype, offload=False, quantize=None, device=DEVICE):
    """Generates on `device`, or with `offload` on the host, where `accelerate` keeps what does not fit in 16 GiB of host memory in the snapshot's files and reads it as each layer runs."""
    processor = AutoProcessor.from_pretrained(snapshot)
    folder = None
    if offload:
        # `accelerate` reads offloaded weights straight from the snapshot's safetensors files and leaves this folder empty, but needs one named.
        folder = tempfile.TemporaryDirectory()
        model = AutoModelForImageTextToText.from_pretrained(
            snapshot,
            dtype=dtype,
            device_map="auto",
            max_memory={"cpu": "16GiB"},
            offload_folder=folder.name,
        ).eval()
        assert set(model.hf_device_map.values()) <= {"cpu", "disk"}
        device = "cpu"
    else:
        model = (
            AutoModelForImageTextToText.from_pretrained(snapshot, dtype=dtype)
            .to(device)
            .eval()
        )
    if quantize is not None:
        round_decoder(model, quantize)

    def run(prompts, parameters):
        outputs = []
        for prompt in prompts:
            ids = processor.tokenizer(
                prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(device)
            with torch.no_grad():
                generated = model.generate(
                    input_ids=ids,
                    max_new_tokens=parameters["max_new_tokens"],
                    do_sample=False,
                )
            outputs.append(generation(model, generated[0, ids.shape[1] :].tolist()))
        return outputs

    # A temporary directory is removed once collected, so `run` keeps it for as long as the model may read through it.
    run.offload_folder = folder
    return run


def image_text_to_text(snapshot, dtype):
    processor = AutoProcessor.from_pretrained(snapshot)
    model = (
        AutoModelForImageTextToText.from_pretrained(snapshot, dtype=dtype)
        .to(DEVICE)
        .eval()
    )

    def run(chats, parameters):
        outputs = []
        for messages in chats:
            batch = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **parameters.get("chat_template_kwargs", {}),
            ).to(DEVICE)
            with torch.no_grad():
                generated = model.generate(
                    **batch,
                    max_new_tokens=parameters["max_new_tokens"],
                    do_sample=False,
                )
            outputs.append(
                generation(model, generated[0, batch["input_ids"].shape[1] :].tolist())
            )
        return outputs

    return run


verification = Verification(__file__)
verification.check("prompt", text_generation)
verification.check("image", image_text_to_text)


def any_to_any(snapshot, dtype):
    generate = pipeline("any-to-any", model=snapshot, dtype=dtype, device=DEVICE)

    def run(chats, parameters):
        return [
            {
                "generated_text": generate(
                    text=messages,
                    max_new_tokens=parameters["max_new_tokens"],
                    do_sample=False,
                    return_full_text=False,
                    **parameters.get("chat_template_kwargs", {}),
                )[0]["generated_text"]
            }
            for messages in chats
        ]

    return run


verification.check("any", any_to_any)
verification.check("experts", text_generation)
verification.check(
    "experts-int8",
    lambda snapshot, dtype: text_generation(snapshot, dtype, quantize="int8"),
)
# On the GPU, the reference picks another token at the ninth step, where its two likeliest are 0.007 apart; on the host, in F32 as in F64, it picks Singe's.
verification.check(
    "experts-int4",
    lambda snapshot, dtype: text_generation(
        snapshot, dtype, quantize="int4", device="cpu"
    ),
)
# Qwen3.5-35B-A3B's 72 GB of BF16 weights fit neither the GPU nor host memory.
verification.check(
    "moe", lambda snapshot, dtype: text_generation(snapshot, dtype, offload=True)
)
verification.finish()
