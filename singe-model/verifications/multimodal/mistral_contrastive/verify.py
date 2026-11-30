"""Mistral Multimodal Embed, through the checkpoint's own code, which `transformers` loads with `trust_remote_code`: zero-shot classification of an image by the softmax of its scaled cosines with each label's hypothesis, an image's and a clip's unit vectors, and texts' cosines with a source text, as `mod.rs` runs them in Singe's pipelines.
Images keep their aspect ratio, each embedded alone, and a clip's frames are read as given."""

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from support import DEVICE, Verification

TEMPLATE = "This is a photo of {}."


def loaded(snapshot, dtype):
    model = (
        AutoModel.from_pretrained(snapshot, trust_remote_code=True, dtype=dtype)
        .to(DEVICE)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    processor = AutoImageProcessor.from_pretrained(snapshot, trust_remote_code=True)
    return model, tokenizer, processor


def text_vectors(model, tokenizer, texts):
    tokens = tokenizer(texts, padding=True, return_tensors="pt").to(DEVICE)
    return model.get_text_features(tokens.input_ids, tokens.attention_mask)


def image_vector(model, processor, image, dtype):
    pixels = processor(Image.open(image).convert("RGB"))["pixel_values"][0]
    return model.get_image_features([pixels.to(DEVICE, dtype)])


def zero_shot_image_classification(snapshot, dtype):
    model, tokenizer, processor = loaded(snapshot, dtype)

    def run(inputs, parameters):
        template = parameters.get("hypothesis_template", TEMPLATE)
        outputs = []
        for item in inputs:
            labels = item["candidate_labels"]
            with torch.no_grad():
                texts = text_vectors(
                    model, tokenizer, [template.format(label) for label in labels]
                )
                image = image_vector(model, processor, item["image"], dtype)
                scale = model.logit_scale.float().exp()
                scores = (scale * image.float() @ texts.float().T)[0].softmax(-1)
            ranked = sorted(zip(scores.tolist(), labels), key=lambda pair: -pair[0])
            outputs.append(
                [{"score": score, "label": label} for score, label in ranked]
            )
        return outputs

    return run


def image_feature_extraction(snapshot, dtype):
    model, _, processor = loaded(snapshot, dtype)

    def run(images, parameters):
        with torch.no_grad():
            return [
                image_vector(model, processor, image, dtype).float().cpu().tolist()
                for image in images
            ]

    return run


def video_feature_extraction(snapshot, dtype):
    model, _, processor = loaded(snapshot, dtype)

    def run(directories, parameters):
        outputs = []
        for directory in directories:
            frames = [
                Image.open(frame).convert("RGB")
                for frame in sorted(Path(directory).glob("*.png"))
            ]
            pixels = torch.stack(processor(frames)["pixel_values"]).to(DEVICE, dtype)
            with torch.no_grad():
                outputs.append(
                    model.get_video_features([pixels]).float().cpu().tolist()
                )
        return outputs

    return run


def sentence_similarity(snapshot, dtype):
    model, tokenizer, _ = loaded(snapshot, dtype)

    def run(inputs, parameters):
        outputs = []
        for item in inputs:
            with torch.no_grad():
                vectors = text_vectors(
                    model, tokenizer, [item["source_sentence"], *item["sentences"]]
                ).float()
            outputs.append({"scores": (vectors[1:] @ vectors[0]).tolist()})
        return outputs

    return run


verification = Verification(__file__)
verification.check("zero-shot", zero_shot_image_classification)
verification.check("portrait", zero_shot_image_classification)
verification.check("small", zero_shot_image_classification)
verification.check("zero-shot-bf16", zero_shot_image_classification)
verification.check("image-features", image_feature_extraction)
verification.check("image-features-bf16", image_feature_extraction)
verification.check("video-features", video_feature_extraction)
verification.check("video-features-bf16", video_feature_extraction)
verification.check("similarity", sentence_similarity)
verification.check("similarity-bf16", sentence_similarity)
verification.finish()
