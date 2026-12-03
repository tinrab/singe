//! Qwen3.5, generating greedily after a prompt, also split by tensors over 2 devices, and about an image, after each also as an exported CUDA C++ generation loop, and after a prompt through a tiny random checkpoint of the mixture-of-experts model, also with its experts in host memory and in its files behind the smallest device cache, and rounded to INT8 at load, also with its experts in host memory and split over 2 devices, and to INT4, also with its experts in host memory, and through Qwen3.5-35B-A3B itself in BF16 with its experts in its files, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement,
    source::Split,
    task::{
        multimodal::{any_to_any::AnyToAnyPipeline, image_text_to_text::ImageTextToTextPipeline},
        text::text_generation::TextGenerationPipeline,
    },
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<TextGenerationPipeline>("prompt");
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_exported("prompt");
    session.check::<ImageTextToTextPipeline>("image");
    session.check_exported("image");
    session.check::<AnyToAnyPipeline>("any");
    session.check::<TextGenerationPipeline>("experts");
    // A bank of one layer's 128 experts, each 3 KiB in F32, so the four layers evict each other's.
    session.check_cached::<TextGenerationPipeline>("experts", 128 * 3 << 10);
    session.check_parallel::<TextGenerationPipeline>(
        "experts",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "experts",
        4,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "experts",
        2,
        Split::Layers,
        ExpertPlacement::Device,
    );
    // Each of 2 ranks holds 64 of a layer's 128 experts, and a bank of one layer's share, so its four layers evict each other's.
    session.check_parallel::<TextGenerationPipeline>(
        "experts",
        2,
        Split::Model,
        ExpertPlacement::File {
            cache_bytes: 64 * 3 << 10,
        },
    );
    session.check::<TextGenerationPipeline>("experts-int8");
    // Rounded experts are derived as they load, so they bank from host memory, never from the files: one layer's 128, each 768 bytes of values and 288 of scales.
    session.check_placed::<TextGenerationPipeline>(
        "experts-int8",
        ExpertPlacement::Host {
            cache_bytes: 128 * 1056,
        },
    );
    session.check_parallel::<TextGenerationPipeline>(
        "experts-int8",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check::<TextGenerationPipeline>("experts-int4");
    // Each expert in 384 bytes of 4-bit values and 288 of scales.
    session.check_placed::<TextGenerationPipeline>(
        "experts-int4",
        ExpertPlacement::Host {
            cache_bytes: 128 * 672,
        },
    );
    // Qwen3.5-35B-A3B's experts take 61.5 GiB in BF16, more than host memory, and the rest of its text model 4.6 GiB, so its experts stay in its files behind the smallest bank, 256 experts of 6 MiB.
    session.check_placed::<TextGenerationPipeline>(
        "moe",
        ExpertPlacement::File {
            cache_bytes: 256 * 6 << 20,
        },
    );
}
