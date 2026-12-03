//! Granite-4.0-H, through granite-4.0-h-350m, generating greedily after a short prompt and after one longer than the reference's scan chunk, the first also split by tensors over 2 and 4 devices, and by layers and by context over 2, and as an exported CUDA C++ generation loop, and through a tiny random checkpoint of granite-4.0-h-tiny's mixture of experts, also with its experts in host memory and in its files behind the smallest device cache, and rounded to FP8 at load, also with its experts in host memory and split over 2 devices, and through granite-4.0-h-tiny itself in BF16 with its experts in host memory and in its files, as `verify.py` generates with `transformers`' `generate`.

use singe_model::{
    ExpertPlacement, source::Split, task::text::text_generation::TextGenerationPipeline,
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
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        4,
        Split::Model,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Layers,
        ExpertPlacement::Device,
    );
    session.check_parallel::<TextGenerationPipeline>(
        "prompt",
        2,
        Split::Context,
        ExpertPlacement::Device,
    );
    session.check_exported("prompt");
    session.check::<TextGenerationPipeline>("long");
    session.check::<TextGenerationPipeline>("experts");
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
    // A bank of one layer's 72 experts, each 48 KiB in F32, so the two layers evict each other's.
    session.check_cached::<TextGenerationPipeline>("experts", 72 * 48 << 10);
    session.check::<TextGenerationPipeline>("experts-fp8");
    // Each expert in 12 KiB of FP8 values and 1,152 bytes of scales.
    session.check_placed::<TextGenerationPipeline>(
        "experts-fp8",
        ExpertPlacement::Host {
            cache_bytes: 72 * 13440,
        },
    );
    session.check_parallel::<TextGenerationPipeline>(
        "experts-fp8",
        2,
        Split::Model,
        ExpertPlacement::Device,
    );
    // granite-4.0-h-tiny's experts take 11.25 GiB in BF16 and the rest 1.7 GiB, so only its experts outside the GPU leave room on an 8 GB one; 2 GiB holds 455 of its 2,560 experts, 4.5 MiB each.
    session.check_cached::<TextGenerationPipeline>("tiny", 2 << 30);
}
