use singe_model::task::{
    text::sentence_similarity::SentenceSimilarityPipeline,
    vision::{
        image_feature_extraction::ImageFeatureExtractionPipeline,
        video_feature_extraction::VideoFeatureExtractionPipeline,
        zero_shot_image_classification::ZeroShotImageClassificationPipeline,
    },
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    // `onnx_check.py` cannot load the checkpoint's remote code, so the exports run through Singe's pipelines against the cases' outputs.
    let image = [("height", 112), ("width", 112)];
    for case in ["zero-shot", "portrait", "small", "zero-shot-bf16"] {
        session.check::<ZeroShotImageClassificationPipeline>(case);
    }

    session.check_served::<ZeroShotImageClassificationPipeline>(
        "zero-shot",
        &[("image_batch_size", 1)],
        &[
            [("text_batch_size", 1), ("sequence_length", 1)].as_slice(),
            &image,
        ]
        .concat(),
    );
    for case in ["image-features", "image-features-bf16"] {
        session.check::<ImageFeatureExtractionPipeline>(case);
    }

    session.check_served::<ImageFeatureExtractionPipeline>(
        "image-features",
        &[("batch_size", 1)],
        &image,
    );
    for case in ["video-features", "video-features-bf16"] {
        session.check::<VideoFeatureExtractionPipeline>(case);
    }

    session.check_served::<VideoFeatureExtractionPipeline>(
        "video-features",
        &[("batch_size", 1)],
        &image,
    );
    for case in ["similarity", "similarity-bf16"] {
        session.check::<SentenceSimilarityPipeline>(case);
    }

    session.check_served::<SentenceSimilarityPipeline>(
        "similarity",
        &[],
        &[("batch_size", 1), ("sequence_length", 1)],
    );
}
