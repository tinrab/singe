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
    for case in ["zero-shot", "portrait", "small", "zero-shot-bf16"] {
        session.check::<ZeroShotImageClassificationPipeline>(case);
    }

    for case in ["image-features", "image-features-bf16"] {
        session.check::<ImageFeatureExtractionPipeline>(case);
    }

    for case in ["video-features", "video-features-bf16"] {
        session.check::<VideoFeatureExtractionPipeline>(case);
    }
    for case in ["similarity", "similarity-bf16"] {
        session.check::<SentenceSimilarityPipeline>(case);
    }
}
