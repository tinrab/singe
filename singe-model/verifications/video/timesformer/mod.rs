//! TimeSformer, classifying a clip from its sampled frames, as `verify.py` classifies them with `transformers`' processor and model, natively and exported as ONNX.

use singe_model::task::vision::video_classification::VideoClassificationPipeline;

use crate::support::Session;

pub fn verify(session: &mut Session) {
    session.check::<VideoClassificationPipeline>("classification");
    session.check_served::<VideoClassificationPipeline>(
        "classification",
        &[("batch_size", 1)],
        &[],
    );
}
