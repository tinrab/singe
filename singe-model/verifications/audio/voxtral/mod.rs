//! Voxtral, transcribing clips and answering an instruction about one greedily, as `verify.py` does both with `transformers`' `generate`.
//! The BF16 weights do not fit an 8 GB GPU, so the official snapshot's cases round the decoder's weights as they load, and `stored_fp8` reads a checkpoint stored in FP8.

use singe_model::task::{
    audio::automatic_speech_recognition::AutomaticSpeechRecognitionPipeline,
    multimodal::audio_text_to_text::AudioTextToTextPipeline,
};

use crate::support::Session;

pub fn verify(session: &mut Session) {
    for case in ["transcription", "detected", "long", "int4", "stored_fp8"] {
        session.check::<AutomaticSpeechRecognitionPipeline>(case);
    }

    session.check::<AudioTextToTextPipeline>("instructed");
}
