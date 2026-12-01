// Verifications of the models under `model::audio`.

use crate::support::verifications;

verifications!(
    "audio",
    [
        audio_spectrogram_transformer = "model_audio_spectrogram_transformer",
        clap = "model_clap",
        csm = "model_csm",
        dac = "model_dac",
        encodec = "model_encodec",
        fastspeech2_conformer = "model_fastspeech2_conformer",
        mimi = "model_mimi",
        musicgen = "model_musicgen",
        parakeet = "model_parakeet",
        qwen3_asr = "model_qwen3_asr",
        silero_vad = "model_silero_vad",
        univnet = "model_univnet",
        vits = "model_vits",
        voxtral = "model_voxtral",
        wav2vec2 = "model_wav2vec2",
        whisper = "model_whisper",
    ]
);
