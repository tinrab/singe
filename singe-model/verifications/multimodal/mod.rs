// Verifications of the models under `model::multimodal`.

use crate::support::verifications;

verifications!(
    "multimodal",
    [
        clip = "model_clip",
        colmodernvbert = "model_colmodernvbert",
        donut = "model_vision_encoder_decoder",
        florence2 = "model_florence2",
        grounding_dino = "model_grounding_dino",
        janus = "model_janus",
        mistral_contrastive = "model_mistral_contrastive",
        owlvit = "model_owlvit",
        siglip = "model_siglip",
        smolvlm = "model_smolvlm",
        trocr = "model_vision_encoder_decoder",
    ]
);
