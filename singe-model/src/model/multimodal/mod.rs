//! Models `transformers` documents among its multimodal models.

crate::model::models! {
    clip = "model_clip" { MODEL, TEXT_MODEL },
    colmodernvbert = "model_colmodernvbert",
    florence2 = "model_florence2",
    grounding_dino = "model_grounding_dino",
    janus = "model_janus",
    mistral_contrastive = "model_mistral_contrastive",
    owlvit = "model_owlvit",
    siglip = "model_siglip",
    smolvlm = "model_smolvlm",
    vision_encoder_decoder = "model_vision_encoder_decoder",
}
