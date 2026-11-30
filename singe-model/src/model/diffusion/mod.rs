//! Models that `diffusers` defines: its autoencoders, its U-Nets, and Shap-E's prior and renderer.

crate::model::models! {
    autoencoder_kl = "model_autoencoder_kl",
    autoencoder_tiny = "model_autoencoder_tiny",
    shap_e = "model_shap_e" {},
    unet_2d = "model_unet_2d",
    unet_2d_condition = "model_unet_2d_condition",
}
