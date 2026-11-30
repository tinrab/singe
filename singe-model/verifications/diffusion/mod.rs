// Verifications of the models under `model::diffusion`.

use crate::support::verifications;

verifications!(
    "diffusion",
    [
        animatediff = [
            "model_autoencoder_kl",
            "model_clip",
            "model_unet_2d_condition"
        ],
        animatediff_video = [
            "model_autoencoder_kl",
            "model_clip",
            "model_unet_2d_condition"
        ],
        autoencoder_tiny = "model_autoencoder_tiny",
        ddpm = "model_unet_2d",
        instruct_pix2pix = [
            "model_autoencoder_kl",
            "model_clip",
            "model_unet_2d_condition"
        ],
        pia = [
            "model_autoencoder_kl",
            "model_clip",
            "model_unet_2d_condition"
        ],
        sd_turbo = [
            "model_autoencoder_kl",
            "model_clip",
            "model_unet_2d_condition"
        ],
        shap_e = "model_shap_e",
        shap_e_img2img = "model_shap_e",
    ]
);
