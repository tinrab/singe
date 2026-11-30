// Verifications of the models under `model::vision`.

use crate::support::verifications;

verifications!(
    "vision",
    [
        convnext = "model_convnext",
        deformable_detr = "model_deformable_detr",
        depth_anything = "model_depth_anything",
        detr = "model_detr",
        dinov2 = "model_dinov2",
        efficientloftr = "model_efficientloftr",
        efficientnet = "model_efficientnet",
        lightglue = "model_lightglue",
        mask2former = "model_mask2former",
        mobilenet_v2 = "model_mobilenet_v2",
        rt_detr = "model_rt_detr",
        sam = "model_sam",
        sam2 = "model_sam2",
        sam3 = "model_sam3",
        segformer = "model_segformer",
        superglue = "model_superglue",
        superpoint = "model_superpoint",
        swin2sr = "model_swin2sr",
        upernet = "model_upernet",
        vit = "model_vit",
        yolos = "model_yolos",
    ]
);
