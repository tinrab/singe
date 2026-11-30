// Verifications of the models under `model::video`.

use crate::support::verifications;

verifications!(
    "video",
    [
        timesformer = "model_timesformer",
        videomae = "model_videomae",
        vjepa2 = "model_vjepa2",
    ]
);
