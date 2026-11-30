// Verifications of the models under `model::time_series`.

use crate::support::verifications;

verifications!(
    "time_series",
    [
        autoformer = "model_autoformer",
        informer = "model_time_series_transformer",
        patchtst = "model_patchtst",
        time_series_transformer = "model_time_series_transformer",
        timesfm2_5 = "model_timesfm2_5",
    ]
);
