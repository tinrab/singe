"""Granite-4.0-H, through granite-4.0-h-350m, generating greedily after a short prompt and after one longer than the reference's scan chunk, and through granite-4.0-h-tiny's mixture of experts, a tiny random checkpoint of it and the model itself in BF16 on the host, with `transformers`' `generate`, as `mod.rs` generates in Singe."""

from support import Verification, text_generation

verification = Verification(__file__)
verification.check("prompt", text_generation)
verification.check("long", text_generation)
verification.check("experts", text_generation)
verification.check(
    "experts-fp8",
    lambda snapshot, dtype: text_generation(snapshot, dtype, quantize="fp8"),
)
# granite-4.0-h-tiny's 13 GiB of BF16 weights do not fit on the GPU, so the reference generates on the host.
verification.check(
    "tiny", lambda snapshot, dtype: text_generation(snapshot, dtype, device="cpu")
)
verification.finish()
