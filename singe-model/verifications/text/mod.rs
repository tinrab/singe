// Verifications of the models under `model::text`.

use crate::support::verifications;

verifications!(
    "text",
    [
        bert = "model_bert",
        big_bird = "model_big_bird",
        bitnet = "model_bitnet",
        deberta_v2 = "model_deberta_v2",
        deepseek_v3 = "model_deepseek_v3",
        distilbert = "model_distilbert",
        esm = "model_esm",
        falcon_h1 = "model_falcon_h1",
        gemma2 = "model_gemma2",
        gpt2 = "model_gpt2",
        granite_moe_hybrid = "model_granite_moe_hybrid",
        llama = "model_llama",
        longformer = "model_longformer",
        longt5 = "model_t5",
        mamba = "model_mamba",
        qwen3 = "model_qwen3",
        qwen3_5 = "model_qwen3_5",
        qwen3_embedding = "model_qwen3",
        recurrent_gemma = "model_recurrent_gemma",
        roberta = "model_roberta",
        switch_transformers = "model_t5",
        t5 = "model_t5",
        tapex = "model_bart",
        xlm_roberta = "model_roberta",
    ]
);
