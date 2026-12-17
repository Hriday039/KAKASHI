**RQ1 zero-shot detection. AUPRC mean ± sd over prompts; F1 at tau=0.5 / tuned tau***

| Tier | Model | AIT-LDS v2 AUPRC | AIT-LDS v2 F1 / F1* | BGL AUPRC | BGL F1 / F1* | Thunderbird AUPRC | Thunderbird F1 / F1* | CIC-IDS2018 AUPRC | CIC-IDS2018 F1 / F1* |
|---|---|---|---|---|---|---|---|---|---|
| NLI | distilbert-mnli | 0.209 ± 0.080 | 0.289 / 0.357 | 0.334 ± 0.149 | 0.328 / 0.212 | 0.015 ± 0.010 | 0.000 / 0.000 | 0.389 ± 0.102 | 0.005 / 0.556 |
| NLI | deberta-v3-large-mnli | 0.541 | 0.355 / 0.539 | 0.669 | 0.074 / 0.407 | 0.056 | 0.014 / 0.014 | 0.508 | 0.508 / 0.579 |
| Qwen3 | qwen3-0.6b | 0.298 | 0.371 / 0.389 | 0.319 | 0.070 / 0.206 | 0.767 | 0.014 / 0.014 | 0.287 | 0.286 / 0.508 |
| Reference | drain-iforest | 0.313 | 0.311 / 0.355 | 0.161 | 0.083 / 0.069 | 0.074 | 0.017 / 0.017 | 0.458 | 0.037 / 0.508 |
| Reference | tfidf-lr | 0.948 | 0.869 / 0.869 | 0.205 | 0.000 / 0.000 | 0.007 | 0.000 / 0.000 | 0.503 | 0.525 / 0.533 |
