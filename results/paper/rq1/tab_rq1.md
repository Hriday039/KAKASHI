**RQ1 zero-shot detection. AUPRC mean ± sd over prompts; F1 at tau=0.5 / tuned tau***

| Tier | Model | AIT-LDS v2 AUPRC | AIT-LDS v2 F1 / F1* | BGL AUPRC | BGL F1 / F1* | Thunderbird AUPRC | Thunderbird F1 / F1* | CIC-IDS2018 AUPRC | CIC-IDS2018 F1 / F1* |
|---|---|---|---|---|---|---|---|---|---|
| NLI | distilbert-mnli | 0.245 ± 0.173 | 0.510 / 0.525 | 0.575 ± 0.013 | 0.465 / 0.733 | 0.054 ± 0.021 | 0.001 / 0.105 | 0.398 ± 0.102 | 0.001 / 0.557 |
| NLI | deberta-v3-large-mnli | 0.513 | 0.352 / 0.549 | 0.421 | 0.155 / 0.560 | 0.101 | 0.083 / 0.206 | 0.436 | 0.515 / 0.412 |
| Reference | drain-iforest | 0.234 | 0.339 / 0.352 | 0.103 | 0.194 / 0.197 | 0.058 | 0.089 / 0.085 | 0.388 | 0.428 / 0.515 |
| Reference | tfidf-lr | 0.979 | 0.904 / 0.904 | 0.786 | 0.641 / 0.641 | 0.997 | 0.999 / 0.006 | 0.529 | 0.560 / 0.560 |
| Reference | distilbert-ft | 0.956 | 0.893 / 0.893 | 0.514 | 0.230 / 0.222 | 0.997 | 0.999 / 0.034 | 0.799 | 0.087 / 0.087 |
