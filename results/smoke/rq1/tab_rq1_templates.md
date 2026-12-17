**RQ1 per unique template**

| model | dataset | prompt | n_templates | AUPRC_tmpl | AUROC_tmpl | F1@0.5_tmpl |
|---|---|---|---|---|---|---|
| distilbert-mnli | ait | 0 | 26 | 0.3344 | 0.6857 | 0.0000 |
| distilbert-mnli | ait | 1 | 26 | 0.3061 | 0.6381 | 0.2963 |
| distilbert-mnli | ait | 2 | 26 | 0.4971 | 0.6000 | 0.3226 |
| distilbert-mnli | bgl | 0 | 67 | 0.3966 | 0.8142 | 0.4000 |
| distilbert-mnli | bgl | 1 | 67 | 0.2640 | 0.7375 | 0.2609 |
| distilbert-mnli | bgl | 2 | 67 | 0.6538 | 0.9061 | 0.2432 |
| distilbert-mnli | thunderbird | 0 | 75 | 0.0204 | 0.3514 | 0.0000 |
| distilbert-mnli | thunderbird | 1 | 75 | 0.0667 | 0.8108 | 0.0345 |
| distilbert-mnli | thunderbird | 2 | 75 | 0.0141 | 0.0541 | 0.0000 |
| distilbert-mnli | cicids2018 | 0 | 4 | 0.5000 | 0.6667 | 0.0000 |
| distilbert-mnli | cicids2018 | 1 | 4 | 0.3333 | 0.3333 | 0.4000 |
| distilbert-mnli | cicids2018 | 2 | 4 | 1.0000 | 1.0000 | 0.4000 |
| deberta-v3-large-mnli | ait | 0 | 26 | 0.7769 | 0.8857 | 0.3226 |
| deberta-v3-large-mnli | bgl | 0 | 67 | 0.3758 | 0.8276 | 0.2432 |
| deberta-v3-large-mnli | thunderbird | 0 | 75 | 0.0556 | 0.7703 | 0.0290 |
| deberta-v3-large-mnli | cicids2018 | 0 | 4 | 1.0000 | 1.0000 | 0.4000 |
| qwen3-0.6b | ait | 0 | 26 | 0.1854 | 0.4190 | 0.3226 |
| qwen3-0.6b | bgl | 0 | 67 | 0.4650 | 0.7778 | 0.2500 |
| qwen3-0.6b | thunderbird | 0 | 75 | 1.0000 | 1.0000 | 0.0282 |
| qwen3-0.6b | cicids2018 | 0 | 4 | 0.2500 | 0.0000 | 0.0000 |
| drain-iforest | ait | 0 | 26 | 0.1979 | 0.4000 | 0.2667 |
| drain-iforest | bgl | 0 | 67 | 0.1957 | 0.6006 | 0.2400 |
| drain-iforest | thunderbird | 0 | 75 | 0.0303 | 0.5676 | 0.0263 |
| drain-iforest | cicids2018 | 0 | 4 | 0.3333 | 0.3333 | 0.0000 |
| tfidf-lr | ait | 0 | 26 | 0.3274 | 0.3143 | 0.3333 |
| tfidf-lr | bgl | 0 | 67 | 0.2994 | 0.8084 | 0.0000 |
| tfidf-lr | thunderbird | 0 | 75 | 0.0133 | 0.5000 | 0.0000 |
| tfidf-lr | cicids2018 | 0 | 4 | 1.0000 | 1.0000 | 1.0000 |
