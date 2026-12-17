**RQ1 per unique template**

| model | dataset | prompt | n_templates | AUPRC_tmpl | AUROC_tmpl | F1@0.5_tmpl |
|---|---|---|---|---|---|---|
| distilbert-mnli | ait | 0 | 42 | 0.4161 | 0.6452 | 0.3529 |
| distilbert-mnli | ait | 1 | 42 | 0.3161 | 0.5484 | 0.4231 |
| distilbert-mnli | ait | 2 | 42 | 0.3849 | 0.5455 | 0.4151 |
| distilbert-mnli | bgl | 0 | 117 | 0.4776 | 0.7976 | 0.3467 |
| distilbert-mnli | bgl | 1 | 117 | 0.3468 | 0.7847 | 0.2623 |
| distilbert-mnli | bgl | 2 | 117 | 0.5275 | 0.8490 | 0.2481 |
| distilbert-mnli | thunderbird | 0 | 446 | 0.0110 | 0.5743 | 0.0213 |
| distilbert-mnli | thunderbird | 1 | 446 | 0.0152 | 0.7849 | 0.0105 |
| distilbert-mnli | thunderbird | 2 | 446 | 0.0059 | 0.3559 | 0.0091 |
| distilbert-mnli | cicids2018 | 0 | 5 | 0.5000 | 0.5000 | 0.0000 |
| distilbert-mnli | cicids2018 | 1 | 5 | 0.4167 | 0.3333 | 0.5714 |
| distilbert-mnli | cicids2018 | 2 | 5 | 0.7500 | 0.6667 | 0.5714 |
| deberta-v3-large-mnli | ait | 0 | 42 | 0.6275 | 0.7698 | 0.4151 |
| deberta-v3-large-mnli | bgl | 0 | 117 | 0.2983 | 0.7679 | 0.2462 |
| deberta-v3-large-mnli | thunderbird | 0 | 446 | 0.0135 | 0.7556 | 0.0095 |
| deberta-v3-large-mnli | cicids2018 | 0 | 5 | 0.8333 | 0.8333 | 0.5714 |
| drain-iforest | ait | 0 | 42 | 0.1974 | 0.1921 | 0.4151 |
| drain-iforest | bgl | 0 | 117 | 0.1478 | 0.4839 | 0.2424 |
| drain-iforest | thunderbird | 0 | 446 | 0.0054 | 0.4003 | 0.0090 |
| drain-iforest | cicids2018 | 0 | 5 | 0.7500 | 0.6667 | 0.5000 |
| tfidf-lr | ait | 0 | 42 | 0.4849 | 0.6437 | 0.3636 |
| tfidf-lr | bgl | 0 | 117 | 0.5939 | 0.8639 | 0.5263 |
| tfidf-lr | thunderbird | 0 | 446 | 0.5035 | 0.6779 | 0.6667 |
| tfidf-lr | cicids2018 | 0 | 5 | 0.7000 | 0.5000 | 0.0000 |
| distilbert-ft | ait | 0 | 42 | 0.3814 | 0.4252 | 0.3077 |
| distilbert-ft | bgl | 0 | 117 | 0.4902 | 0.7847 | 0.3750 |
| distilbert-ft | thunderbird | 0 | 446 | 0.5026 | 0.5755 | 0.6667 |
| distilbert-ft | cicids2018 | 0 | 5 | 0.7500 | 0.6667 | 0.0000 |
