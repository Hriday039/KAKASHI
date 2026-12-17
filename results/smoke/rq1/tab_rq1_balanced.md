**RQ1 balanced subset**

| model | dataset | n | AUPRC | AUROC | F1@0.5 |
|---|---|---|---|---|---|
| distilbert-mnli | ait | 300 | 0.5451 | 0.6070 | 0.2667 |
| distilbert-mnli | bgl | 300 | 0.9415 | 0.9637 | 0.8780 |
| distilbert-mnli | thunderbird | 300 | 0.8830 | 0.3529 | 0.0000 |
| distilbert-mnli | cicids2018 | 300 | 0.3788 | 0.4762 | 0.0000 |
| drain-iforest | ait | 300 | 0.6078 | 0.5967 | 0.5753 |
| drain-iforest | bgl | 300 | 0.5333 | 0.7033 | 0.6062 |
| drain-iforest | thunderbird | 300 | 0.9110 | 0.6678 | 0.8909 |
| drain-iforest | cicids2018 | 300 | 0.3465 | 0.3879 | 0.1684 |
| tfidf-lr | ait | 300 | 0.9722 | 0.9739 | 0.7860 |
| tfidf-lr | bgl | 300 | 0.9886 | 0.9925 | 0.8300 |
| tfidf-lr | thunderbird | 300 | 1.0000 | 1.0000 | 1.0000 |
| tfidf-lr | cicids2018 | 300 | 0.6177 | 0.8109 | 0.7153 |
