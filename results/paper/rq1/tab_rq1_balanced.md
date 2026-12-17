**RQ1 balanced subset**

| model | dataset | n | AUPRC | AUROC | F1@0.5 |
|---|---|---|---|---|---|
| distilbert-mnli | ait | 1700 | 0.7481 | 0.7238 | 0.5770 |
| distilbert-mnli | bgl | 1700 | 0.9317 | 0.9621 | 0.8796 |
| distilbert-mnli | thunderbird | 1700 | 0.5405 | 0.3336 | 0.0000 |
| distilbert-mnli | cicids2018 | 1700 | 0.5428 | 0.5822 | 0.0000 |
| drain-iforest | ait | 1700 | 0.5751 | 0.4914 | 0.3974 |
| drain-iforest | bgl | 1700 | 0.5128 | 0.5955 | 0.6071 |
| drain-iforest | thunderbird | 1700 | 0.6748 | 0.5112 | 0.7216 |
| drain-iforest | cicids2018 | 1700 | 0.5528 | 0.5154 | 0.0000 |
| tfidf-lr | ait | 1700 | 0.9927 | 0.9900 | 0.8872 |
| tfidf-lr | bgl | 1700 | 0.9852 | 0.9884 | 0.8090 |
| tfidf-lr | thunderbird | 1700 | 1.0000 | 1.0000 | 0.9810 |
| tfidf-lr | cicids2018 | 1700 | 0.6696 | 0.7088 | 0.6155 |
| distilbert-ft | ait | 1700 | 0.9916 | 0.9903 | 0.8872 |
| distilbert-ft | bgl | 1700 | 0.9503 | 0.9589 | 0.6708 |
| distilbert-ft | thunderbird | 1700 | 1.0000 | 1.0000 | 1.0000 |
| distilbert-ft | cicids2018 | 1700 | 0.7564 | 0.7173 | 0.5470 |
