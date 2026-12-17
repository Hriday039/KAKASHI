**RQ1 paired AUPRC differences vs distilbert-mnli (prompt 0): stratified paired bootstrap 95% CI (1000 resamples) and paired permutation test (1000 permutations), Holm-corrected**

| model | dataset | reference | ΔAUPRC | CI lo | CI hi | p (bootstrap) | p (permutation) | p_holm (permutation) |
|---|---|---|---|---|---|---|---|---|
| deberta-v3-large-mnli | ait | distilbert-mnli | 0.0230 | -0.0063 | 0.0522 | 0.1280 | 0.1219 | 0.2438 |
| deberta-v3-large-mnli | bgl | distilbert-mnli | -0.1690 | -0.2118 | -0.1249 | 0.0000 | 0.0010 | 0.0160 |
| deberta-v3-large-mnli | thunderbird | distilbert-mnli | 0.0573 | 0.0536 | 0.0613 | 0.0000 | 0.0010 | 0.0160 |
| deberta-v3-large-mnli | cicids2018 | distilbert-mnli | 0.0550 | 0.0409 | 0.0683 | 0.0000 | 0.0010 | 0.0160 |
| drain-iforest | ait | distilbert-mnli | -0.2552 | -0.2795 | -0.2320 | 0.0000 | 0.0010 | 0.0160 |
| drain-iforest | bgl | distilbert-mnli | -0.4874 | -0.5215 | -0.4572 | 0.0000 | 0.0010 | 0.0160 |
| drain-iforest | thunderbird | distilbert-mnli | 0.0144 | 0.0121 | 0.0176 | 0.0000 | 0.0010 | 0.0160 |
| drain-iforest | cicids2018 | distilbert-mnli | 0.0078 | -0.0051 | 0.0199 | 0.1980 | 0.2008 | 0.2438 |
| tfidf-lr | ait | distilbert-mnli | 0.4896 | 0.4688 | 0.5087 | 0.0000 | 0.0010 | 0.0160 |
| tfidf-lr | bgl | distilbert-mnli | 0.1958 | 0.1533 | 0.2295 | 0.0000 | 0.0010 | 0.0160 |
| tfidf-lr | thunderbird | distilbert-mnli | 0.9536 | 0.9478 | 0.9572 | 0.0000 | 0.0010 | 0.0160 |
| tfidf-lr | cicids2018 | distilbert-mnli | 0.1488 | 0.1371 | 0.1610 | 0.0000 | 0.0010 | 0.0160 |
| distilbert-ft | ait | distilbert-mnli | 0.4667 | 0.4459 | 0.4856 | 0.0000 | 0.0010 | 0.0160 |
| distilbert-ft | bgl | distilbert-mnli | -0.0760 | -0.1210 | -0.0386 | 0.0000 | 0.0010 | 0.0160 |
| distilbert-ft | thunderbird | distilbert-mnli | 0.9536 | 0.9476 | 0.9572 | 0.0000 | 0.0010 | 0.0160 |
| distilbert-ft | cicids2018 | distilbert-mnli | 0.4188 | 0.4046 | 0.4320 | 0.0000 | 0.0010 | 0.0160 |
