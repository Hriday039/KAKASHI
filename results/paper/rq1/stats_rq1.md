**RQ1 significance tests (Holm-corrected)**

| test | model | dataset | stat(b-c) | p | p_holm |
|---|---|---|---|---|---|
| McNemar on decisions at tau* vs distilbert-mnli | deberta-v3-large-mnli | ait | -247 | 6.974e-06 | 3.487e-05 |
| McNemar on decisions at tau* vs distilbert-mnli | deberta-v3-large-mnli | bgl | -643 | 1.245e-90 | 1.369e-89 |
| McNemar on decisions at tau* vs distilbert-mnli | deberta-v3-large-mnli | thunderbird | 3252 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | deberta-v3-large-mnli | cicids2018 | -1482 | 3.088e-85 | 3.088e-84 |
| McNemar on decisions at tau* vs distilbert-mnli | drain-iforest | ait | -5233 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | drain-iforest | bgl | -5503 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | drain-iforest | thunderbird | -1509 | 4.539e-192 | 5.447e-191 |
| McNemar on decisions at tau* vs distilbert-mnli | drain-iforest | cicids2018 | -2267 | 6.091e-311 | 7.918e-310 |
| McNemar on decisions at tau* vs distilbert-mnli | tfidf-lr | ait | 2003 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | tfidf-lr | bgl | -320 | 1.003e-23 | 6.017e-23 |
| McNemar on decisions at tau* vs distilbert-mnli | tfidf-lr | thunderbird | 5568 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | tfidf-lr | cicids2018 | 1254 | 4.807e-79 | 4.327e-78 |
| McNemar on decisions at tau* vs distilbert-mnli | distilbert-ft | ait | 1994 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | distilbert-ft | bgl | -543 | 2.788e-55 | 2.23e-54 |
| McNemar on decisions at tau* vs distilbert-mnli | distilbert-ft | thunderbird | 5573 | 0 | 0 |
| McNemar on decisions at tau* vs distilbert-mnli | distilbert-ft | cicids2018 | 865 | 1.761e-30 | 1.233e-29 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | deberta-v3-large-mnli | all | -0.008427 | 0.875 | 1 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | drain-iforest | all | -0.1801 | 0.625 | 1 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | tfidf-lr | all | 0.4469 | 0.125 | 0.5 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | distilbert-ft | all | 0.4407 | 0.25 | 0.75 |

With only 4 datasets the Wilcoxon test cannot reach p<0.05; it is reported for completeness.
