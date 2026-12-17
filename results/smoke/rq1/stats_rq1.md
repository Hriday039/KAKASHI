**RQ1 significance tests (Holm-corrected)**

| test | model | dataset | stat(b-c) | p | p_holm |
|---|---|---|---|---|---|
| McNemar vs distilbert-mnli | deberta-v3-large-mnli | ait | 570 | 6.656e-124 | 9.984e-123 |
| McNemar vs distilbert-mnli | deberta-v3-large-mnli | bgl | -53 | 3.464e-06 | 3.118e-05 |
| McNemar vs distilbert-mnli | deberta-v3-large-mnli | thunderbird | -587 | 1.323e-165 | 2.382e-164 |
| McNemar vs distilbert-mnli | deberta-v3-large-mnli | cicids2018 | -112 | 1.163e-05 | 8.142e-05 |
| McNemar vs distilbert-mnli | qwen3-0.6b | ait | 566 | 1.374e-89 | 1.924e-88 |
| McNemar vs distilbert-mnli | qwen3-0.6b | bgl | -226 | 3.683e-43 | 4.051e-42 |
| McNemar vs distilbert-mnli | qwen3-0.6b | thunderbird | -585 | 6.546e-155 | 1.113e-153 |
| McNemar vs distilbert-mnli | qwen3-0.6b | cicids2018 | -308 | 8.271e-44 | 1.075e-42 |
| McNemar vs distilbert-mnli | drain-iforest | ait | -13 | 0.0009766 | 0.005859 |
| McNemar vs distilbert-mnli | drain-iforest | bgl | -1030 | 0 | 0 |
| McNemar vs distilbert-mnli | drain-iforest | thunderbird | -470 | 1.346e-133 | 2.154e-132 |
| McNemar vs distilbert-mnli | drain-iforest | cicids2018 | -308 | 8.271e-44 | 1.075e-42 |
| McNemar vs distilbert-mnli | tfidf-lr | ait | 868 | 1.744e-201 | 3.315e-200 |
| McNemar vs distilbert-mnli | tfidf-lr | bgl | 12 | 0.02896 | 0.1448 |
| McNemar vs distilbert-mnli | tfidf-lr | thunderbird | 110 | 1.541e-33 | 1.541e-32 |
| McNemar vs distilbert-mnli | tfidf-lr | cicids2018 | 108 | 5.765e-06 | 4.612e-05 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | deberta-v3-large-mnli | all | 0.2085 | 0.125 | 0.5 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | qwen3-0.6b | all | 0.183 | 0.875 | 1 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | drain-iforest | all | 0.01637 | 0.875 | 1 |
| Wilcoxon AUPRC across datasets vs distilbert-mnli | tfidf-lr | all | 0.1809 | 0.625 | 1 |

With only 4 datasets the Wilcoxon test cannot reach p<0.05; it is reported for completeness.
