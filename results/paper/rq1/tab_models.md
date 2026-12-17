**Model ladder**

| Tier | Model | HF checkpoint | Params (B) | Scoring |
|---|---|---|---|---|
| NLI | distilbert-mnli | typeform/distilbert-base-uncased-mnli | 0.066 | entailment prob. |
| NLI | deberta-v3-large-mnli | MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | 0.435 | entailment prob. |
| Reference | drain-iforest | - | - | anomaly score |
| Reference | tfidf-lr | - | - | softmax (supervised) |
| Reference | distilbert-ft | distilbert-base-uncased | 0.066 | softmax (supervised) |
