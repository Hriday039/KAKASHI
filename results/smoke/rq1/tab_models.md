**Model ladder**

| Tier | Model | HF checkpoint | Params (B) | Scoring |
|---|---|---|---|---|
| NLI | distilbert-mnli | typeform/distilbert-base-uncased-mnli | 0.066 | entailment prob. |
| NLI | deberta-v3-large-mnli | MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | 0.435 | entailment prob. |
| Qwen3 | qwen3-0.6b | Qwen/Qwen3-0.6B | 0.600 | next-token log-prob |
| Reference | drain-iforest | - | - | anomaly score |
| Reference | tfidf-lr | - | - | softmax (supervised) |
