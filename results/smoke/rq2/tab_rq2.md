**RQ2 risk fusion (LLM subsample; LLM scores averaged over runs)**

| Fuser | n | AUPRC | nDCG@20 | ECE | Brier | Score SD | Fleiss κ | parse rate | distinct scores | AUPRC 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| F0 heuristic (original) | 40 | 0.727 | 0.789 | 0.202 | 0.172 | 0.000 | 1.000 | -- | -- | -- |
| F1 logistic regression | 40 | 0.923 | 0.885 | 0.287 | 0.229 | 0.000 | 1.000 | -- | -- | -- |
| F2 LLM (Qwen3-0.6B) | 40 | 0.500 | 0.497 | 0.300 | 0.340 | 0.000 | -0.008 | 1.000 | 1.000 | [0.362, 0.675] |
| F3 LLM + ATT&CK RAG (Qwen3-0.6B) | 40 | 0.825 | 0.820 | 0.305 | 0.338 | 0.008 | 1.000 | 1.000 | 2.000 | [0.694, 0.922] |

runs=3, temperature=0.7, CTI={'feed': 'simulated', 'coverage': 0.6, 'fp_rate': 0.03, 'seed': 0}
