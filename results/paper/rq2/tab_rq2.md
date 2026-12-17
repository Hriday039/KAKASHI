**RQ2 risk fusion (LLM subsample; LLM scores averaged over runs)**

| Fuser | n | AUPRC | nDCG@20 | ECE | Brier | Score SD | Fleiss κ |
|---|---|---|---|---|---|---|---|
| F0 heuristic (original) | 400 | 0.692 | 0.761 | 0.301 | 0.296 | 0.000 | 1.000 |
| F1 logistic regression | 400 | 0.721 | 1.000 | 0.208 | 0.249 | 0.000 | 1.000 |

runs=5, temperature=0.7, CTI={'feed': 'simulated', 'coverage': 0.6, 'fp_rate': 0.03, 'seed': 0}
