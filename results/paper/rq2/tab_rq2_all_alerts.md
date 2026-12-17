**RQ2 non-LLM fusers on all alerts**

| Fuser | n | AUPRC | nDCG@20 | ECE | Brier |
|---|---|---|---|---|---|
| F0 heuristic (original) | 9699 | 0.419 | 0.544 | 0.464 | 0.388 |
| F1 logistic regression | 9699 | 0.513 | 1.000 | 0.210 | 0.179 |

CTI: {'feed': 'simulated', 'coverage': 0.6, 'fp_rate': 0.03, 'seed': 0}
