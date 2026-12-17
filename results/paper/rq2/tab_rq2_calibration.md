**RQ2 calibration methods on test alerts (fitted on dev alerts)**

| Method | n | AUPRC | ECE (15 equal-width) | ECE (15 equal-mass) | Brier |
|---|---|---|---|---|---|
| Detector score (raw) | 9699 | 0.513 | 0.587 | 0.587 | 0.492 |
| Detector + Platt | 9699 | 0.513 | 0.126 | 0.156 | 0.159 |
| Detector + isotonic | 9699 | 0.399 | 0.198 | 0.198 | 0.224 |
| F1 logistic regression | 9699 | 0.513 | 0.210 | 0.219 | 0.179 |
| F1 + isotonic | 9699 | 0.461 | 0.228 | 0.228 | 0.221 |
| F0 heuristic | 9699 | 0.419 | 0.464 | 0.479 | 0.388 |

dev alerts=300 (positives 88); CTI: {'feed': 'simulated', 'coverage': 0.6, 'fp_rate': 0.03, 'seed': 0}
