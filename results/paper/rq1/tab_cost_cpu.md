**Detector cost on CPU (1,000 distinct AIT-LDS v2 lines, nothing else running)**

| Model | Latency/line (ms) | Lines/s | Peak RSS (GB) |
|---|---|---|---|
| distilbert-mnli | 30.55 | 32.73 | 1.59 |
| deberta-v3-large-mnli | 273.49 | 3.66 | 3.45 |
| drain-iforest | 0.03 | 32363.24 | 3.45 |
| tfidf-lr | 0.18 | 5513.11 | 3.45 |
| distilbert-ft | 21.78 | 45.91 | 3.45 |

x86_64, 4 cores, torch 2.15.0+cu132, 4 threads
