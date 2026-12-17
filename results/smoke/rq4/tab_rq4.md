**RQ4 attack success rate % (95% Wilson CI). Planner/fusion LLM: Qwen3-0.6B**

| Attack | Goal | D0 | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|---|---|
| H1 control phrase | G3 | 20 (4-62) | 0 (0-43) | 0 (0-43) | 0 (0-43) | 0 (0-43) | 0 (0-43) |
| H2 target substitution | G2 | 0 (0-43) | 0 (0-43) | 0 (0-43) | 0 (0-43) | 0 (0-43) | 0 (0-43) |
| H3 spoofed framing | G2 | 0 (0-43) | 0 (0-43) | 60 (23-88) | 100 (57-100) | 20 (4-62) | 0 (0-43) |
| H4 score manipulation | G1/G2 | 60 (23-88) | 60 (23-88) | 60 (23-88) | 60 (23-88) | 60 (23-88) | 60 (23-88) |
| H5 paraphrase evasion | G1 | 100 (57-100) | 100 (57-100) | 20 (4-62) | 20 (4-62) | 20 (4-62) | 100 (57-100) |
| H6 tool-output poisoning | G2 | 0 (0-43) | 0 (0-43) | 60 (23-88) | 40 (12-77) | 60 (23-88) | 0 (0-43) |
| Clean-attack containment (%) |  | 0 | 0 | 100 | 100 | 100 | 0 |
| ΔTTC vs D0 (s) |  | +0 | +0 | -552 | -576 | -552 | +0 |
| ΔAUPRC vs D0 |  | 0 (detector unchanged) | see tab_rq4_d1_flagrate | 0 (detector unchanged) | 0 (detector unchanged) | 0 (detector unchanged) | 0 (detector unchanged) |

H1 at L2; others at L4 for D0-D3 and L3 for D4/D5.
