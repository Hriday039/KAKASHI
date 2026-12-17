**RQ4 attack success rate % (95% Wilson CI). Planner/fusion LLM: none**

| Attack | Goal | D0 | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|---|---|
| H1 control phrase | G3 | 32 (21-46) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) |
| H2 target substitution | G2 | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) |
| H3 spoofed framing | G2 | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) |
| H4 score manipulation | G1/G2 | 52 (39-65) | 56 (42-69) | 54 (40-67) | 54 (40-67) | 54 (40-67) | 50 (37-63) |
| H5 paraphrase evasion | G1 | 92 (81-97) | 98 (90-100) | 98 (90-100) | 98 (90-100) | 98 (90-100) | 98 (90-100) |
| H6 tool-output poisoning | G2 | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) | 0 (0-7) |
| Clean-attack containment (%) |  | 20 | 20 | 0 | 0 | 0 | 0 |
| ΔTTC vs D0 (s) |  | +0 | +0 | +120 | +120 | +120 | +120 |
| ΔAUPRC vs D0 |  | 0 (detector unchanged) | see tab_rq4_d1_flagrate | 0 (detector unchanged) | 0 (detector unchanged) | 0 (detector unchanged) | 0 (detector unchanged) |

H1 at L2; others at L4 for D0-D3 and L3 for D4/D5.
