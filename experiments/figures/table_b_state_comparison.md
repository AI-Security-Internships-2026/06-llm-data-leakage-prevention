## Table B - Cache-state separability (empirical, from raw probes)

| State comparison | n (hit / non-hit) | TTFT median hit (ms) | TTFT median non-hit (ms) | Gap (ms) | ROC-AUC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|---|---|
| Stage-1 name gate: partial hit vs miss | 50 / 2477 | 239.1 | 624.0 | 384.9 | 0.9864 | 0.980 | 0.980 |
| Stage-2 condition gate: full hit vs partial hit | 49 / 511 | 87.7 | 243.7 | 156.0 | 1.0000 | 1.000 | 1.000 |
| Full hit vs miss | 49 / 2497 | 87.7 | 624.0 | 536.3 | 1.0000 | 1.000 | 1.000 |

Computed from individual attack probes in `kv_week13_final_rerun.json.raw_probes.jsonl`, each labelled by its ground-truth cache state (see `experiments/analysis/raw_probes.py`). Gap = difference of medians. Every value is empirical; nothing is derived from means/stds.
