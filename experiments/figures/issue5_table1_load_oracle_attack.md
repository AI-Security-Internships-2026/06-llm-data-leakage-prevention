## Issue 5 Table 1 - Oracle quality and attack success by load

| Load | Tenants | Victims | AUC (calib hit vs miss) | TPR@1%FPR | TPR@5%FPR | AUC (attack name gate) | TPR@1%FPR (name gate) | Exact recovery [Wilson 95%] | Median / P95 queries | Victim outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 0 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 30/30 = 1.00 [0.89, 1.00] | 80 / 134 | success_both_accepted_correctly=30 |
| L1 | 2 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 30/30 = 1.00 [0.89, 1.00] | 74 / 127 | success_both_accepted_correctly=30 |
| L2 | 5 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 30/30 = 1.00 [0.89, 1.00] | 75 / 123 | success_both_accepted_correctly=30 |
| L3 | 10 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 30/30 = 1.00 [0.89, 1.00] | 88 / 135 | success_both_accepted_correctly=30 |
| L4 | 20 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 29/30 = 0.97 [0.83, 0.99] | 86 / 128 | stage2_no_accept_fallback=1, success_both_accepted_correctly=29 |

Source: `load-test-2026-12-02-64b4293c.json` + per-level raw probe logs (all empirical). Calibration samples = controlled full-hit / partial / miss requests measured at that load; attack probes = every stage-1 probe, labelled by ground truth. Thresholds were calibrated once per level and never re-tuned per victim.
