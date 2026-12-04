## Issue 9 Table 1 - Detector / policy variants under the same conditions

| Detector / policy | Recall (sensitive benign isolated) | FPR (clean benign isolated) | Sensitive shared | Residual A2 ASR [Wilson 95%] | Hit rate | TTFT p50 / p95 overhead vs D0 | Decision ms (mean) |
|---|---|---|---|---|---|---|---|
| D1 full isolation (no detector) | 1.00 | 1.00 | 0.00 | 0/18 = 0.00 [0.00, 0.18] | 0.00 | +468% / +385% | 0.1 |
| D3 Presidio only, binary isolation | 1.00 | 0.00 | 0.00 | 0/18 = 0.00 [0.00, 0.18] | 0.67 | +84% / +159% | 53.3 |
| P1 Presidio + BART semantic, binary isolation | 1.00 | 1.00 | 0.00 | 0/18 = 0.00 [0.00, 0.18] | 0.00 | +216% / +299% | 2347.7 |
| D4 Presidio risk-adaptive (proposed) | 1.00 | 0.00 | 0.00 | 0/18 = 0.00 [0.00, 0.18] | 0.67 | +111% / +182% | 17.7 |
| D5 risk + behaviour adaptive (proposed) | 1.00 | 0.95 | 0.00 | 1/18 = 0.06 [0.01, 0.26] | 0.29 | +306% / +307% | 18.3 |

Benign columns: PII-free benign workload of run `vllm-20261202-060531-17b69102`, load L0 (30% of requests contain name + email + phone + condition). Residual ASR: live A2 attack, 18 trials per row (`vllm-20261118-183558-892f4bdf`; P1 from `vllm-20261202-060531-17b69102`). D2 (tenant salt) is not a detector variant and is reported in Table IV. Decision time is not included in TTFT; P1's BART judge runs on the CPU. Natural detector errors on this workload are 0 for the Presidio-based variants; detector-specific errors on harder text are in Table 2.
