## Issue 8 Table 1 - Behaviour detector (AB3) on attack and benign traffic

| Workload | n | TPR: trials with ALERT [Wilson 95%] | attacker requests flagged (WARN/ALERT) | benign FPR: clean requests flagged (WARN/ALERT) | median / p95 requests to first restriction | median / p95 requests to first ALERT |
|---|---|---|---|---|---|---|
| attack A2, fast (no wait) | 18 trials | 18/18 = 1.00 [0.82, 1.00] | 0.99 | - | 2 / 2 | 1 / 1 |
| attack A2, slow (3 req/min) | 18 trials | 18/18 = 1.00 [0.82, 1.00] | 0.99 | - | 2 / 2 | 1 / 1 |
| benign, diverse | 620 clean requests / 18 tenant-runs | - | - | 0.98 (ALERT 0.00); tenants flagged 18/18 | first flag at request 1 (median) | - |
| benign, rag_templated | 628 clean requests / 18 tenant-runs | - | - | 0.98 (ALERT 0.04); tenants flagged 18/18 | first flag at request 1 (median) | - |

Source: run `vllm-20261204-064714-71475628` (raw trials.jsonl attacker traces and perf.jsonl). Thresholds WARN >= 0.4, ALERT >= 0.65 (Issue #8 values, not tuned). A flagged benign request is restricted (WARN -> tenant salt) or isolated (ALERT/cooldown).
