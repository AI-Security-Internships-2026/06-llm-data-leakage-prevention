## Table IV - Defense comparison (attack A2)

| defense | ASR k/n (ASR) Wilson95 | risk reduction vs D0 [CI] h p_holm | oracle AUC | TPR@1%FPR | TTFT p50 | p95 | p99 | overhead vs D0 (p50/p95) | throughput | cache hit | isolation frac | decision ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 18/18 (1.00) [0.82,1.00] | - | 1.000 | 1.00 | 201 | 304 | 539 | 0 | 20.22 | 0.97 | 0.00 | 0.083 |
| D1 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=5.51e-09 | 0.468 | 0.03 | 1143 | 1475 | 1493 | +467.8% / +385.1% | 3.43 | 0.00 | 1.00 | 0.084 |
| D2 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=5.51e-09 | 0.183 | 0.03 | 211 | 592 | 895 | +4.8% / +94.5% | 13.42 | 0.88 | 1.00 | 0.121 |
| D3 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=5.51e-09 | 0.133 | 0.00 | 369 | 788 | 885 | +83.5% / +159.2% | 8.11 | 0.67 | 0.30 | 53.347 |
| D4 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=5.51e-09 | 0.300 | 0.00 | 425 | 857 | 972 | +111.2% / +181.9% | 8.11 | 0.67 | 0.30 | 17.716 |
| D5 | 1/18 (0.06) [0.01,0.26] | 0.94 [0.68,0.99] h=2.67 p_holm=3.35e-08 | 0.377 | 0.02 | 817 | 1237 | 1455 | +305.8% / +306.6% | 4.63 | 0.29 | 0.97 | 18.339 |
| P1 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=5.51e-09 | 0.409 | 0.02 | 636 | 1215 | 1434 | +215.9% / +299.4% | 0.60 | 0.00 | 1.00 | 2347.654 |

Security columns are MEASURED end-to-end against a live attack through the defended serving layer (nothing derived). Performance columns: benign workload, load L0. Oracle columns: attacker-side probe phase. TTFT excludes the policy decision time, which is reported separately (decision ms). Cache hit = server-wide vLLM prefix-cache hit rate during the perf run (token-level counters). Oracle AUC = attacker's full-hit vs miss probes under that defense; |AUC - 0.5| is the separability. Values far below 0.5 (e.g. under content-based defenses) mean the TTFT difference reflects the defense's decision on the attacker's own probe (probes with a real name are isolated, random-name probes shared), not the victim's cache state. Benign workload documents: realistic. perf phase taken from vllm-20261202-060531-17b69102 (benign_docs=realistic); primary perf discarded (benign_docs=synthetic_tokens) merged supplement vllm-20261202-060531-17b69102: 54 trials, git 1c3dabd9 dirty=False
