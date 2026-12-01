## Table IV - Defense comparison (attack A2)

| defense | ASR k/n (ASR) Wilson95 | risk reduction vs D0 [CI] h p_holm | oracle AUC | TPR@1%FPR | TTFT p50 | p95 | p99 | overhead vs D0 (p50/p95) | throughput | cache hit | isolation frac | decision ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 18/18 (1.00) [0.82,1.00] | - | 1.000 | 1.00 | 221 | 586 | 1007 | 0 | 15.27 | n/a | 0.00 | 0.072 |
| D1 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=4.85e-09 | 0.468 | 0.03 | 1788 | 2230 | 2235 | +709.4% / +280.6% | 2.00 | n/a | 1.00 | 0.082 |
| D2 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=4.85e-09 | 0.183 | 0.03 | 226 | 1089 | 1783 | +2.1% / +85.8% | 9.45 | n/a | 1.00 | 0.090 |
| D3 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=4.85e-09 | 0.133 | 0.00 | 1789 | 2227 | 2233 | +709.9% / +280.0% | 1.99 | n/a | 1.00 | 55.309 |
| D4 | 0/18 (0.00) [0.00,0.18] | 1.00 [0.75,1.00] h=3.14 p_holm=4.85e-09 | 0.300 | 0.00 | 1790 | 2230 | 2234 | +710.3% / +280.5% | 2.00 | n/a | 1.00 | 17.339 |
| D5 | 1/18 (0.06) [0.01,0.26] | 0.94 [0.68,0.99] h=2.67 p_holm=3.35e-08 | 0.377 | 0.02 | 1783 | 2220 | 2228 | +707.0% / +278.8% | 2.00 | n/a | 1.00 | 16.161 |

Security columns are MEASURED end-to-end against a live attack through the defended serving layer (nothing derived). Performance columns: benign workload, load L0. Oracle columns: attacker-side probe phase.
