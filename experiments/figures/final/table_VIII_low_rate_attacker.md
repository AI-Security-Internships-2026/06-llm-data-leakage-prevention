## Table VIII - Behaviour detection vs attacker probing rate

| defense | attacker rate | exact | A2 ASR | Wilson95 | trials with ALERT | median first restricted/isolated attacker request | attacker requests isolated | median Q |
|---|---|---|---|---|---|---|---|---|
| AB3 | fast (no wait) | 0/18 | 0.00 | [0.00,0.18] | 1.00 | 2.0 | 0.98 | 151 |
| AB3 | 3 req/min | 0/18 | 0.00 | [0.00,0.18] | 1.00 | 2.0 | 0.98 | 151 |
| D5 | fast (no wait) | 1/18 | 0.06 | [0.01,0.26] | 1.00 | 0.0 | 1.00 | 151 |
| D5 | 3 req/min | 0/18 | 0.00 | [0.00,0.18] | 1.00 | 0.0 | 1.00 | 151 |

No-defense reference: A2 ASR 1.00 ([0.82,1.00]). The slow attacker waits between requests on the defense's virtual clock (the detector sees the slow rate; no wall time is spent). Benign false-alarm cost of the behaviour detector (AB3, benign workload L0): 0.95 of clean requests restricted/isolated, ALERT on 0.03 of benign requests.
