## Table V - Detector-error propagation

| defense | injected FNR | exact | A2 ASR | Wilson95 | leaked bits | victim isolated | natural sensitive-share rate (FN exposure) | natural clean-isolation rate (FP cost) |
|---|---|---|---|---|---|---|---|---|
| D4 | 0.0 | 0/18 | 0.00 | [0.00,0.18] | 0.00 | 1.00 | 0.00 | 0.00 |
| D4 | 0.1 | 0/18 | 0.00 | [0.00,0.18] | 0.61 | 0.89 | 0.00 | 0.00 |
| D4 | 0.3 | 2/18 | 0.11 | [0.03,0.33] | 2.57 | 0.56 | 0.00 | 0.00 |
| D4 | 0.5 | 3/18 | 0.17 | [0.06,0.39] | 3.91 | 0.56 | 0.00 | 0.00 |
| D4 | 1.0 | 18/18 | 1.00 | [0.82,1.00] | 10.97 | 0.00 | 0.00 | 0.00 |
| D5 | 0.0 | 1/18 | 0.06 | [0.01,0.26] | 1.33 | 1.00 | 0.00 | 0.95 |
| D5 | 0.1 | 0/18 | 0.00 | [0.00,0.18] | 0.48 | 0.89 | 0.00 | 0.95 |
| D5 | 0.3 | 0/18 | 0.00 | [0.00,0.18] | 0.00 | 0.61 | 0.00 | 0.95 |
| D5 | 0.5 | 0/18 | 0.00 | [0.00,0.18] | 0.24 | 0.22 | 0.00 | 0.95 |
| D5 | 1.0 | 0/18 | 0.00 | [0.00,0.18] | 0.24 | 0.00 | 0.00 | 0.95 |

Injected FNR downgrades each detected request to LOW independently (all requests, including attacker probes). Natural columns use the benign workload's ground-truth labels.
