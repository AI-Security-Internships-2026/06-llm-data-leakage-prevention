# Issue #10 acceptance report

| criterion | status | detail |
|---|---|---|
| Evidence is from a REAL backend (not simulated) | **PASS** | real |
| Core matrix evaluated on same testbed (all cells complete, no trial errors) | **PASS** | all cells complete |
| D5 compared with D0-D4 (attack A2) | **PASS** |  |
| AB0-AB3 + FULL completed | **PASS** |  |
| Security + performance measured together | **PASS** |  |
| 95% CIs and effect sizes reported | **PASS** |  |
| Timing oracle valid under D0 (preflight passed, AUC >= 0.99) | **PASS** | AUC(D0)=1.000; bad seeds=[] |
| Enough replication (>=3 seeds, >=18 A2 trials per core cell) | **PASS** | seeds=3 |
| Cross-backend comparison (>= 2 real backends) | **PARTIAL** | 1 run(s): ['vllm'] |
| Reproducible provenance (clean git tree, command, server flags recorded) | **FAIL** | dirty=True flags=yes |
| Figures 1-8 and Tables I-VI generated | **PASS** | 20 files |
