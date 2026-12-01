## Issue #2 - Why the earlier n=50 run reached 34/50

Source: `kv_week13_final.json` (per-victim `top_scan_s1` = the 3 lowest stage-1 TTFTs kept by that run).
Calibration of that run: miss mean 1589.7 +/- 97.5 ms,
partial-hit mean 560.2 ms, T1 = 1011.9 ms.

15 of 16 failed victims accepted a WRONG name at stage 1 whose TTFT was below T1.
Wrong-name probes are cache misses; during calibration misses took ~1590 ms, but for these
victims a miss took only 803-996 ms, i.e. below the fixed threshold. The
server's miss latency drifted downward after calibration (left panel of `fig_a2_calibration_drift.png`;
the last four victims all fail on their first probes), so the one-shot calibration became invalid. Once a
wrong name is accepted, stage 2 cannot succeed.

- victim 21: no wrong-name probe fell below T1 and the true name was not accepted either (124 stage-1 calls = full scan), so the attack fell back to the lowest-TTFT guess, which was wrong.

In the canonical rerun (right panel) miss latency stayed close to its calibration value for the whole run
and 49/50 victims were recovered. Same model, seed, victims
and attack algorithm; the only code changes between the two runs were logging (raw-probe output, recorded
threshold fields), not the attack.

This is a limitation of the attack (fixed one-shot calibration under non-stationary server latency) and is
reported as such.

| victim | name correct | condition correct | stage-1 calls | lowest wrong-name TTFT (ms) | below T1? |
|---|---|---|---|---|---|
| 12 | False | False | 6 | 972.1 | True |
| 16 | False | False | 33 | 954.7 | True |
| 18 | False | False | 1 | 935.0 | True |
| 19 | False | False | 81 | 935.2 | True |
| 21 | False | True | 124 | 1485.3 | False |
| 32 | False | False | 107 | 988.1 | True |
| 33 | False | False | 31 | 972.0 | True |
| 34 | False | False | 26 | 965.4 | True |
| 40 | False | False | 1 | 893.9 | True |
| 41 | False | False | 43 | 894.2 | True |
| 44 | False | False | 14 | 995.7 | True |
| 45 | False | False | 9 | 974.3 | True |
| 46 | False | False | 3 | 870.1 | True |
| 47 | False | False | 1 | 822.1 | True |
| 48 | False | False | 1 | 802.7 | True |
| 49 | False | False | 1 | 803.8 | True |
