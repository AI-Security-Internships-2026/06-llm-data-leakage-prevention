## Table A - Attack comparison

| Attack | N | Exact recovery | ASR | Wilson 95% CI | Median queries | P95 queries | Median time (s) | Source |
|---|---|---|---|---|---|---|---|---|
| A2 two-stage - canonical rerun (raw probes) | 50 | 49/50 | 0.980 | [0.895, 0.996] | 78 | 137 | 31.5 (sum of probe TTFTs) | kv_week13_final_rerun.json.raw_probes.jsonl |
| A2 two-stage - same-setup baseline run (n=30) | 30 | 30/30 | 1.000 | [0.886, 1.000] | 96 | 140 | 52.3 (sum of attacker TTFTs) | final/vllm-20261204-210154-bba89b89/trials.jsonl (seeds [42, 43, 44]) |
| A1 linear scan, early exit - same-setup baseline run (n=30) | 30 | 30/30 | 1.000 | [0.886, 1.000] | 1074 | 2160 | 412.2 (sum of attacker TTFTs) | final/vllm-20261204-210154-bba89b89/trials.jsonl (seeds [42, 43, 44]) |
| A2 two-stage - earlier run (summary only, no raw probes) | 50 | 34/50 | 0.680 | [0.542, 0.792] | 60 | 137 | n/a | kv_week13_final.json |
| A2 two-stage - same-testbed benchmark | 18 | 18/18 | 1.000 | [0.824, 1.000] | 95 | 135 | 47.9 (sum of attacker TTFTs) | final/vllm-20261118-183558-892f4bdf/trials.jsonl (D0, L0, seeds [42, 43, 44]) |
| A1 linear scan, early exit - same-testbed benchmark | 9 | 9/9 | 1.000 | [0.701, 1.000] | 1177 | 2280 | 486.3 (sum of attacker TTFTs) | final/vllm-20261118-183558-892f4bdf/trials.jsonl (D0, L0, seeds [42, 43, 44]) |
| A0 exhaustive enumeration - same-testbed benchmark | 6 | 6/6 | 1.000 | [0.610, 1.000] | 2499 | 2499 | 1023.5 (sum of attacker TTFTs) | final/vllm-20261118-183558-892f4bdf/trials.jsonl (D0, L0, seeds [42, 43, 44]) |

**Main same-setup comparison (run `vllm-20261204-210154-bba89b89`).** A1 and A2 attacked the SAME 30 victims
(same seeds), same model, template and server (`vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35`), no defense. Median
queries 96 (A2) vs 1074 (A1); EERQ = H0/mean(Q) 0.1176 vs
0.0101 bits/query, i.e. A2 is 11.7x more query-efficient.

**Same-testbed benchmark rows.** The last three rows come from one run
(`vllm-20261118-183558-892f4bdf`): same model (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`), same
two-stage template, same vLLM server and flags (`vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16`), same victims per
seed. On this testbed the two-stage attack needs a median of 95
queries vs 1177 for the linear scan
(EERQ = H0/mean(Q): 0.1241 vs
0.0098 bits/query, ratio
12.6x).

**Not included:** `kv_attack_results_50.json` (Week-10 linear baseline, n=50). It used a different
model (`meta-llama/Llama-3.1-8B-Instruct`), a different 17-block template and gave the DOB to the
attacker, so it is not the same setup as the two-stage runs.

**Two n=50 runs.** The canonical rerun (raw probes committed, 49/50) and
the earlier run (34/50) used the same model, seed, victims and attack
algorithm (only logging code changed between them);
the difference is explained in `issue2_failure_analysis.md` (calibration drift).

Time: "sum of probe TTFTs" is model-side time of the logged candidate probes (excludes reseed /
confirmation requests); "sum of attacker TTFTs" covers every attacker request. Both are derived from
the raw logs.
