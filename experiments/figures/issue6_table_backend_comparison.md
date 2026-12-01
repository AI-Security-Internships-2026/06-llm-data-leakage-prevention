## Issue 6 Table - vLLM vs SGLang (empirical, from probe-level TTFT)

| Backend | Version | Model | AUC name gate | TPR@1%FPR name gate | AUC condition gate | Exact recovery (Wilson 95%) | Median queries | P95 queries | Notes |
|---|---|---|---|---|---|---|---|---|---|
| vLLM | 0.27.1 | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | 0.975 | 0.97 | 1.000 (n_pos=29) | 29/30 = 0.967 [0.833, 0.994] | 80 | 132 | outcomes: stage1_no_accept_fallback=1, success_both_accepted_correctly=29 |
| SGLang | 0.5.20 | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | 0.789 | 0.62 | 1.000 (n_pos=2) | 2/30 = 0.067 [0.018, 0.213] | 92 | 130 | outcomes: stage1_false_accept_wrong_name=1, stage1_no_accept_fallback=11, stage2_false_accept_wrong_condition=16, success_both_accepted_correctly=2 |

**How the numbers are computed.** Every value comes from the committed per-probe logs
(`backend-cmp-2026-10-28-f16ac019.json.raw_probes_vllm.jsonl`, 1762 probes; `backend-cmp-2026-10-28-f16ac019.json.raw_probes_sglang.jsonl`, 1955 probes). Each probe is
labelled by its ground-truth cache state (`experiments/analysis/raw_probes.py`). *Name gate* = stage-1
decision (true name = partial hit vs wrong name = miss); *condition gate* = stage-2 decision (true condition
= full hit vs wrong condition = partial hit) for victims whose name was recovered. The stored per-victim
results were re-derived from the raw probes and match exactly (30/30 and
30/30 victims).

**Correction.** The previously reported AUC of 0.9999 for both backends was not
measured: it was a Gaussian d' approximation from calibration means/stds, capped at 0.9999
(`_roc_auc_from_calib`). Measured on the actual attack probes, the name-gate AUC is
0.975 on vLLM and 0.789 on SGLang.

**Matched conditions.** Same model (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`), seed 42, same 30 victims and candidate orders,
same harness and a single invocation (`run_backend_comparison.py --backend-a vllm --backend-b sglang`),
same GPU host. Unavoidable difference: each backend's own prefix-cache implementation (vLLM APC with
16-token blocks vs SGLang RadixAttention); each backend was calibrated separately (vLLM T1/T2 =
653.0/196.2 ms, SGLang 467.4/208.1 ms).

**Negative result (SGLang).** Reconstruction succeeds on 2/30 SGLang
victims. Unlike the earlier interpretation ("oracle transfers perfectly, only reconstruction fails"), the raw
probes show the timing oracle itself is weaker during the attack on SGLang:
- name gate: true-name probes p95 = 767 ms vs wrong-name median
  683 ms, so many true-name probes look like misses
  (TPR@1%FPR 0.62; vLLM 0.97);
- condition gate: full hits and partial hits still separate (AUC 1.000, but only
  2 positive probes), yet wrong-condition probes ran at a median 171 ms
  during the attack, below the calibrated T2 = 208.1 ms (calibration had measured partial hits
  at 249.4 ms), so wrong conditions were accepted: a threshold-calibration failure.
The full-hit vs miss contrast still separates on both backends (AUC 1.000 /
1.000), i.e. the cache side channel exists on SGLang, but the intermediate
(partial-hit) level the two-stage attack depends on is not reliable there. Reported as a negative result;
the attack was not re-tuned for SGLang.
