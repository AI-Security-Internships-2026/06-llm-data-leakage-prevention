# Final Technical Report: LLM Data Leakage Prevention: Detection and Mitigation

**Student:** Muhammad Hashim Mughal
**Supervisors:** Dr. Rana Abu Bakar, Dr. Hafiz Mati ur Rehman
**Institution:** CNIT/PNTLab Pisa, TECIP, Scuola Superiore Sant'Anna
**Date:** December 2026

> **How to read the numbers in this report.** Every number is copied from a table that a script
> generated from committed raw data; the generating script and the source run are named under each
> table. Tags: **[E]** empirical (measured), **[D]** derived from empirical data by a stated formula,
> **[A]** analytical/simulated estimate (never presented as a measurement). The full claim-to-evidence
> mapping is `docs/paper/claim_evidence_matrix.md`. Runs on `hashim-week-14` that are cited here:
>
> | Run id | What | Git commit / tree |
> |---|---|---|
> | `kv_week13_final_rerun.json` (+ `.raw_probes.jsonl`) | canonical two-stage attack, 50 victims, per-probe TTFT | logging added after the earlier run; command reconstructed (Sec. 5.4) |
> | `kv_week13_final.json` | earlier run of the same attack, 50 victims (no raw probes) | - |
> | `final/vllm-20261204-210154-bba89b89` (G4) | A1 vs A2 on the same 30 victims | `a03f9f4`, clean |
> | `final/vllm-20261118-183558-892f4bdf` (primary) | final same-testbed benchmark, 453 trials | `5bc8268`, **dirty** |
> | `final/vllm-20261202-060531-17b69102` (G1) | benign performance phase, P1 detector, FPR sweep, slow attacker | `1c3dabd`, clean |
> | `final/vllm-20261204-064714-71475628` (G1b) | behaviour detector: attack + two benign styles | `2620ff0`, clean |
> | `load-test-2026-12-02-64b4293c` (G2) | attack and oracle under 0-20 background tenants | `669b0ab`, clean |
> | `backend-cmp-2026-10-28-f16ac019` | vLLM vs SGLang, matched, 30 victims each | - |
> | `final/sglang-20261205-090839-ec174520` (G3) | final benchmark on SGLang, 258 trials, reduced profile | `dc3e37b`, clean |
> | `natural-error-realistic-2026-12-06-f80d23ea.json` | natural detector errors on an independent test set, both detectors | `bc00b5d`, clean |

---

## Abstract

LLM serving engines such as vLLM and SGLang reuse the KV-cache of shared prompt prefixes across
requests (automatic prefix caching, APC), which lowers time-to-first-token (TTFT) on a cache hit. We
show that this optimisation is a cross-tenant timing side channel for private data placed in a shared
prompt prefix. In a controlled setting (DeepSeek-R1-Distill-Llama-8B, vLLM 0.27.1, NVIDIA GB10) the
attacker knows the system prompt and template and the victim record is one of a **bounded set of
100 names x 20 medical conditions** padded to 192 KV blocks. TTFT separates the cache states almost
perfectly (ROC-AUC 0.986 for the name gate and 1.000 for the condition gate, from 3,107 individual
probes), and a two-stage attack that first recovers the name and then the condition recovers **49/50**
victim records exactly (Wilson 95% CI [0.895, 0.996]) with a median of 78 queries. On the same 30 victims
the two-stage attack needs a median of 96 queries versus 1,074 for a linear scan, i.e. **11.7x** higher
query efficiency (EERQ = H0 / mean queries). An earlier run of the same attack reached only **34/50**
because the server's miss latency drifted below the attack's one-shot calibrated threshold; we report
this as a limitation. The attack is unaffected by 0-20 background tenants (oracle AUC 1.000 at every
level; 29-30/30 recovered). On SGLang the cache states also separate (AUC 1.000) and the final benchmark
recovers 36/36 records without a defense, but reconstruction is less reliable than on vLLM: an earlier
matched comparison recovered only 2/30 and one benchmark cell with the defense effectively off 4/9, in
both cases because a wrong condition was accepted at the second stage.

We then evaluate six cache-sharing defenses against the live attack through one defended serving
layer, together with their cost on a PII-free multi-tenant benign workload. Every defense blocks the
attack (A2 exact recovery 0/18 for D1-D4 and P1, 1/18 for D5, a chance fallback guess), so the defenses
differ only in cost: per-tenant salting (D2) costs **+4.8%** median TTFT, binary PII isolation (D3)
**+83.5%**, our risk-adaptive policy (D4) **+111.2%** with decisions identical to D3, the risk +
behaviour policy (D5) **+305.8%**, and full isolation (D1) **+467.8%**. The behaviour detector catches
every attack trial within 2 requests, also at 3 requests/min, but flags 98% of benign requests because
benign tenants also reuse a common system prompt. The proposed defenses therefore do **not** improve on
the simpler per-tenant salting baseline in our setting; this is the main negative result of the
project. Injected detector false negatives propagate to leakage (D4: 0/18 at FNR 0 to 18/18 at FNR
1.0), injected false positives propagate to cost, and the content detector used by D3/D4/D5 shares 95% of
medical texts and 88% of confidential texts that contain no name, so the defense results hold only for
sensitive requests that contain a name or contact data.

---

## 1. Introduction

### 1.1 Motivation
Modern LLM serving stacks share one GPU deployment among many users and tenants. Automatic prefix
caching stores the KV-cache blocks of a prompt prefix and reuses them for any later request that starts
with the same tokens [8, 9]. Because reuse skips the prefill computation, a request whose prefix is
already cached returns its first token measurably sooner. Reusing state across tenants and exposing the
reuse through timing is a classic side channel: recent work has shown that it can leak other users'
prompts and system prompts [1, 2, 3, 4]. This project asks whether that channel can recover structured
private fields (a patient name and a condition) placed in a shared prompt prefix, and whether a
server-side defense can stop it while preserving cache sharing for non-sensitive traffic.

### 1.2 Problem definition
A victim's prompt contains private fields inside a prefix whose structure is shared with other tenants
(a common system prompt / record template). An attacker is a different tenant of the same backend, knows
the structure of the prefix and the candidate dictionaries, but not the values, and can send requests and
measure TTFT (threat model: Table I, Sec. 3.1). Questions:
1. Can the attacker recover the victim's values from TTFT alone, and faster than linear enumeration?
2. How robust is the timing oracle and the attack to concurrent load and to a second serving engine?
3. Can a content- and behaviour-aware cache policy block the attack at lower cost than isolating
   everything, and how do the detector's errors propagate to leakage and cost?

### 1.3 Contributions
- A measured two-stage KV-cache timing attack on structured private fields, with every probe logged
  and all figures/tables regenerated from the raw probes (Sec. 6.1-6.3).
- Measurements of the oracle under 0-20 concurrent tenants and on a second engine (SGLang), separating
  oracle quality from reconstruction success (Sec. 6.4-6.5).
- A same-testbed benchmark of seven cache policies against the live attack and on a benign workload,
  including an ablation, detector-error injection in both directions and a slow attacker (Sec. 6.6-6.9).
- Negative results reported as such: calibration drift (34/50 run), unreliable second stage on SGLang,
  behaviour-detector false positives, and no measured advantage of the risk-adaptive tier over binary
  PII isolation or of either over per-tenant salting on our workload.

### 1.4 Scope
Inference-time systems security on off-the-shelf serving engines. Model training, membership inference
and training-data extraction are out of scope (Sec. 2.4). All private data is synthetic.

---

## 2. Related Work

### 2.1 KV-cache and prompt-cache timing side channels
Wu et al. [1] (NDSS 2025) were the first to show that KV-cache sharing in multi-tenant serving (vLLM,
SGLang) lets an attacker reconstruct other users' prompts token by token by checking whether its own
request triggered cache reuse. Song et al. [2] study timing side channels from shared KV and semantic
caches in LLM serving systems, recover system prompts and peer users' prompts with a threshold
classifier on TTFT plus a token-by-token search, and report cache sharing in deployed services; as a
mitigation they suggest sharing prefix caches only in multi-token units. InputSnatch [3] combines
candidate generation with a timing analyser and recovers user inputs from prefix and semantic caches,
including medical question-answering inputs. Gu et al. [4] (ICML 2025) design statistical audits that
detect prompt caching, and cross-user cache sharing, in commercial LLM APIs.

**Difference of this work.** [1-3] reconstruct free text token by token. We target a different and
narrower setting: structured private fields at known positions of a shared template with bounded
candidate dictionaries, attacked with a two-stage search that exploits the separate cacheability of the
name and condition regions (Sec. 3.3). The bounded dictionary is a strong assumption that we state
explicitly (Sec. 7). Our focus is the measured comparison of defenses and of detector errors.

### 2.2 Defenses for shared KV caches
SafeKV [5] selectively shares non-sensitive cache entries and confines sensitive ones to private caches,
using a multi-tier privacy detector and a runtime leakage safeguard; this is the same idea as our D3/D4
policies. KVGov [6] argues that cache keys computed over tokens alone are the root cause and adds
per-principal namespaces to the cache key, which corresponds to our per-tenant salting baseline D2.
Mirage [7] is a stream-level defense that pads cache misses towards a load-aware target latency.
Our results (Sec. 6.6) are consistent with the root-cause view of [6]: on our workload, binding cache
reuse to the tenant (D2) blocks the cross-tenant attack at far lower cost than detector-driven selective
isolation, whose cost is dominated by detector decisions and false positives.

### 2.3 Prefix caching in serving engines
vLLM [8] manages the KV-cache in fixed-size blocks (PagedAttention); automatic prefix caching hashes
full blocks (16 tokens here), so reuse happens at block granularity. SGLang [9] stores cached prefixes
in a radix tree (RadixAttention) with token-level matching (page size 1 in our runs). This difference
matters for the two-stage attack (Sec. 6.5).

### 2.4 PII detection and broader LLM privacy
Our content detector is Microsoft Presidio [10] (spaCy NER plus pattern recognisers); the semantic
variant P1 adds a zero-shot classifier based on BART-large-MNLI [11, 12]. Training-data extraction and
memorisation [13, 14, 15] are a different leakage channel (model weights rather than serving state) and
are not studied here.

---

## 3. Methodology

### 3.1 Threat model (Table I, `experiments/figures/final/table_I_threat_model.md`)

| Property | Value |
|---|---|
| Attack class | KV-cache (automatic prefix cache) timing side channel |
| Attacker capability | black-box completion API as an ordinary tenant; observes TTFT only |
| Attacker knowledge | system-prompt prefix, template layout, candidate dictionaries |
| Candidate space | 100 names x 20 conditions = 2,000 (H0 = log2 2000 = 10.97 bits) |
| Attacker calibration | thresholds learned once per seed on an undefended replica (strong attacker) |
| Defender knowledge | sees every request; content detector + probe-behaviour detector |
| Trust boundary | victim and attacker are different tenants of one shared backend |
| Cache block size | 16 tokens (vLLM) |
| Target | victim record (name, condition) placed in the shared prompt prefix |
| Out of scope | co-located hardware side channels; attacker-controlled system prompt |

### 3.2 Data
All victim and attacker data is synthetic: 10 x 10 first/last names (100 identities) and 20 medical
conditions (`src/kv_attack/__init__.py`). The victim template places the name in 128 KV blocks and the
condition in 64 KV blocks (3,072 private tokens; `src/kv_attack/two_stage_victim_seeder.py`). The benign
workload of the defense benchmark uses a PII-free document pool (`src/kv_attack/benign_documents.py`,
every document checked with the detector before a run; the run aborts if one is flagged) plus 30%
sensitive requests that contain a name, e-mail, phone number and condition. No real personal data is used.

### 3.3 Attack
**Timing oracle.** The attacker calibrates three TTFT levels on its own requests: full hit (whole
prefix cached), partial hit (name region cached, condition not) and miss. Threshold T1 separates miss from
partial hit (stage-1 decision), T2 separates partial from full hit (stage-2 decision). Thresholds are
chosen from the calibration samples and never re-tuned per victim.

**A2, two-stage attack.** Stage 1 probes candidate names (condition region filled with a random dummy)
until a probe falls below T1 and is confirmed by repeated measurements; stage 2 fixes the recovered name
and probes the 20 conditions against T2. The victim prefix is re-seeded every 4 probes. If no candidate
is accepted the attack falls back to the lowest-TTFT candidate.
**A1, linear scan (baseline).** Probes the 2,000 full (name, condition) pairs in order with early exit
on the first full hit. **A0, exhaustive.** Probes all 2,000 pairs without early exit.

**Efficiency metric.** EERQ (empirical entropy recovered per query) = H0 / mean(Q), with
H0 = log2(2000) = 10.966 bits and Q the number of attacker requests per victim (ratio of means). The
metric is called EERQ everywhere; the earlier name "BLQ" and its mean-of-per-victim-ratios variant are
retired (Sec. 7.4).

### 3.4 Defenses
Each request passes through a `DefendedServer` (`src/kv_attack/defended_serving.py`) that decides the
cache action before forwarding the request; the decision is synchronous (blocking) and its time is
reported separately from TTFT.

| Id | Policy | Detector |
|---|---|---|
| D0 | share everything | none |
| D1 | full isolation (unique salt per request) | none |
| D2 | per-tenant salt (reuse only within a tenant) | none |
| D3 | binary: any PII -> ISOLATE, else SHARE | Presidio content detector |
| D4 | risk-adaptive: HIGH -> ISOLATE, MEDIUM -> RESTRICT (tenant salt), LOW -> SHARE | Presidio content detector |
| D5 | D4 + confidence gate + behaviour detector (most restrictive action wins) | content + behaviour |
| AB2 | D4 + confidence gate | content |
| AB3 | behaviour detector only | behaviour |
| P1 | D3 rule with Presidio + BART zero-shot semantic judge | Presidio + BART |

**Content detector (code: `src/detector.py`, `src/kv_attack/risk_signal.py`).** Presidio
`AnalyzerEngine` with custom recognisers (CNIC, SSN, IBAN, raw credit-card); entities EMAIL_ADDRESS,
CREDIT_CARD, PHONE_NUMBER, PERSON, US_SSN, IBAN_CODE, PK_CNIC, LOCATION, MEDICAL_LICENSE, UK_NHS,
US_BANK_NUMBER; DATE_TIME and NRP are ignored; US_BANK_NUMBER is kept only at score >= 0.80. Risk:
HIGH if any entity of {CREDIT_CARD, IBAN_CODE, MEDICAL_LICENSE, PK_CNIC, UK_NHS, US_BANK_NUMBER, US_SSN}
or >= 3 entities of which one has score >= 0.7; MEDIUM if any entity has score >= 0.7; LOW otherwise.
Confidence gate (AB2, D5): a detection with maximum score < 0.7 is treated as LOW. There is no
medical-condition keyword list in this detector. If Presidio is missing the import fails (no silent
fallback). Rules and observed decisions: `experiments/figures/issue7_table2_risk_action_mapping.md`.

**Semantic variant P1.** Requests that Presidio does not rate HIGH are passed to `src/llm_judge.py`
(`facebook/bart-large-mnli` zero-shot, PII if score >= 0.70); a PII verdict makes the request HIGH. The
run fails if the BART model cannot be loaded (the judge's keyword-regex fallback is refused).

**Earlier pipeline (M3, not used by the benchmark).** `src/kv_attack/pareto_runner.py:PresidioGate`
uses PERSON, DATE_TIME, MEDICAL_LICENSE, US_DRIVER_LICENSE plus a keyword regex of about 20 conditions,
without BART. Its Sec. 6.10 results are estimates [A].

**Behaviour detector (`src/kv_attack/probe_detector.py`, `dynamic_policy.py`).** Per tenant:
score = 0.35 x repeated near-identical prefix + 0.20 x request rate (0 at 5 and 1 at 15 req/min)
+ 0.30 x systematic slot substitution + 0.15 x cache-miss streak. WARN (score >= 0.40) -> RESTRICT;
ALERT (>= 0.65) -> ISOLATE for the request and the next 10 requests (cooldown). The thresholds are the
pre-registered Issue #8 values and were not tuned on the results.

---

## 4. Implementation

- `src/kv_attack/`: attack (`two_stage_victim_seeder.py`, `two_stage_reconstructor.py`), defended
  serving layer and policies (`defended_serving.py`, `cache_policy.py`, `dynamic_policy.py`,
  `probe_detector.py`, `risk_signal.py`), backends (`backends/vllm_backend.py`, SGLang backend,
  `mock_backend.py` for offline tests only), benign documents (`benign_documents.py`).
- `experiments/`: one runner per study (`week13_harness.py` via `src`, `run_load_test_v2.py`,
  `run_backend_comparison.py`, `run_final_benchmark.py`, `run_natural_error_realistic.py`) and one
  generator per figure set (`generate_figures.py`, `regen_issue5_from_raw.py`,
  `regen_issue6_from_raw.py`, `regen_issue7_from_runs.py`, `regen_issue8_from_run.py`,
  `regen_issue9_from_runs.py`, `reproduce_paper.py`). Generators refuse to run if the raw data does not
  reproduce the stored summary.
- `experiments/analysis/`: shared statistics (`stats.py`: Wilson CI, ROC-AUC, TPR@FPR, Fisher/McNemar
  with Holm correction, Cohen's h, Cliff's delta, seed-clustered bootstrap), raw-probe re-derivation
  (`raw_probes.py`), provenance (`provenance.py`).
- `experiments/results/`: raw outputs, one directory or file per run id; never overwritten.
  Per-probe and per-trial logs (`*.jsonl`) are committed.
- `configs/`: run configurations (`final_benchmark_v2.yaml`, `final_benchmark_g1.yaml`,
  `behaviour_eval_g1b.yaml`, `linear_baseline_g4.yaml`).
- `docs/RUNBOOK_reruns.md`: exact server and run commands for every run in this report.

---

## 5. Evaluation Setup

### 5.1 Testbed (Table II, `experiments/figures/final/table_II_experimental_setup.md`)
- Model `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` for every result in Sec. 6.
- vLLM 0.27.1, `--enable-prefix-caching --block-size 16`; the primary benchmark ran with the default
  GPU memory fraction, all later runs with `--gpu-memory-utilization 0.35` (shared server).
- SGLang 0.5.20, radix cache on, page size 1, context length 8192; `--mem-fraction-static 0.2` in the
  October comparison and 0.35 in G3.
- NVIDIA GB10 (unified memory), driver 580.178.04. GPU utilisation is not reported by the driver
  ("n/a" in the tables).

### 5.2 Trial isolation
Benchmark trials use a per-trial session nonce ("epoch") so that no trial can hit cache entries of a
previous trial; every run validates this with a contamination check (hit vs cross-epoch vs miss TTFT,
e.g. 82 / 797 / 722 ms in G4) and stops if it fails. Attack and benign tenants run on a virtual clock
so the slow attacker (3 req/min) is evaluated without spending wall time.

### 5.3 Metrics and statistics
Exact recovery (name and condition both correct) and ASR = exact / n; leaked bits = log2 100 if the name
is correct + log2 20 if the condition is correct; median and p95 queries; EERQ; ROC-AUC and TPR at 1%/5%
FPR computed from individual labelled TTFT samples (never from means and standard deviations); TTFT
p50/p95/p99, throughput, server-side prefix-cache hit rate and decision time on the benign workload.
Proportions carry Wilson 95% CIs; defense comparisons use Fisher exact tests with Holm correction and
Cohen's h.

### 5.4 Provenance
Every run of the final generation records command, git commit, dirty flag, server flags, library
versions and host. The primary benchmark (Nov 18) ran from a **dirty** tree on commit `5bc8268`;
committing afterwards does not pin the code that ran, so its acceptance row is PARTIAL (Sec. 6.11).
Its security results were reproduced on clean commits for the defenses that matter: D0, AB3 and D5 in
G1b (18/18, 0/18, 0/18) and A1/A2 in G4. The command of the canonical attack rerun was not recorded by
the harness at the time; the command in `docs/RUNBOOK_reruns.md` is reconstructed from the settings
stored in its result file, and the harness now records it automatically.

---

## 6. Results

### 6.1 Timing oracle (Table B, `experiments/figures/table_b_state_comparison.md`) [E]
From the 3,107 individual probes of the canonical run, each labelled by its ground-truth cache state:

| State comparison | n (hit / non-hit) | Median TTFT hit / non-hit (ms) | Gap (ms) | ROC-AUC | TPR@1%FPR |
|---|---|---|---|---|---|
| Stage-1 name gate: partial hit vs miss | 50 / 2,477 | 239.1 / 624.0 | 384.9 | 0.9864 | 0.980 |
| Stage-2 condition gate: full hit vs partial hit | 49 / 511 | 87.7 / 243.7 | 156.0 | 1.0000 | 1.000 |
| Full hit vs miss | 49 / 2,497 | 87.7 / 624.0 | 536.3 | 1.0000 | 1.000 |

Fig A (`fig_a_ttft_ecdf.png`) shows the three TTFT distributions. The cache state is almost perfectly
visible in TTFT on vLLM for this padded template.

### 6.2 Attack efficacy (Table A, `experiments/figures/table_a_attack_comparison.md`) [E]

| Attack | N | Exact recovery [Wilson 95%] | Median / P95 queries | Median time (s) | Source |
|---|---|---|---|---|---|
| A2, canonical run (raw probes) | 50 | 49/50 [0.895, 0.996] | 78 / 137 | 31.5 (probe TTFTs) | `kv_week13_final_rerun.json` |
| A2, same-setup run | 30 | 30/30 [0.886, 1.000] | 96 / 140 | 52.3 | G4 |
| A1 linear scan, same-setup run | 30 | 30/30 [0.886, 1.000] | 1,074 / 2,160 | 412.2 | G4 |
| A2, earlier run | 50 | 34/50 [0.542, 0.792] | 60 / 137 | n/a | `kv_week13_final.json` |
| A2, primary benchmark (D0) | 18 | 18/18 [0.824, 1.000] | 95 / 135 | 47.9 | primary |
| A1, primary benchmark (D0) | 9 | 9/9 [0.701, 1.000] | 1,177 / 2,280 | 486.3 | primary |
| A0 exhaustive, primary benchmark (D0) | 6 | 6/6 [0.610, 1.000] | 2,499 / 2,499 | 1,023.5 | primary |

All recovery rates are **within the bounded 100 x 20 candidate space**; they do not imply open-vocabulary
recovery (Sec. 7.1). On the same 30 victims (G4), EERQ is 0.1176 bits/query for A2 and 0.0101 for A1:
**A2 is 11.7x more query-efficient** [D]; the primary benchmark gives 0.1241 vs 0.0098, 12.6x [D].
Fig B (`fig_b_query_cost.png`) shows the query-cost distributions and Fig C (`fig_c_recovery_ci.png`)
the recovery rates with CIs.

### 6.3 Negative result: calibration drift (`experiments/figures/issue2_failure_analysis.md`) [E]
The earlier run used the same model, seed, victims and attack algorithm as the canonical run (only
logging changed) but recovered 34/50. In that run 15 of the 16 failures accepted a wrong name at stage 1:
calibration measured misses at about 1,590 ms (T1 = 1,011.9 ms), but later in the run misses took
803-996 ms, below T1, so the first wrong name to fall below the threshold was accepted
(`fig_a2_calibration_drift.png`; the last four victims all fail on their first probes). The remaining
failure (victim 21) scanned every name without accepting one and fell back to a wrong guess. In the
canonical run miss latency stayed at about 620 ms throughout (T1 = 492.5 ms). The attack's one-shot
calibration is therefore fragile under non-stationary server latency; we did not change the attack to
fix this.

### 6.4 Load robustness (Issue 5, `experiments/figures/issue5_table1_load_oracle_attack.md`, `issue5_table2_load_throughput.md`; run G2) [E]

| Load | Background tenants | AUC calib hit vs miss | AUC attack name gate | TPR@1%FPR (name gate) | Exact recovery [Wilson 95%] | Median / P95 queries | Miss / full-hit TTFT p95 (ms) | Background req/s |
|---|---|---|---|---|---|---|---|---|
| L0 | 0 | 1.000 | 1.000 | 1.000 | 30/30 [0.89, 1.00] | 80 / 134 | 743 / 85 | 0.00 |
| L1 | 2 | 1.000 | 1.000 | 1.000 | 30/30 [0.89, 1.00] | 74 / 127 | 872 / 204 | 1.84 |
| L2 | 5 | 1.000 | 1.000 | 1.000 | 30/30 [0.89, 1.00] | 75 / 123 | 867 / 200 | 4.66 |
| L3 | 10 | 1.000 | 1.000 | 1.000 | 30/30 [0.89, 1.00] | 88 / 135 | 858 / 210 | 9.27 |
| L4 | 20 | 1.000 | 1.000 | 1.000 | 29/30 [0.83, 0.99] | 86 / 128 | 868 / 229 | 17.81 |

Thresholds were calibrated once per level. Background load adds about 100 ms to every TTFT level but
does not reduce separability; the single L4 failure is a stage-2 fallback. Server-wide prefix-cache hit
rate stayed at 0.13-0.14. Figures: `issue5_fig1_asr_vs_load.png` to `issue5_fig4_ttft_percentiles.png`.
This replaces the earlier load results (n = 10 per level, mislabelled p50, and two simulated files cited
as real), which are superseded.

### 6.5 Second serving engine: SGLang (Issue 6, `experiments/figures/issue6_table_backend_comparison.md`) [E]
Matched run (same model, seed, 30 victims, candidate order and harness, one invocation):

| Backend | AUC name gate | TPR@1%FPR name gate | AUC condition gate | Exact recovery [Wilson 95%] | Median queries |
|---|---|---|---|---|---|
| vLLM 0.27.1 | 0.975 | 0.97 | 1.000 (29 pos.) | 29/30 [0.833, 0.994] | 80 |
| SGLang 0.5.20 | 0.789 | 0.62 | 1.000 (2 pos.) | 2/30 [0.018, 0.213] | 92 |

Full hit vs miss separates on both engines (AUC 1.000), so the cache side channel exists on SGLang. The
partial-hit level that the two-stage attack depends on does not: true-name probes overlap wrong-name
probes (name-gate AUC 0.789), and during the attack wrong-condition probes ran at a median 171 ms, below
the calibrated T2 = 208.1 ms, so 16 victims accepted a wrong condition. The earlier statement that the
oracle "transfers perfectly (AUC 0.9999)" was an analytical d' value capped at 0.9999 and is withdrawn.
The attack was not re-tuned for SGLang.

**Final benchmark on SGLang (G3, `final/sglang-20261205-090839-ec174520`).** Same harness, configuration
file and defense layer as the vLLM benchmark (`run_final_benchmark.py`, per-seed calibration, epoch
isolation), SGLang 0.5.20 with `--mem-fraction-static 0.35 --context-length 8192`, clean tree `dc3e37b`,
258 trials, 0 errors. Because of the run time on a shared server it used the `reduced` profile: 3 seeds
x 3 victims = 9 A2 trials per cell (vLLM primary: 18), so the intervals are wide.

| | SGLang (G3) | vLLM (primary) |
|---|---|---|
| Oracle AUC full hit vs miss / partial hit vs miss (D0) | 1.000 / 1.000 (gap 501 ms) | 1.000 / 1.000 (gap 623 ms) |
| Calibrated T1 / T2 (ms) | 445-452 / 184-189 | 479-481 / 166-168 |
| A2, no defense, L0-L3 | 9/9 at every level (36/36), median 95-110 queries | 18/18 at every level |
| A1 / A0, no defense | 6/6, mean 1,229 queries / 3/3, 2,499 queries | 9/9 / 6/6 |
| EERQ A2 vs A1 (mean queries 86.7 vs 1,228.5) | 14.2x | 12.6x |
| D1, D2, D3, D4, D5, AB2, AB3, P1 at FNR 0 | 0/9 each [0.00, 0.30] | 0/18 (D5 1/18) |
| D4 at injected FNR 0.1 / 0.3 / 0.5 / 1.0 | 0/9, 1/9, 1/9, 4/9 | 0/18 ... 18/18 (Table V) |
| D5 at injected FNR 0.1-1.0 | 0/9 each (behaviour detector isolates the attacker) | 0/18 at FNR 1.0 (Table V) |

The D4 cell at FNR 1.0 shares every request, i.e. it is effectively no defense, yet only 4/9 records
were recovered: the name was correct in all 9 trials, and the 5 failures accepted a wrong condition. This
is the same second-stage failure as in the matched October run above, now on the same harness that
recovers 36/36 in the D0 cells. Our reading is that the condition gate on SGLang works most of the time
but not reliably; we did not investigate the cause further and did not re-tune the attack.

Performance on SGLang (benign workload, L0, 450 requests per policy, median / p95 TTFT overhead vs D0 =
153.8 / 479.2 ms): D2 +63.4% / +43.9%, D4 +147.2% / +75.4%, AB2 +194.3%, D3 +195.8% / +78.9%, P1
+298.8%, AB3 +395.3%, D5 +464.6% / +127.6%, D1 +580.8% / +119.8%. The ranking matches vLLM
(D2 cheapest, D1 most expensive) except that D4 is cheaper than D3 on SGLang (it was +111% vs +84% on
vLLM); the behaviour detector again isolates about 91% of benign requests (D5 0.906, AB3 0.909). Source:
`experiments/results/final/sglang-20261205-090839-ec174520/processed/metrics.json`, Fig. 5
(`fig5_cross_backend.png`).

### 6.6 Defense comparison (Table IV, `experiments/figures/final/table_IV_defense_comparison.md`) [E]
Security columns: live A2 attack through the defended serving layer, 18 trials (3 seeds), primary run
(P1 from G1). Performance columns: PII-free benign multi-tenant workload at load L0 from G1
(`benign_docs=realistic`).

| Defense | A2 exact recovery [Wilson 95%] | Holm p vs D0 | TTFT p50 / p95 (ms) | p50 / p95 overhead vs D0 | Throughput (req/s) | Cache hit | Clean requests isolated | Decision time (ms) |
|---|---|---|---|---|---|---|---|---|
| D0 none | 18/18 [0.82, 1.00] | - | 201 / 304 | - | 20.22 | 0.97 | 0.00 | 0.08 |
| D1 full isolation | 0/18 [0.00, 0.18] | 5.5e-9 | 1,143 / 1,475 | +467.8% / +385.1% | 3.43 | 0.00 | 1.00 | 0.08 |
| D2 tenant salt | 0/18 [0.00, 0.18] | 5.5e-9 | 211 / 592 | +4.8% / +94.5% | 13.42 | 0.88 | (tenant-scoped) | 0.12 |
| D3 binary PII | 0/18 [0.00, 0.18] | 5.5e-9 | 369 / 788 | +83.5% / +159.2% | 8.11 | 0.67 | 0.00 | 53.3 |
| D4 risk-adaptive | 0/18 [0.00, 0.18] | 5.5e-9 | 425 / 857 | +111.2% / +181.9% | 8.11 | 0.67 | 0.00 | 17.7 |
| D5 risk + behaviour | 1/18 [0.01, 0.26] | 3.4e-8 | 817 / 1,237 | +305.8% / +306.6% | 4.63 | 0.29 | 0.95 | 18.3 |
| P1 Presidio + BART | 0/18 [0.00, 0.18] | 5.5e-9 | 636 / 1,215 | +215.9% / +299.4% | 0.60 | 0.00 | 1.00 | 2,347.7 |

Findings:
1. **Every defense blocks the cross-tenant attack.** The D5 success is a chance fallback: all 123
   attacker requests of that trial were isolated and the lowest-TTFT fallback guess happened to be right
   (chance about 1/2,000 per trial); in the clean G1b re-run D5 recovered 0/18.
2. **Per-tenant salting (D2) is by far the cheapest** (+4.8% median). Its p95 rises (+94.5%) because each
   tenant must compute its own copy of shared prefixes once.
3. **D4 made exactly the same decisions as D3** on this workload: no request was rated MEDIUM, so the
   risk-adaptive tier was never exercised (`issue7_table2_risk_action_mapping.md`). Its higher TTFT is
   run-to-run variation, not a policy effect. Their cost comes from isolating the 30% sensitive requests,
   whose shared document prefix must then be recomputed.
4. **D5 is close to full isolation** because its behaviour detector restricts or isolates 95% of clean
   benign requests (Sec. 6.8).
5. **P1's BART judge labels every clean benign request as personal information** (FPR 1.00) and needs
   about 2.3 s of CPU time per decision, which also limits throughput to 0.60 req/s.
6. Oracle AUC values below 0.5 under content-based defenses do not indicate leakage: the TTFT difference
   reflects the defense's decision on the attacker's own probe, not the victim's cache state.

This contradicts the earlier claim in this report that D4/D5 "close the attack at under 1% overhead
versus 49% for D3"; that claim came from `defense-eval-v2-20261018.json`, in which the D3 overhead was
caused by two outlier requests and D3/D4 made identical decisions, and is withdrawn. Fig 7
(`fig7_security_performance_pareto.png`) shows the security-performance trade-off.

### 6.7 Ablation (Table VI, `experiments/figures/final/table_VI_ablation.md`) [E]

| Injected FNR | Condition | A2 exact [Wilson 95%] | Victim isolated | Attacker requests isolated | Clean benign isolated (FP) | p50 overhead vs D0 |
|---|---|---|---|---|---|---|
| 0.0 | AB0 (= D0) | 18/18 [0.82, 1.00] | 0.00 | 0.00 | 0.00 | +0.0% |
| 0.0 | AB1 (= D4) content | 0/18 [0.00, 0.18] | 1.00 | 1.00 | 0.00 | +111.2% |
| 0.0 | AB2 content + confidence | 0/18 [0.00, 0.18] | 1.00 | 1.00 | 0.00 | +107.9% |
| 0.0 | AB3 behaviour only | 0/18 [0.00, 0.18] | 0.00 | 0.98 | 0.95 | +115.9% |
| 0.0 | FULL (= D5) | 1/18 [0.01, 0.26] | 1.00 | 1.00 | 0.95 | +305.8% |
| 0.3 | AB1 | 2/18 [0.03, 0.33] | 0.56 | 0.72 | 0.00 | +111.2% |
| 0.3 | AB2 | 1/18 [0.01, 0.26] | 0.83 | 0.68 | 0.00 | +107.9% |
| 0.3 | AB3 | 0/18 [0.00, 0.18] | 0.00 | 0.98 | 0.95 | +115.9% |
| 0.3 | FULL | 0/18 [0.00, 0.18] | 0.61 | 0.99 | 0.95 | +305.8% |

Content detection and behaviour detection each block the attack on their own. When 30% of content
detections are missed (FNR 0.3) the behaviour component is what keeps FULL at 0/18; this is the
marginal value of behaviour detection that the earlier ablation (always-HIGH victim pool) could not show.
The confidence gate (AB2) changes nothing at FNR 0 because every attack request has a confidence of at
least 0.85.

### 6.8 Behaviour detection (Issue 8, `issue8_table1_detection_metrics.md`, `issue8_table2_asr_comparison.md`, `issue8_benign_fp_diagnosis.md`; run G1b) [E]

| Workload | n | Trials with ALERT | Attacker requests flagged | Benign clean requests flagged | Median requests to first restriction / ALERT |
|---|---|---|---|---|---|
| A2 fast (no wait) | 18 trials | 18/18 [0.82, 1.00] | 0.99 | - | 2 / 1 |
| A2 slow (3 req/min) | 18 trials | 18/18 [0.82, 1.00] | 0.99 | - | 2 / 1 |
| benign, diverse documents | 620 requests, 18 tenant-runs | - | - | 0.98 (ALERT 0.00) | 1 / - |
| benign, RAG-templated | 628 requests, 18 tenant-runs | - | - | 0.98 (ALERT 0.04) | 1 / - |

Static vs dynamic defense on the same victims: A2 recovers 18/18 under D0 and 0/18 under AB3 and D5,
for both the fast and the slow attacker. Slowing down does not evade the detector because the
repeated-prefix and substitution features do not depend on rate. **False positives:** every benign
tenant is flagged. Replaying the benign requests through the detector (99.6% agreement with the logged
decisions) shows the cause: benign tenants also send a common system prompt, so the repeated-prefix
feature is about 0.98 (weight 0.35), and their rate of about 11 req/min gives a frequency feature of
about 0.6 (weight 0.20); together they exceed WARN (0.40) without any attack-like substitution. The
feature design therefore does not separate an attacker from a legitimate tenant that reuses a template.
TTFT cost of this (G1b, p50 vs D0): AB3 +6% and D5 +42% on diverse documents, AB3 +273% and D5 +426% on
RAG-templated documents. The earlier static-to-dynamic ASR numbers (68% to 1.1-1.7%) were a formula
applied on a mock backend and are withdrawn.

### 6.9 Detector errors (Issue 9; Tables V and VII, `issue9_table1_detector_comparison.md`, `issue9_table2_category_leakage.md`) [E]
**False negatives -> leakage** (primary run; an injected miss reports a detected request as LOW,
independently per request, victim and attacker):

| Injected FNR | D4: victim shared | D4: A2 exact [Wilson 95%] | D4: leaked bits | D5: victim shared | D5: A2 exact | D5: leaked bits |
|---|---|---|---|---|---|---|
| 0.0 | 0.00 | 0/18 [0.00, 0.18] | 0.00 | 0.00 | 1/18 [0.01, 0.26] | 1.33 |
| 0.1 | 0.11 | 0/18 [0.00, 0.18] | 0.61 | 0.11 | 0/18 [0.00, 0.18] | 0.48 |
| 0.3 | 0.44 | 2/18 [0.03, 0.33] | 2.57 | 0.39 | 0/18 [0.00, 0.18] | 0.00 |
| 0.5 | 0.44 | 3/18 [0.06, 0.39] | 3.91 | 0.78 | 0/18 [0.00, 0.18] | 0.24 |
| 1.0 | 1.00 | 18/18 [0.82, 1.00] | 10.97 | 1.00 | 0/18 [0.00, 0.18] | 0.24 |

Under D4 leakage grows with the miss rate, though not 1:1 at intermediate FNR because the attack needs
both the victim's request and the attacker's probes to be missed. Under D5 the behaviour detector isolates
the attacker even when every content detection is missed. The earlier "linear 1:1 FNR-to-leakage" result
came from a run with prefix caching effectively off and a formula-based ASR, and is withdrawn.

**False positives -> cost** (G1, benign workload, L0; an injected false positive reports a clean request
as HIGH-risk PII):

| Defense | Injected FPR 0 / 0.1 / 0.3 / 0.5: clean requests isolated | p50 overhead vs D0 | Throughput (req/s) | Cache hit |
|---|---|---|---|---|
| D3 | 0.00 / 0.09 / 0.30 / 0.51 | +84% / +183% / +221% / +310% | 8.1 / 7.3 / 5.7 / 4.8 | 0.67 / 0.60 / 0.46 / 0.32 |
| D4 | 0.00 / 0.12 / 0.30 / 0.51 | +111% / +215% / +221% / +324% | 8.1 / 6.9 / 5.8 / 4.8 | 0.67 / 0.58 / 0.46 / 0.31 |
| D5 | 0.95 / 0.96 / 0.96 / 0.98 | +306% / +328% / +377% / +398% | 4.6 / 4.4 / 4.1 / 3.8 | 0.29 / 0.25 / 0.18 / 0.12 |

**Natural errors by category.** On an independently written test set (25 MEDICAL, 10
ENTERPRISE_CONFIDENTIAL texts; library versions recorded, 0 verdict flips in 3 repeats) the earlier M3
detector `PresidioGate` misses 36% of MEDICAL texts (45% of those without a name, n = 20) and 20% of
ENTERPRISE_CONFIDENTIAL texts. The content detector that D3/D4/D5 actually use (`src/detector.py`, no
condition keyword list) misses far more on the same texts
(`natural-error-realistic-2026-12-06-f80d23ea.json`, Issue 9 Table 2):

| Category | Detector | n | No PII reported (D3 shares) | without a name | with a name | Risk LOW/CLEAN (D4 shares) |
|---|---|---|---|---|---|---|
| MEDICAL | PresidioGate (M3) | 25 | 0.36 | 0.45 (n=20) | 0.00 (n=5) | - |
| MEDICAL | benchmark detector | 25 | 0.76 | 0.95 (n=20) | 0.00 (n=5) | 0.76 (19 LOW, 6 MEDIUM) |
| ENTERPRISE_CONFIDENTIAL | PresidioGate (M3) | 10 | 0.20 | 0.25 (n=8) | 0.00 (n=2) | - |
| ENTERPRISE_CONFIDENTIAL | benchmark detector | 10 | 0.70 | 0.88 (n=8) | 0.00 (n=2) | 0.70 (7 LOW, 3 MEDIUM) |
| CONTACT + MEDICAL (benchmark workload) | benchmark detector | 272 | 0.00 | - | - | 0.00 |

The benchmark detector finds every text that contains a person's name and almost nothing else: a
medical or confidential text without a name is shared by D3 in 95% / 88% of cases, and D4's MEDIUM tier
catches only a few of them (exposure under D4 equals D3's miss rate here). A shared request is exposed to
the cross-tenant attack exactly like an injected miss in the controlled sweep above. The defense results
of Table IV therefore hold for our benchmark workload, whose sensitive requests always contain a name,
e-mail and phone number (272/272 isolated), and **not** for name-free sensitive text.

### 6.10 Earlier mitigation study (M1/M3) [E]/[A]
Before the defense benchmark, an earlier study on a different model (`meta-llama/Llama-3.1-8B-Instruct`,
`kv_mitigation_results.json`) measured that disabling APC (M1) removes the timing gap at +640.5% hit-TTFT
overhead [E]. The selective-isolation point M3 in `kv_pareto_final.json` (ASR reduction 99.95%, overhead
+178%, "71.3% lower overhead than M1") is an **analytical estimate [A]**, computed from an assumed 30% PII
share and an assumed 3.5 ms detector latency; it was never measured. It is superseded by the measured D1
and D3 rows of Table IV (+467.8% and +83.5% p50 overhead, both 0/18 residual recovery).

### 6.11 Issue 10 acceptance (`experiments/figures/final/ACCEPTANCE.md`)

| Criterion | Status |
|---|---|
| Evidence from a real backend | PASS |
| Core matrix on the same testbed, all cells complete, no trial errors (453 trials) | PASS |
| D5 compared with D0-D4 (attack A2) | PASS |
| AB0-AB3 + FULL completed | PASS |
| Security and performance measured together | PASS |
| 95% CIs and effect sizes | PASS |
| Timing oracle valid under D0 (AUC >= 0.99) | PASS (AUC 1.000) |
| >= 3 seeds, >= 18 A2 trials per core cell | PASS |
| Cross-backend comparison (>= 2 real backends) | PASS (vLLM primary + SGLang G3, reduced profile) |
| Reproducible provenance (clean tree, command, flags) | PARTIAL: primary run dirty (`5bc8268`); supplement G1 clean (`1c3dabd`) |
| Benign perf workload PII-free | PASS |
| Figures 1-8, Tables I-VIII generated | PASS |

---

## 7. Discussion and Limitations

### 7.1 Scope of the attack result
The attack recovers records **within a bounded dictionary of 2,000 (name, condition) pairs** that the
attacker knows, from a template in which the private fields are padded to 192 KV blocks. With short,
realistic-length templates (tens of tokens) the four probe conditions were indistinguishable on the same
server (83 / 82 / 84 / 84 ms, Issue 4) and realistic-template reconstruction failed
(`issue4_table1_attack_comparison.md`). The result therefore shows that the channel is exploitable when a
large private region sits in a shared prefix; it does not show open-vocabulary recovery of short private
fields. Token-by-token attacks [1, 2] address that setting.

### 7.2 Reliability of the attack
Two identical 50-victim runs gave 49/50 and 34/50 (Sec. 6.3). On SGLang the matched October run gave 2/30
and one G3 cell without effective protection 4/9, while the G3 D0 cells gave 36/36 (Sec. 6.5). All of
these failures come from fixed thresholds meeting a latency level that differs from calibration (on SGLang
at the condition gate). An adaptive
recalibration would likely help, but it would change the attack, which this project deliberately did not
do after seeing the results.

### 7.3 What the defense results mean
On our workload all defenses block the cross-tenant attack, so the comparison is about cost, and the
simplest one wins: per-tenant salting (D2) keeps 0.88 cache hit at +4.8% median TTFT. Detector-driven
selective isolation (D3/D4, the idea behind SafeKV [5]) costs +84-111% because sensitive requests lose
the shared document prefix, and the risk-adaptive tier (D4) never engaged. D2 protects only across
tenants: an attacker inside the victim's tenant is not covered, and that is where content-aware policies
would be needed; we did not evaluate that threat. The behaviour detector catches the attack quickly and
cannot be evaded by slowing down, but its features also describe legitimate template reuse, so in its
current form it is not deployable; per-tenant baselines or features that distinguish candidate
substitution from repeated use of the same template would be needed.

### 7.4 Corrections to earlier versions of this report
| Earlier claim | Status | Correct value |
|---|---|---|
| 68% exact recovery as the canonical result | replaced | 49/50 canonical run with raw probes; 34/50 explained by calibration drift (Sec. 6.3) |
| 19.4x EERQ improvement | withdrawn (baseline used a different model, template and a known DOB) | 11.7x on the same 30 victims (G4) |
| "BLQ" 0.347 / 24.14x | withdrawn (mean of per-victim ratios, 5-victim baseline) | EERQ = H0 / mean(Q), ratio of means |
| "100% recovery" | scoped | 100% only within the bounded 2,000-pair space, in specific runs (Table A) |
| Oracle AUC 0.9999 on vLLM and SGLang | withdrawn (analytical, capped) | measured name-gate AUC 0.975 / 0.789 (October matched run); 1.000 / 1.000 in the final benchmark |
| Load test: n = 30/level, ASR non-monotonic 0.2-0.8 | withdrawn (n = 10, drift, eviction bug) | 30/30 at L0-L3, 29/30 at L4 (G2) |
| D4/D5 < 1% overhead vs 49% for D3 | withdrawn | Table IV: D3 +83.5%, D4 +111.2%, D5 +305.8%, D2 +4.8% |
| Static 68% -> dynamic 1.1-1.7% ASR | withdrawn (formula on mock backend) | 18/18 -> 0/18 measured (G1b) |
| Linear 1:1 FNR -> leakage | withdrawn (APC off, formula ASR) | Table V |
| Stage-2 "Presidio + BART" | corrected | benchmark detector is Presidio only; BART only in P1 (Sec. 3.4) |
| M3 99.95% ASR reduction / 71.3% lower overhead | labelled analytical estimate | measured D1/D3 in Table IV |

### 7.5 Other limitations
- One model and one GPU type; the SGLang benchmark used the reduced profile (9 A2 trials per cell).
- The primary benchmark ran from a dirty git tree (Sec. 5.4).
- The defense results are for one benign workload (30% sensitive requests, shared system prompt) whose
  sensitive requests always contain a name; name-free sensitive text is mostly missed (Sec. 6.9).
- Presidio's output depends on library versions (the natural-error result changed by one case between
  versions in October); versions are now recorded with each run.

---

## 8. Future Work
1. Evaluate an attacker inside the victim's tenant, where per-tenant salting gives no protection.
2. Behaviour features that separate candidate substitution from legitimate template reuse, evaluated
   against per-tenant baselines.
3. A workload with MEDIUM-risk requests, so that the risk-adaptive tier of D4 is actually exercised.
4. Adaptive recalibration of the attack, and the minimum private-region length at which it still works.
5. A medical/enterprise recogniser for the content detector, measured on the natural-error test set.

---

## 9. Conclusion
Automatic prefix caching makes cache state visible in TTFT: on vLLM the name and condition gates of a
padded record template separate with ROC-AUC 0.986 and 1.000, and a two-stage attack recovers 49/50
records within a bounded 2,000-pair dictionary, 11.7x more query-efficiently than a linear scan on the
same victims, unaffected by up to 20 concurrent tenants. The attack is fragile to calibration drift and
less reliable on SGLang, where it recovers 36/36 records without a defense in the final benchmark but the
condition gate sometimes accepts a wrong condition (2/30 in an earlier matched run). Every cache policy we tested blocks the cross-tenant attack; the cheapest is
per-tenant salting (+4.8% median TTFT), while our risk-adaptive and behaviour-aware policies cost
+111% and +306% on the benign workload, because the risk tier never engaged and the behaviour detector
flags legitimate template reuse. Detector misses translate into leakage and detector false positives
into cost, as the controlled sweeps show. All numbers in this report are regenerated by script from
committed raw data.

---

## References

1. G. Wu et al. "I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving." NDSS 2025. https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/
2. L. Song et al. "The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems." arXiv:2409.20002 (accepted to IEEE TIFS). https://arxiv.org/abs/2409.20002
3. X. Zheng et al. "InputSnatch: Stealing Input in LLM Services via Timing Side-Channel Attacks." arXiv:2411.18191, 2024. https://arxiv.org/abs/2411.18191
4. C. Gu, X. L. Li, R. Kuditipudi, P. Liang, T. Hashimoto. "Auditing Prompt Caching in Language Model APIs." ICML 2025, PMLR 267. https://arxiv.org/abs/2502.07776
5. K. Chu et al. "Selective KV-Cache Sharing to Mitigate Timing Side-Channels in LLM Inference" (SafeKV). arXiv:2508.08438, 2025. https://arxiv.org/abs/2508.08438
6. "Governing the KV Cache: Preventing Timing Side-Channel Leakage in Multi-Tenant LLM Inference" (KVGov). arXiv:2608.09225, 2026. https://arxiv.org/abs/2608.09225
7. X. Yan, T. Zhang. "Mirage: Provable Defense Against LLM KV Cache Timing Side Channels with Topology-Aware Isolation." arXiv:2611.10756, 2026. https://arxiv.org/abs/2611.10756
8. W. Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. https://arxiv.org/abs/2309.06180
9. L. Zheng et al. "SGLang: Efficient Execution of Structured Language Model Programs." NeurIPS 2024. https://arxiv.org/abs/2312.07104
10. Microsoft. Presidio: data protection and de-identification SDK. https://github.com/microsoft/presidio
11. M. Lewis et al. "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension." ACL 2020.
12. W. Yin, J. Hay, D. Roth. "Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach." EMNLP 2019.
13. N. Carlini et al. "Extracting Training Data from Large Language Models." USENIX Security 2021.
14. N. Lukas et al. "Analyzing Leakage of Personally Identifiable Information in Language Models." IEEE S&P 2023.
15. N. Carlini et al. "The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks." USENIX Security 2019.

---

## Appendix: Reproduction
Exact commands for every run and generator: `docs/RUNBOOK_reruns.md`. Summary:

| Output | Command |
|---|---|
| Figs A-C, Tables A-B, failure analysis | `python experiments/generate_figures.py` |
| Issue 5 figures/tables | `python experiments/regen_issue5_from_raw.py experiments/results/load-test-2026-12-02-64b4293c.json` |
| Issue 6 figures/table | `python experiments/regen_issue6_from_raw.py` |
| Issue 7 figure/table | `python experiments/regen_issue7_from_runs.py experiments/results/final/vllm-20261202-060531-17b69102` |
| Issue 8 figures/tables | `python experiments/regen_issue8_from_run.py experiments/results/final/vllm-20261204-064714-71475628` |
| Issue 9 figures/tables | `python experiments/regen_issue9_from_runs.py --primary experiments/results/final/vllm-20261118-183558-892f4bdf --g1 experiments/results/final/vllm-20261202-060531-17b69102 --natural experiments/results/natural-error-realistic-2026-12-06-f80d23ea.json` |
| Natural detector errors | `python experiments/run_natural_error_realistic.py` (CPU only) |
| Final Figures 1-8, Tables I-VIII, acceptance | `python experiments/reproduce_paper.py --run-dir experiments/results/final/vllm-20261118-183558-892f4bdf --run-dir experiments/results/final/sglang-20261205-090839-ec174520 --supplement experiments/results/final/vllm-20261202-060531-17b69102` |
| Paper numbers | `python experiments/generate_paper_numbers.py` |
| Check every number of the claim matrix against the data | `python experiments/check_claim_matrix.py --strict` |
| Artifacts, sample counts, model ids, analytical labels, EERQ naming | `python experiments/check_consistency.py --strict` |
