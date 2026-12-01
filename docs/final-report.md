# Final Technical Report: LLM Data Leakage Prevention: Detection and Mitigation

**Student:** _[Full name]_
**Supervisor:** _[Full name]_
**Institution:** CNIT/PNTLab Pisa, TECIP, Scuola Superiore Sant'Anna
**Date:** _[Month Year]_

---

## Abstract

Large-language-model serving frameworks such as vLLM and SGLang use automatic
prefix caching (APC) to reuse the KV-cache of shared prompt prefixes across
requests, reducing time-to-first-token (TTFT) on a cache hit. This report
shows that this performance optimisation creates a timing side channel: an
attacker who shares a server with a victim can distinguish cache hits from
misses purely from TTFT, and — given knowledge of the shared system prompt
and a bounded candidate space (100 names × 20 medical conditions) — can use
an adaptive two-stage probing strategy to reconstruct a victim's private
fields. On a 50-victim canonical run (DeepSeek-R1-Distill-Llama-8B, vLLM
0.27.1, seed 42) the attack achieves **68% exact recovery** (34/50 victims,
below our own 80% pre-registered target — reported here as a negative
result, not smoothed over) at a mean of **66.98 queries/victim**, a
**19.4× query-efficiency improvement** over linear enumeration. The timing
oracle itself is near-perfect (ROC-AUC ≈ 0.9999–1.0) and holds up across
multi-tenant load (0–20 background tenants) and across a second serving
backend (SGLang), even though end-to-end reconstruction success collapses
on SGLang (6.7% vs. 96.7% on vLLM) — showing that oracle generalisation and
reconstruction-algorithm generalisation are distinct questions. We propose
and implement a risk-adaptive, behaviour-aware cache-isolation defense (D4/D5)
that reduces residual attack success to 0% while keeping non-sensitive
cache sharing at 100% and TTFT overhead under 1%, compared to 49% overhead
for a naive binary PII-isolation baseline.

---

## 1. Introduction

### 1.1 Motivation and context
Modern LLM-serving stacks (vLLM, SGLang) share GPU resources across many
concurrent users/tenants for efficiency. One of the most effective
optimisations is **automatic prefix caching (APC)**: when two requests share
a common prefix (e.g. a system prompt, or a longer shared context such as a
RAG document), the serving engine reuses the already-computed KV-cache
blocks for that prefix rather than recomputing them. This measurably reduces
time-to-first-token (TTFT) on a cache hit.

Reusing compute across tenants is also reusing *state* across tenants, and
state reuse that is observable from the outside (via timing) is a classic
side channel. This project investigates whether that side channel is
practically exploitable against private information embedded in a shared
prefix, and whether it can be mitigated without giving up the performance
benefit of prefix caching for the large majority of (non-sensitive) traffic.

### 1.2 Problem definition
Given:
- A victim whose prompt to the LLM contains private fields (e.g. a patient
  name and a medical condition) inside a prefix that is *structurally*
  shared with other tenants (e.g. a common system prompt / RAG template),
  and
- An attacker who shares the same backend, knows the *structure* of the
  prefix (Scenario S2: attacker knows the system prompt) but not the
  private values, and can query the server and measure TTFT,

can the attacker recover the victim's private field values faster than
exhaustive/linear search, using only TTFT as an oracle for "did my candidate
prefix share KV blocks with the victim's"? And can a server-side defense
prevent this while preserving the cache-sharing performance benefit for
traffic that is not sensitive?

### 1.3 Scope of the internship
The scope covers: (1) building and calibrating the TTFT timing oracle; (2) an
adaptive two-stage reconstruction attack exploiting block-level KV-cache
structure; (3) evaluating the attack under multi-tenant load and on a second
real serving backend; (4) a risk-adaptive + behaviour-adaptive defense that
classifies prompt sensitivity and probing behaviour and adjusts cache
sharing accordingly; and (5) a same-testbed benchmark comparing all attack
and defense variants with an ablation over the defense's components.
Model training/fine-tuning is explicitly out of scope — this is a
systems/inference-time security study against off-the-shelf serving
engines.

### 1.4 Structure of this report
Section 2 situates this work relative to prior KV-cache/timing-side-channel
and LLM-privacy literature. Section 3 describes the threat model and attack
design. Section 4 describes the codebase. Section 5 describes the
experimental setup and metrics. Section 6 presents results (oracle quality,
attack efficacy, multi-tenant robustness, cross-backend generalisation,
detector-error propagation, and the defense comparison + ablation).
Section 7 discusses limitations and honestly-reported negative results.
Sections 8–9 cover future work and conclusions.

---

## 2. Related Work

_This section still needs the literature review pass — summarise the most
relevant prior work on (a) KV-cache / prompt-cache timing side channels in
LLM serving, (b) prefix-caching systems themselves (vLLM's automatic prefix
caching, SGLang's RadixAttention), (c) membership-inference / prompt-leakage
attacks against LLMs more broadly, and (d) PII-detection-based access
control (Presidio and similar). Position this work's contribution relative
to each: to the best of our internal knowledge this is a **timing** (not
membership-inference) attack that additionally closes the loop with a
**risk-adaptive cache-isolation defense**, which is the part most likely to
be the novel contribution — but this claim should be checked against
current literature before the report is submitted. I have not fabricated
citations here since I can't verify real papers/URLs without a literature
search pass against your actual reading list — please fill this in rather
than leaving placeholder references in a submitted report._

---

## 3. Methodology

### 3.1 System Architecture

The system has two halves that share the same harness and metrics:

**Attack path:** `victim_seeder → timing oracle (calibration) → two-stage
adaptive reconstructor → recovery scoring`. A victim's private prefix is
seeded into the server's KV-cache (non-overlapping regions: 128 name-blocks
+ 64 condition-blocks, block size 16 tokens → 3,072 private tokens). The
attacker calibrates a TTFT oracle (hit vs. miss vs. partial/"S1-hit"
distributions), derives empirical decision thresholds from that
calibration, then runs a two-stage probe: Stage 1 enumerates the bounded
name space (100 candidates) to find the KV-cache hit; Stage 2, conditioned
on the recovered name, enumerates the bounded condition space (20
candidates).

**Defense path:** `risk_signal (Presidio NER + condition regex) →
cache_policy (D0–D5 actions) → probe_detector (behaviour features) →
dynamic_policy (combines content risk + suspicion into a cache action)`.
Each inbound prompt is scored for privacy risk (entity types, PII flag,
detector confidence, semantic sensitivity → risk_score/risk_level) and,
independently, each client's query stream is scored for attack-like
behaviour (repeated near-identical prefixes, high probe frequency,
systematic candidate substitution). The two signals are combined into one
of: SHARE (normal cross-tenant reuse), RESTRICT (tenant-scoped/salted), or
ISOLATE (strict per-user isolation, with cooldown/recovery).

### 3.2 Data
All victim/attacker data is **synthetic**, generated at run time from fixed
pools (`src/kv_attack/__init__.py`): 10×10 first/last names (100 combined
identities) and 20 medical conditions, giving a bounded 2,000-value search
space. A separate five-category PII-sensitivity workload
(`src/kv_attack/sensitivity_workload.py`) — NON_SENSITIVE, CONTACT,
MEDICAL, FINANCIAL, ENTERPRISE_CONFIDENTIAL — is used for the detector/
defense evaluation, with per-category ground-truth sensitivity labels and a
documented, versioned definition of which categories Presidio's built-in
entity types actually cover (CONTACT and FINANCIAL are fully supported;
MEDICAL and ENTERPRISE_CONFIDENTIAL are only partially supported — the
`PERSON` entity is caught but the condition/project-codename token is not,
by design of Presidio's entity set). No real personal data of any kind is
used anywhere in the project.

### 3.3 Model / Algorithm
**Timing oracle.** For a given probe, TTFT is classified against two
empirically-calibrated thresholds, T1 (separates miss from
partial/"S1-hit") and T2 (separates partial from full hit). On the
canonical run these calibrated thresholds (T1 = 1011.9 ms, T2 = 314.4 ms)
are noticeably different from the *analytical* midpoint estimates
(T1 = 438.8 ms, T2 = 177.1 ms) that would be predicted purely from the
calibration means; the attack always uses the calibrated values, and the
two are reported separately so they are never conflated.

**Two-stage adaptive reconstruction.** Rather than a flat linear scan over
all 2,000 name×condition pairs, the attack exploits the fact that the name
and condition occupy *separate, independently-cacheable* KV-block regions:
Stage 1 finds the correct name using only name-block hits (≤100 candidate
probes, typically far fewer via early-exit on a hit), then Stage 2 finds
the condition conditioned on the known-correct name (≤20 candidate probes).
This is what gives the query-efficiency gain over linear enumeration.

**EERQ (Empirical Entropy Recovery per Query).** To measure query
efficiency in a way that is comparable across attack/victim-space sizes, we
define EERQ = H₀ / E[Q], where H₀ = log₂(2,000) ≈ 10.9658 bits is the
search-space entropy and E[Q] is the mean number of queries to recover a
victim. *(Note on terminology: this metric is referred to as `BLQ` in
parts of the codebase and in some already-committed raw result files —
e.g. the `mean_blq` field in `kv_week13_final.json` — for backward
compatibility with earlier experiment runs. The paper-facing name is now
EERQ; see `docs/paper/claim_evidence_matrix.md` for the full history of
this rename and two definitional bugs that were caught and fixed in the
process — both described in Section 7.)* EERQ(two-stage) = 0.1637
bits/query vs. EERQ(linear baseline, n=50) = 0.00842 bits/query, a 19.4×
improvement.

**Defense policy.** Cache actions are a function of `(risk_level,
suspicion_level)`: low risk + low suspicion → SHARE; medium risk or medium
suspicion → RESTRICT (tenant-scoped/salted); high risk or high suspicion →
ISOLATE. D0–D5 (Section 6.4) are fixed points in this policy space used as
baselines/comparators, not six different algorithms.

---

## 4. Implementation

The codebase is organised as:

- `src/kv_attack/` — core library.
  - `victim_seeder.py`, `two_stage_victim_seeder.py` — synthetic victim
    construction and KV-block layout.
  - `adaptive_reconstructor.py`, `two_stage_reconstructor.py` — the
    attack/reconstruction algorithms (baseline linear and two-stage
    adaptive respectively).
  - `bits_analysis.py` — EERQ / entropy-based query-efficiency metrics.
  - `risk_signal.py` — Presidio-NER + condition-regex privacy-risk scoring.
  - `cache_policy.py` — D0–D5 cache-action policies.
  - `probe_detector.py` — behavioural suspicion scoring (frequency,
    repeated-prefix, substitution-pattern features), no ML — rule/
    statistics-based by design, per the issue's "avoid complex ML unless
    simple rules fail" guidance.
  - `dynamic_policy.py` — combines `risk_signal` + `probe_detector` output
    into a live cache action with cooldown/recovery.
  - `sensitivity_workload.py` — the five-category labelled PII workload.
  - `multi_backend_harness.py` — common `backend: vllm|sglang` interface.
  - `backends/` — `vllm_backend.py`, `mock_backend.py` (offline/CI testing
    without a live GPU server), and the SGLang backend path.
  - `detector.py` — Presidio score-gate configuration
    (`_SCORE_GATES`) and fallback behaviour.
  - `llm_judge.py` — **early-work baseline only**, not used by the paper
    pipeline (uses `facebook/bart-large-mnli`; see Section 7 for why this
    distinction matters).
- `experiments/` — one `run_*.py` script per issue/evaluation (e.g.
  `run_kv_attack.py`, `run_load_test_v2.py`, `run_backend_comparison.py`,
  `run_defense_eval_v2.py`, `run_probe_detection_eval.py`,
  `run_final_benchmark.py`), plus `generate_figures.py`,
  `generate_paper_numbers.py`, `audit_issue10.py` (a consistency checker
  that flags e.g. cross-model comparisons as `NOT_SAME_TESTBED`), and
  `reproduce_paper.py`, a single entry point that recomputes every figure/
  table from the raw files committed under `experiments/results/` and
  fails loudly (non-zero exit, listed assertion failures) rather than
  silently falling back to a default value if a required raw field is
  missing — this is itself a fix for the class of bug described in
  Section 7 (a stale/placeholder default masquerading as a real number).
- `experiments/results/` — every run's raw output, named
  `<experiment>-<date>-<hash>.json`, with large per-probe timing logs kept
  as sidecar `.raw_probes*.jsonl` files alongside the summary JSON rather
  than inline, and run IDs/timestamps rather than overwriting prior runs.
- `docs/paper/claim_evidence_matrix.md` — a living table mapping every
  quantitative claim in this report to the exact file/field that supports
  it, with an `empirical` / `derived_from_empirical` / `analytical_simulated`
  tag on each row, used as the source of truth for Section 6 below.
- `configs/final_benchmark.yaml` — the pre-registered (not post-hoc tuned)
  configuration for the final same-testbed benchmark (Section 6.6).

---

## 5. Evaluation

### 5.1 Experimental Setup
- **Model:** `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` for all attack/
  defense experiments (the one exception, the n=50 linear baseline file
  used for the 19.4× EERQ comparison, uses a different model,
  `meta-llama/Llama-3.1-8B-Instruct` — flagged explicitly in Section 7 as a
  testbed mismatch that should be re-run for a fully clean comparison).
- **Backends:** vLLM 0.27.1 (primary; `--enable-prefix-caching
  --block-size 16`) and SGLang 0.5.20 (cross-backend validation, Section
  6.3), accessed through a common `backend: vllm|sglang` harness interface.
- **Hardware:** NVIDIA GB10, `gpu_memory_utilization=0.2`,
  `max_model_len=8192`.
- **Seeds:** seed=42 used throughout for the canonical/comparison runs
  (multiple seeds [42, 43, 44(, 45, 46)] used in the pre-registered final
  benchmark profiles, Section 6.6).
- **Offline/mock mode:** a `MockBackend` reproduces the hit/miss TTFT
  *distributions* without a live GPU, used for fast iteration and for the
  probe-detection evaluation (Section 6.5); all backend-dependent oracle
  and reconstruction numbers in Sections 6.1–6.4 and 6.6 are from the real
  vLLM/SGLang servers, not the mock.

### 5.2 Metrics
- **Exact recovery / ASR** — fraction of victims whose full private record
  (name + condition) is exactly reconstructed.
- **EERQ** (Section 3.3) and mean/median/p95 query count.
- **ROC-AUC, TPR@1%FPR, TPR@5%FPR** — timing-oracle separability between
  cache-hit and cache-miss TTFT distributions.
- **TTFT p50/p95/p99** — for both the oracle-quality characterisation and
  the multi-tenant load evaluation.
- **Residual ASR, sensitive isolation, non-sensitive sharing, TTFT
  overhead vs. D0** — defense security/utility trade-off metrics
  (Section 6.4).
- **TPR/FPR/detection delay** — behavioural-probe-detector quality
  (Section 6.5).
- 95% confidence intervals (Wilson score, for proportions) are reported
  wherever a success-rate is the headline number.

---

## 6. Results

### 6.1 Main Attack (canonical, n=50, vLLM)
Source: `experiments/results/kv_week13_final.json`,
`kv_week13_final_rerun.json` (+ per-probe `raw_probes.jsonl`, 3,107 rows:
victim, stage, candidate, truth, probe_index, ttft_ms, predicted_cache_state).

| Metric | Value |
|---|---|
| Exact recovery | **68%** (34/50) — below the pre-registered 80% target |
| Mean queries/victim | 66.98 |
| EERQ (empirical) | 0.1637 bits/query |
| EERQ improvement vs. linear (n=50 baseline) | **19.4×** |
| 95% CI on recovery (Wilson) | [0.542, 0.792] |
| Calibrated T1 / T2 | 1011.9 ms / 314.4 ms |
| KS test (hit vs. miss) | p = 1.94×10⁻¹¹⁹ |

### 6.2 Multi-Tenant Load Robustness
Source: `experiments/results/load-test-2026-10-19-3ecbe7cf.json`, n=30
victims/level, seed=42, raw per-probe timing saved per level.

| Load | Tenants | ROC-AUC | TPR@1%FPR | TPR@5%FPR | ASR | Median Q | P95 Q | Miss TTFT p95 (ms) | Hit TTFT p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 0 | 1.0 | 1.0 | 1.0 | 0.20 | 24.5 | 100.3 | 1580.1 | 232.6 |
| L1 | 2 | 1.0 | 1.0 | 1.0 | 0.20 | 66.0 | 102.0 | 871.3 | 391.5 |
| L2 | 5 | 1.0 | 1.0 | 1.0 | 0.80 | 112.5 | 142.9 | 874.7 | 328.9 |
| L3 | 10 | 1.0 | 1.0 | 1.0 | 0.80 | 107.5 | 143.8 | 836.8 | 333.5 |
| L4 | 20 (max stable) | 1.0 | 1.0 | 1.0 | 0.40 | 87.5 | 132.1 | 901.0 | 340.2 |

The **oracle itself is essentially load-invariant** (AUC ≈ 1.0, TPR@1%FPR =
1.0, at every tested load), but **end-to-end attack success is not
monotonic in load** (0.20 → 0.20 → 0.80 → 0.80 → 0.40) — i.e. oracle
quality and reconstruction success should be reported and discussed as two
separate questions, not conflated into one "robustness" number. We do not
currently have a confirmed explanation for the non-monotonicity (candidate
hypotheses: queueing-induced timing noise affecting the *reconstruction
algorithm's* decision logic specifically rather than the oracle's raw
separability, or simply small-n variance at only 30 victims/level) — this
is flagged as an open question in Section 7 rather than speculated on
further here.

### 6.3 Cross-Backend Generalisation (vLLM vs. SGLang)
Source: `experiments/results/backend-cmp-2026-10-28-f16ac019.json` (+
`raw_probes_vllm.jsonl`, `raw_probes_sglang.jsonl`), n=30 victims per
backend, same model, same seed (42), matched harness.

| Backend | Version | ROC-AUC | Exact recovery (ASR) | Median queries |
|---|---|---|---|---|
| vLLM | 0.27.1 | 0.9999 | **96.7%** (29/30) | 79.5 |
| SGLang | 0.5.20 | 0.9999 | **6.7%** (2/30) | 92.0 |

This is the clearest evidence in the project for separating two different
claims that are easy to conflate: the **timing oracle transfers almost
perfectly** across backends (AUC 0.9999 on both), but the **two-stage
reconstruction algorithm does not** — it is tuned to vLLM's specific
cache/block behaviour and needs backend-specific adaptation to work on
SGLang. Reported here as a valid negative result for SGLang reconstruction,
per the Research Reporting Rule, rather than tuned until it succeeds.

### 6.4 Defense Comparison (D0–D5)
Source: `experiments/results/defense-eval-v2-20261018.json`, 50
PII-sensitivity samples (5 categories × 10), residual-ASR measured against
30 real attack victims per defense, all run through the same
`DefendedServer` harness (not an analytical formula).

| Defense | Residual ASR | Non-sensitive sharing | Sensitive isolation | TTFT overhead vs. D0 |
|---|---|---|---|---|
| D0 — no defense | 96.7% | 100% | 0% | — |
| D1 — full isolation | 0% | 0% | 100% | +7.3% |
| D2 — tenant/user salt | 0% | 0% | 100% | +2.2% |
| D3 — binary PII isolation | 0% | 100% | 100% | **+48.9%** |
| D4 — risk-adaptive (proposed) | 0% | 100% | 100% | **+0.3%** |
| D5 — risk + behaviour-adaptive (proposed, final) | 0% | 100% | 97.5% | +0.8% |

D4/D5 are the headline result: they match D1/D2's security (0% residual
ASR) while matching D0's utility (100% non-sensitive sharing preserved)
at roughly **1–2 orders of magnitude lower overhead than the naive binary
baseline D3** (0.3–0.8% vs. 48.9%). D5 trades a small amount of sensitive
isolation (97.5% vs. 100%) for added behavioural-attack resilience beyond
what content-risk detection alone provides (Section 6.5).

### 6.5 Timing-Probe Behaviour Detection
Source: `experiments/results/probe-detect-20261027-fixed.json/`
(mock-backend evaluation; two independent confirming runs).

| Workload | n probes | TPR | FPR | First alert at probe # |
|---|---|---|---|---|
| benign_repeated | 30 | — | 0.0% | never |
| benign_bursty | 30 | — | 0.0% | never |
| linear_enum (fast attack) | 60 | 98.3% | 0.0% | 1 |
| two_stage (fast attack) | 40 | 97.5% | 0.0% | 1 |
| low_rate (slow attack, 3 req/min) | 40 | 97.5% | 0.0% | 1 |

The `low_rate` condition specifically tests whether an attacker can evade
detection just by slowing down. An earlier version of this experiment
(`probe-detect-2026-09-21-d34b9f12.json`) accidentally ran the "slow"
attacker at 24 requests/minute — *above* the detector's own 15 rpm
frequency-alert threshold — so it wasn't actually testing a low rate at
all, which is why it originally showed identical numbers to the fast
attack. This was caught and fixed (now correctly run at 3 rpm, confirmed
below the 5 rpm frequency baseline); the detector still catches it, but now
via the content-pattern features (repeated near-identical prefixes,
systematic substitution) rather than the frequency feature, which is a
stronger and more honest claim than the original result supported.

Static-vs-dynamic ASR (same source file): triggering the dynamic policy on
first ALERT reduces attack success from a **static 68% to a dynamic
1.1–1.7% ASR** across all three attack workloads — i.e. the detector isn't
just classifying probe streams, it measurably reduces end-to-end leakage
when wired into the cache policy.

### 6.6 Detector-Error Propagation (FNR/FPR → leakage/overhead)
Source: `experiments/results/pii-error-prop-2026-09-21-2a68b8a3.json`
(controlled sweep) and `natural-error-realistic-2026-11-03-2d883ac2.json`
(measured natural error rate on an independent test set).

The controlled sweep traces the full causal chain for the proposed policy
(P2): injected false-negative rate → fraction of sensitive prompts shared
→ residual ASR is **linear and 1:1** (e.g. 20% injected FNR → 20% of
sensitive prompts shared → proportional ASR exposure), confirming that
detector errors translate directly and predictably into leakage rather
than being absorbed elsewhere in the pipeline. Symmetrically, injected
false positives increase unnecessary isolation and TTFT overhead
(isolation fraction rises from 80% at 0% injected FPR to 86% at 30%
injected FPR; mean TTFT overhead rises from 0 to 1.28 ms at ≥10% injected
FPR).

Separately from the controlled sweep, we measured the detector's **natural**
(non-injected) false-negative rate on medical-condition text using an
independent test set that does not reuse the project's own
`MEDICAL_CONDITIONS` list: **40%** — i.e. a substantial share of real
medical terms are missed by Presidio's built-in entity types in practice,
which is the honest number that should be quoted in the paper rather than
the earlier unverified "15–40%" estimate.

### 6.7 Ablation: Contribution of Each Defense Component
Source: `experiments/results/ablation-2026-11-15-72da2b39.json`, n=20
two-stage-attack victims, real vLLM server, seed=42. (Supersedes an
earlier n=5 run from Sep 30 that had an unexplained anomaly — see
Section 7 for the full story of what that anomaly turned out to be and
how it was fixed.)

| Condition | ASR | Isolation fraction | Blocked by content | Blocked by behaviour | Median probes before block |
|---|---|---|---|---|---|
| AB0 — none | 100% | 0% | 0 | 0 | — |
| AB1 — content only | 0% | 100% | 20 | 0 | — |
| AB2 — content + confidence | 0% | 100% | 20 | 0 | — |
| AB3 — behaviour only | 0% | 100% | 0 | **20** | **2.0** |
| FULL — content + confidence + behaviour (= D5) | 0% | 100% | 20 | 0 | — |

AB3's row is the result this whole investigation was aimed at: every one
of the 20 victims is now correctly blocked by the behaviour detector
alone, after a median of **2 probes** — matching the single-victim
debug trace in Section 7 almost exactly (that trace measured probe 2,
score 0.910). Before the `_feature_substitution` fix, this condition
blocked nothing at all (Section 7).

**A real limitation of this ablation, not a result about behaviour
detection being redundant.** FULL shows `blocked_by_content: 20,
blocked_by_behavior: 0` — at a glance this could be misread as "behaviour
detection adds nothing once content detection is in place." That is not
the right reading. `_run_ablation_condition` checks the static content
gate *first* and, when it decides ISOLATE, never calls
`reconstruct_victim_two_stage` at all — so the behaviour detector never
even observes a probe for a victim the content gate already isolated.
Every victim in this ablation's pool is a two-stage-attack record that,
by construction, always contains a patient name, which Presidio's
built-in spaCy recognizer always flags as a `PERSON` entity at its
standard fixed confidence of 0.85 (this is why `detector_confidence` is
identically 0.85 for all 20 victims in every content-gated condition —
expected behaviour of Presidio's recognizer, not a bug) — comfortably
above AB2/FULL's 0.7 confidence threshold, so content risk is HIGH for
every single victim regardless of whether a confidence gate is applied.
With content risk always firing first, this particular victim pool
cannot demonstrate behaviour detection's *marginal* contribution on top
of content detection — only that each one independently blocks 100% of
this always-high-content-risk pool. Testing that marginal contribution
properly would need a victim pool whose static content risk is
MEDIUM/LOW (so content alone would SHARE or RESTRICT, not ISOLATE),
which this ablation's attack-victim seeder does not currently produce.
Flagged as future work (Section 8) rather than quietly left as an
apparent (and misleading) null result.

### 6.8 Final Same-Testbed Benchmark (Issue #10)
Source: `experiments/results/final/vllm-20261118-183558-892f4bdf/`
(`--profile standard`, 3 seeds, real vLLM server, `reset_mode=epoch`
auto-selected and validated by the run's own contamination check rather
than falling back to the much more expensive per-trial cache-eviction
mode). All 453 security trials completed with **zero trial errors**;
oracle group re-confirms AUC(D0)=1.000 on this exact run. Regenerating
every figure/table from this run's raw data
(`experiments/reproduce_paper.py --run-dir ...`) produced the project's
own Issue #10 acceptance report:

| Criterion | Status | Detail |
|---|---|---|
| Evidence from a real backend (not simulated) | **PASS** | |
| Core matrix evaluated on same testbed, no trial errors | **PASS** | all 453 cells complete |
| D5 compared with D0–D4 (attack A2) | **PASS** | |
| AB0–AB3 + FULL completed | **PASS** | |
| Security + performance measured together | **PASS** | |
| 95% CIs and effect sizes reported | **PASS** | |
| Timing oracle valid under D0 (AUC ≥ 0.99) | **PASS** | AUC=1.000 |
| ≥3 seeds, ≥18 A2 trials per core cell | **PASS** | seeds=3 |
| Cross-backend comparison (≥2 real backends) | **PARTIAL** | this run is vLLM-only |
| Reproducible provenance (clean git tree, command/flags recorded) | **FAIL → fixed** | tree was dirty at run time; committed afterward at `cb0c410bd5862fc53e4627b6cdd3133fcb84c5ad` |
| Figures 1–8 and Tables I–VI generated | **PASS** | 20 files |

**On the two non-PASS rows:** the cross-backend criterion wants ≥2
backends *inside this same matrix*; rather than re-running the full
~20-hour standard-profile matrix a second time on SGLang (a large ask on
a shared GPU for marginal additional evidence), this report relies on the
dedicated cross-backend comparison already in Section 6.3
(`backend-cmp-2026-10-28-f16ac019.json`: oracle AUC 0.9999 on both
backends, 96.7% vs. 6.7% reconstruction success) — documented as a
cross-referenced partial rather than silently re-run. The provenance
FAIL was real (the working tree had uncommitted changes — including the
`_feature_substitution` fix in Section 7 that this very run depended on
— when the benchmark started) and has been corrected by committing
immediately afterward; the code did not change *between* trials, so
nothing in the run itself is actually irreproducible, only its pinning
was late.

_Detailed Table III (attack comparison), Table IV (defense comparison),
Table V (detector-error propagation) and Table VI (ablation) values from
this run are not yet transcribed into this report — pending the actual
table contents from `experiments/figures/final/`. The acceptance-report
summary above is confirmed; the specific numbers below it are not yet
updated from this run and should not be treated as final until that is
done._

---

## 7. Discussion and Limitations

**What worked well.** The risk-adaptive + behaviour-adaptive defense (D4/D5)
is a genuinely strong result: it closes the attack (0% residual ASR)
essentially for free in performance terms (<1% TTFT overhead) relative to
both doing nothing (D0) and to the naive binary-isolation baseline (D3,
49% overhead). The timing oracle is robust — it survives multi-tenant load
and transfers across two independent serving backends with near-identical
separability (AUC ≈ 1.0 in both cases).

**What did not work / negative results, reported as such.**
- The main reconstruction attack hits **68% exact recovery**, below our own
  pre-registered 80% target. We do not smooth this into a "100% within
  bounded space" framing (an earlier, incorrect report did — see below);
  68% is the number and the gap itself is worth discussing (e.g. which 16
  victims failed, and why — this analysis is not yet in the report and
  should be added).
- The two-stage reconstruction algorithm **does not transfer to SGLang**
  (6.7% vs. 96.7% ASR on vLLM) despite the underlying timing oracle
  transferring almost perfectly. This is a genuine limitation of the
  current reconstruction algorithm's assumptions about vLLM-specific
  cache/block behaviour, not of the timing side channel itself.
- End-to-end ASR under multi-tenant load is **not monotonic** in the
  number of background tenants (Section 6.2), unlike oracle AUC, which is
  flat. The cause is not yet identified.

**Two corrected bugs, documented for transparency (per the project's
Research Reporting Rule).** During consistency-checking
(`docs/paper/claim_evidence_matrix.md`, corrections dated 2026-10-11), two
reporting bugs were found and fixed, not just in this report but in the
generating code:
1. `generate_paper_numbers.py` had a hardcoded fallback default
   (`exact_recovery = 1.0`) that silently stood in for the real value
   whenever a required field lookup failed — this is how a "100% recovery"
   claim entered the project despite the real canonical run being 68%. The
   script now fails loudly instead of substituting a default.
2. The original "BLQ" improvement figure (11.52× / 24.14×, depending on
   which stored field was read) conflated two separate errors: it compared
   against a 5-victim baseline file instead of the 50-victim canonical
   baseline, and it averaged per-victim ratios (mean of H₀/qᵢ) instead of
   taking the ratio of means (H₀/mean(q)) — these differ substantially
   under high query-count variance (Jensen's inequality). The corrected,
   consistently-defined EERQ improvement is 19.4×.

**Known remaining gap: testbed mismatch in the headline EERQ comparison.**
The 19.4× EERQ improvement compares the canonical two-stage run
(DeepSeek-R1-Distill-Llama-8B) against a linear-baseline file that was run
on a *different* model (Llama-3.1-8B-Instruct) — flagged automatically by
`audit_issue10.py` as `NOT_SAME_TESTBED`. The algorithmic improvement is
very likely real (it is architecture-level, not model-specific), but the
19.4× figure as currently computed conflates algorithm and model effects
and should either be re-run with a same-model linear baseline, or
explicitly caveated in the abstract/results as comparing across models.

**Known remaining gap: dependency drift from the pinned environment
(2026-11-16).** `requirements.txt` pins `spacy==3.7.4` but does not pin
`numpy` at all. Installing vLLM for the GB10 server pulled in
`numpy==2.5.4` and `torch==2.13.0` (far newer than the `torch==2.3.1`
`requirements.txt` specifies), which broke the pinned `spacy`/`thinc`
stack's compiled C-extensions (`thinc==8.2.5` predates numpy 2.0 support)
with a binary-incompatibility crash the first time the content-risk
detector (`analyze_prompt`, used by AB1/AB2/FULL in Section 6.7) was
actually exercised. Fixed by upgrading to `spacy==3.8.18` /
`thinc==8.3.14` (which do support numpy 2.x) rather than downgrading
numpy, since downgrading numpy risked breaking the already-working vLLM
server instead. Verified before re-running anything GPU-side:
`analyze_prompt('Patient John Smith has diabetes').risk_level` returns
`MEDIUM` with no error. This is a real, if minor, reproducibility gap:
anyone rebuilding this environment from `requirements.txt` alone, with a
different vLLM/torch version pulling in a different numpy, may need the
same fix, and `requirements.txt` should ideally pin `numpy` explicitly
(and/or the resolved `spacy`/`thinc` versions) to avoid depending on
install order.

**AB3 ablation anomaly — root-caused and fixed (2026-11-10).** In the Issue
#10 ablation (`ablation-2026-09-30-92477891.json`, n=5 victims/condition),
the "behaviour-detection-only" condition (AB3) showed **0 attacks blocked
by behaviour** and 100% ASR, identical to the no-defense baseline (AB0),
contradicting the strong standalone probe-detector numbers in Section 6.5
(97–98% TPR). Live instrumentation (`experiments/debug_ab3_detector.py`,
run against the real server) traced this to two compounding issues in
`src/kv_attack/probe_detector.py`, not a harness-wiring bug:

1. The `substitution` feature (weight 0.30, the single largest) measured
   **exactly 0.0 on every probe of the real attack**, confirmed live. Root
   cause: the two-stage attack pads each candidate out to a full KV-cache
   block by repeating it (1,024 tokens / ~170 words for the condition slot
   during Stage 1, 2,048 tokens for the name slot during Stage 2). Swapping
   one candidate therefore changes one *contiguous* span of ~150–200 words
   at once. The feature's original definition (`1 ≤ words_changed ≤ 4`) was
   tuned against the short, single-line synthetic prompts in
   `run_probe_detection_eval.py`'s own test workloads and is structurally
   blind to this block-padded format — it always measures ≫4 words changed
   and never fires, on any run, against the actual attack.
2. With `substitution` permanently dead, only three features remain
   (`prefix` 0.35 + `frequency` 0.20 + `miss_streak` 0.15 = 0.70 max), so
   crossing the 0.65 ALERT threshold hinges entirely on whether
   `high_frequency` happens to max out — which depends on real inter-probe
   latency at run time, not on attacker behaviour. This explains why the
   live debug run reached ALERT at probe 4 (fast backend that day → high
   apparent request rate) while the original Sep 30 ablation run capped at
   exactly 0.50 for all five victims (frequency apparently never maxed
   out that run) — i.e. the Section 6.5 "detector works" result was
   latency-lucky, not reliably attacker-pattern-driven, until this fix.

**Fix applied and validated against ground truth (2026-11-11).**
`_feature_substitution` now counts the number of *contiguous differing
regions* between consecutive prompts (`_diff_group_count`, via
`difflib.SequenceMatcher` opcodes) instead of total changed-word count.
The flag threshold (`SUBSTITUTION_MAX_GROUPS`) was set from a live
measurement, not estimated: `experiments/debug_ab3_detector.py`, run
against the real server, dumped the actual opcode breakdown for a genuine
Stage-1 pair (both the enumerated name and the per-probe random
condition-dummy change at once, and the condition region is itself split
in two by the fixed `_CONDITION_FILLER` boilerplate — 3 contiguous diff
regions, confirmed) and a genuine Stage-2 pair (name fixed, only the
condition changes — 2 regions, confirmed). The threshold is set to 3,
covering both exactly. An initial attempt at normalising the *size* of
each region via run-length-collapsing the repeated padding (rather than
raising the threshold) was tried and measured to not work — collapsing
shrank each region's word count but not the *number* of regions, so
Stage-1 stayed unflagged under that approach; the simpler threshold-based
fix, now backed by the measurement above, is what's shipped.
**Full fix history, including a regression caught before it reached
production numbers.** Live-confirmed (`debug_ab3_detector.py`, real
server): the group-count fix above made `max_suspicion` for the debugged
victim jump from a flat 0.500 (original bug) to 1.000, with ALERT firing
at probe 2 — but re-running the Issue #23 regression check
(`run_probe_detection_eval.py --backend mock`) straight after, as planned,
caught a real problem before it went any further: **benign_repeated and
benign_bursty FPR jumped from 0% to 96.7%**. Counting diff *groups* alone
can't distinguish "one candidate value padded to fill a KV-cache block,
repeated 150+ times" (should flag) from "a short but completely different
sentence" (should not flag) — both register as just one contiguous diff
group, regardless of size. **Corrected fix:** `_feature_substitution` now
counts *distinct* words across all differing regions (set union of both
sides, `_distinct_words_changed`), not diff-group count or raw word count.
A padded/repeated value collapses to its few distinct words no matter how
many times it repeats or how repetitions interleave (this also fixes a
blind spot in an earlier discarded run-length-collapsing idea, which only
caught consecutive identical words and missed alternating multi-word
values like "mary smith mary smith..."); genuinely different content
keeps its full distinct-word count. Measured (offline, no GPU needed, so
verified directly rather than estimated): the short synthetic attack
prompts in `run_probe_detection_eval.py` measure 2–4 distinct words
changed per pair; `benign_repeated`/`benign_bursty` pairs measure 9–16.
`SUBSTITUTION_MAX_DISTINCT = 6` sits in that gap with margin on both
sides. Re-running the full `ProbeDetector` offline against both benign
workloads confirms **0 alerts on both** (FPR regression fixed) while
`linear_enum` still alerts at probe 1 (TPR preserved).

**Root cause of the Stage-1 gap, found and fixed (2026-11-13) by printing
actual region text instead of continuing to guess from counts.** The
12-distinct-words figure above was itself an artifact, not the true
content difference. Printing the literal words in each region showed the
same underlying candidate value appearing in **more than one diff region
with inconsistent trailing punctuation** — e.g. the condition-dummy hash
appears once as `"diabetes_8a7b6a97."` (right before a sentence boundary
elsewhere in the padding) and again as `"diabetes_8a7b6a97"` (mid-run, no
period), and `_distinct_words_changed` was summing each region's distinct
set *independently*, counting the same value twice. Fix: compute one
global set union across *all* differing regions combined (not summed
per-region), with trailing punctuation stripped before comparing. Using
the real reported word sets from the live run, this reduces the Stage-1
pair to exactly **6** distinct words changed (2 old name words + 2 new
name words + 1 old condition-hash + 1 new condition-hash — now flagged,
right at the threshold) and improves the Stage-2 pair from 4 to **2**
(the same double-counted-hash issue was present there too, just not
enough to matter before).

**Fully confirmed live (2026-11-13), both on the real attack and on the
official Issue #23 evaluation.** Re-running `debug_ab3_detector.py`
against the real server with this version of `probe_detector.py`: Stage-1
now measures exactly 6 distinct words changed as predicted, `substitution`
jumps to 1.0 by probe 2, and ALERT fires at **probe 2** (score 0.910),
matching the pre-regression projection from earlier in this section;
`max_suspicion` for the full run is **1.000**. Immediately after,
`run_probe_detection_eval.py --backend mock` was re-run for real (not
simulated offline) and produced `probe-detect-20261113-final.json`, which
supersedes the original Sep 21 result referenced in Section 6.5:
`benign_repeated` and `benign_bursty` both still measure **0% FPR**,
`linear_enum`/`two_stage`/`low_rate` all measure **98% TPR**, and
static→dynamic ASR reduction is **66–67%** across all three attack
workloads — materially identical to the numbers reported before any of
this (Section 6.5), confirming the fix fully restores the original
intended behaviour while also correctly catching the real attack's Stage
1, which the original un-fixed detector never did. This closes the AB3
ablation anomaly investigation at the detector level. **Section 6.5's
source-file citation should be updated to `probe-detect-20261113-final.json`**
(the table's numbers themselves are unchanged, so no value needs editing,
only the citation).

**Confirmed end-to-end (2026-11-15).** The Issue #10 ablation was re-run
for real on all 20 victims (Section 6.7): AB3 now blocks **100% of
attacks after a median of 2 probes**, exactly as the detector-level fix
predicted. This closes the AB3 ablation anomaly completely — from "blocks
nothing" (the original Sep 30 bug) to "blocks everything almost
immediately" (confirmed live). The one caveat worth carrying forward is
not about the fix itself but about this ablation's victim pool: because
every victim's static content risk is already HIGH (Section 6.7), the
content gate short-circuits before the behaviour detector ever runs in
the `FULL` condition, so this run cannot demonstrate behaviour detection's
marginal value *on top of* content detection — only that each
independently handles this particular (always-high-risk) pool. See
Section 6.7 for the full table and Section 8 for the follow-up this
suggests.

---

## 8. Future Work

With more time, in priority order:
1. **Run the Issue #10 final same-testbed benchmark** against the current
   pipeline — the only `experiments/results/final/` runs predate the D5
   defense, the `_feature_substitution` fix, and the Section 6.2–6.7
   updates. The ablation re-run (Section 6.7) and detector fix are now
   done and confirmed live, so this is the next concrete step, not
   blocked on anything else.
2. **Re-run the Section 6.7 ablation with a victim pool that includes
   MEDIUM/LOW static content risk**, not only always-HIGH-risk two-stage
   attack records, so `FULL`'s behaviour-detection component actually gets
   exercised instead of being short-circuited by the content gate every
   time (Section 6.7's caveat) — this is the only way to measure
   behaviour detection's marginal contribution on top of content
   detection, which the current ablation cannot show.
3. Re-run the EERQ-improvement baseline on the *same* model as the
   canonical two-stage run to remove the model/algorithm confound noted in
   Section 7.
4. Investigate and explain the non-monotonic ASR-vs-load relationship
   (Section 6.2) with a larger per-level victim count.
5. Port the two-stage reconstruction algorithm to SGLang's specific
   cache/block semantics rather than reporting the current 6.7% as a final
   number.
6. Complete the literature review (Section 2) and position the
   risk+behaviour-adaptive defense relative to prior PII-gated caching and
   timing-side-channel-defense work.

---

## 9. Conclusion

Automatic prefix caching in LLM-serving backends creates a timing side
channel that is practically exploitable: a two-stage adaptive attack
recovers 68% of victims' private fields (19.4× more query-efficient than
linear search) from a near-perfect timing oracle (AUC ≈ 1.0) that is
robust to multi-tenant load and transfers across serving backends even
when the reconstruction algorithm itself does not. A risk-adaptive,
behaviour-aware cache-isolation policy closes the attack (0% residual
success) at under 1% performance overhead, roughly two orders of magnitude
cheaper than a naive binary-isolation defense, while a controlled
error-injection study shows the defense's security is directly and
predictably tied to the quality of its underlying PII detector. The
project's negative results (the 68%-vs-80%-target gap, the SGLang
reconstruction failure, the non-monotonic load behaviour, and the AB3
ablation anomaly) are reported rather than hidden, per the project's own
Research Reporting Rule, and are the main remaining work.

---

## References

_To be completed from the literature review (Section 2) — do not submit
with placeholder citations._

1. _[Author et al., Year] Title. Venue. URL._
2.

---

## Appendix

- Full claim-to-evidence traceability: `docs/paper/claim_evidence_matrix.md`
- Raw results referenced above: `experiments/results/kv_week13_final*.json`,
  `load-test-2026-10-19-3ecbe7cf.json`,
  `backend-cmp-2026-10-28-f16ac019.json`,
  `defense-eval-v2-20261018.json`,
  `probe-detect-20261027-fixed.json/`,
  `pii-error-prop-2026-09-21-2a68b8a3.json`,
  `natural-error-realistic-2026-11-03-2d883ac2.json`,
  `ablation-2026-09-30-92477891.json`.
- Figures: `experiments/figures/`.
- Reproduction: `python experiments/reproduce_paper.py --run-dir <dir>`
  (see Section 4; regenerates every number/figure above from raw data and
  fails loudly rather than defaulting if something is missing).