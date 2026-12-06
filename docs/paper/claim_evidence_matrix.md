# Claim-Evidence Matrix

Every quantitative claim in `docs/final-report.md`, mapped to the committed result file it comes from.
Numbers are extracted by `experiments/generate_paper_numbers.py` into
`experiments/results/paper_numbers.json`; `experiments/check_claim_matrix.py` checks every numeric row
below against those files and fails if they differ.

Tags: **E** = measured, **D** = derived from measured values, **A** = analytical estimate (never presented
as a measurement).

Last updated: 2026-12-06 (replaces all earlier versions; superseded claims are listed at the end).

## Runs

| Id | Result path (`experiments/results/...`) | Git / tree |
|---|---|---|
| canonical | `kv_week13_final_rerun.json` + `.raw_probes.jsonl` | command reconstructed (report Sec. 5.4) |
| earlier | `kv_week13_final.json` | - |
| primary | `final/vllm-20261118-183558-892f4bdf` | `5bc8268`, dirty |
| G1 | `final/vllm-20261202-060531-17b69102` | `1c3dabd`, clean |
| G1b | `final/vllm-20261204-064714-71475628` | `2620ff0`, clean |
| G2 | `load-test-2026-12-02-64b4293c.json` | `669b0ab`, clean |
| G3 | `final/sglang-20261205-090839-ec174520` | `dc3e37b`, clean |
| G4 | `final/vllm-20261204-210154-bba89b89` | `a03f9f4`, clean |
| natural | `natural-error-realistic-2026-12-06-f80d23ea.json` | `bc00b5d`, clean |

## Attack (report Sec. 6.1-6.5)

| Claim | Value | Source | Tag |
|---|---|---|---|
| Search space | 100 names x 20 conditions = 2,000; H0 = 10.9658 bits | `paper_numbers.json: vocab_size, prior_entropy_bits` | E / D |
| Canonical exact recovery (n = 50) | 49/50 (0.98) | canonical `aggregate.success_rate` | E |
| Raw probes reproduce the canonical summary | 0 mismatches over 50 victims, 3,107 probes | `experiments/figures/issue2_provenance.json` | E |
| Name gate ROC-AUC (partial hit vs miss) | 0.986 | `issue2_provenance.json: oracle_from_raw` | E |
| Condition gate ROC-AUC (full hit vs partial hit) | 1.000 | `issue2_provenance.json: oracle_from_raw` | E |
| Canonical calibrated T1 / T2 | 492.48 / 162.83 ms | canonical `calibration` | E |
| Canonical mean queries / EERQ | 79.44 / 0.138 bits per query | canonical `aggregate`; EERQ = H0 / mean Q | E / D |
| Earlier run of the same attack | 34/50 (0.68), calibration drift | earlier `aggregate.success_rate`, `issue2_failure_analysis.md` | E |
| A2 vs A1 on the same 30 victims | 30/30 vs 30/30; mean Q 93.27 vs 1,086.77; EERQ 0.1176 vs 0.0101 = **11.7x** | G4 `processed/metrics.json` | E / D |
| A2 vs A1 in the final benchmark | 18/18 vs 9/9; mean Q 88.39 vs 1,115.56 = **12.6x** | primary `processed/metrics.json` | E / D |
| Oracle AUC under D0, final benchmark | 1.000 | primary `oracle.D0_no_defense` | E |
| Load: exact recovery L0-L4 (0-20 tenants) | 30/30, 30/30, 30/30, 30/30, 29/30 | G2 `levels[*].attack` | E |
| SGLang final benchmark, A2 without defense | 9/9 at L0 (36/36 over L0-L3) | G3 `processed/metrics.json` | E |
| SGLang oracle AUC under D0 | 1.000 | G3 `oracle.D0_no_defense` | E |
| SGLang matched October comparison | 2/30; name-gate AUC 0.789 | `backend-cmp-2026-10-28-f16ac019.json`, `issue6_table_backend_comparison.md` | E |

## Defenses (report Sec. 6.6-6.9)

| Claim | Value | Source | Tag |
|---|---|---|---|
| Residual A2 recovery, D1-D4 and P1 | 0/18 each | primary (P1: G1) `security` | E |
| Residual A2 recovery, D5 | 1/18 (fallback guess) | primary `security` | E |
| Median TTFT overhead vs D0, benign workload L0 | D2 +4.8%, D3 +83.5%, D4 +111.2%, D5 +305.8%, D1 +467.8%, AB2 +107.9%, AB3 +115.9%, P1 +215.9% | G1 `perf['<defense>\|L0'].p50` | D |
| D4 decisions identical to D3 on the benign workload | yes (risk tier never engaged) | `issue7_table2_risk_action_mapping.md` | E |
| Behaviour detector catches the attack | every attack trial, within 2 requests, also at 3 req/min | G1b, `issue8_table1_detection_metrics.md` | E |
| Behaviour detector false positives | 98% of benign requests flagged | G1b, `issue8_benign_fp_diagnosis.md` | E |
| Injected FNR -> leakage, D4 | 0/18 at FNR 0 to 18/18 at FNR 1.0 | primary `security['A2\|D4_risk_adaptive\|fnr=*']` | E |
| Natural misses, benchmark detector (no PII reported) | MEDICAL 0.76 (0.95 without a name), ENTERPRISE 0.70 (0.88 without a name) | natural `benchmark_detector` | E |
| Natural misses, PresidioGate (M3 pipeline) | MEDICAL 0.36, ENTERPRISE 0.20 | natural | E |
| Benchmark workload sensitive requests missed | 0/272 | G1 `perf['D4_risk_adaptive\|L0'].sensitive_share_rate` | E |
| SGLang: all defenses at FNR 0 | 0/9 each | G3 `security` | E |
| SGLang overhead | D2 +63.4%, D4 +147.2%, D3 +195.8%, D5 +464.6%, D1 +580.8% | G3 `perf` | D |

## Analytical values (never presented as measurements)

| Claim | Value | Source | Tag |
|---|---|---|---|
| Expected queries of the two-stage attack | E[Q] = 79.2, EERQ 0.1385 | `two_stage_victim_seeder.py` | A |
| M3 selective isolation ASR reduction | 99.95% | `kv_pareto_final.json: m3` | A |

## Superseded claims

| Earlier claim | Replaced by |
|---|---|
| 68% exact recovery as the canonical result | 49/50 canonical run; 34/50 reported as calibration drift |
| 19.4x / 11.52x / 24.14x improvement, "BLQ" 0.347 | 11.7x on the same victims (G4), EERQ = H0 / mean Q (ratio of means) |
| "100% recovery" | only within the bounded 2,000-pair space, in specific runs |
| Oracle AUC 0.9999 on vLLM and SGLang (analytical, capped) | measured values above |
| Load test n = 30/level with non-monotonic ASR | G2 |
| D4/D5 < 1% overhead vs 49% for D3 | measured overheads above |
| Static 68% -> dynamic 1.1-1.7% ASR (formula on mock backend) | G1b measurements |
| Linear 1:1 FNR -> leakage (APC off, formula) | measured FNR sweep |
| SGLang 0.5.19 | SGLang 0.5.20 |
