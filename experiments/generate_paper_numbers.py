#!/usr/bin/env python3
"""
experiments/generate_paper_numbers.py
======================================
Issue #18 (Issue 3) deliverable: extract every quantitative number used in
docs/final-report.md from committed result files and write them to

    experiments/results/paper_numbers.json

Every value carries a tag:
  "empirical"              measured directly in an experiment
  "derived_from_empirical" computed from measured values (e.g. EERQ = H0 / mean Q)
  "analytical_simulated"   analytical model / estimate, never a measurement

No hand-typed fallbacks: if a source file is missing the value is
"MISSING_ARTIFACT" and the script reports it.

Efficiency metric: EERQ (expected entropy reduction per query)
  EERQ = H0 / mean(Q), H0 = log2(2000) = 10.9658 bits.
This is a ratio of means over all victims of a run. (The older "BLQ" name and
its mean-of-ratios variant are no longer used.)

Usage
-----
  python experiments/generate_paper_numbers.py
  python experiments/generate_paper_numbers.py --require-all
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_RESULTS = _REPO / "experiments" / "results"
_FINAL = _RESULTS / "final"
_FIGS = _REPO / "experiments" / "figures"

MISSING = "MISSING_ARTIFACT"
H0 = math.log2(2000)

# Run ids used by the report (docs/final-report.md, run table)
CANONICAL = "kv_week13_final_rerun.json"          # Issue 2 canonical n=50 run
EARLIER = "kv_week13_final.json"                  # earlier n=50 run (drift failure)
PRIMARY = "vllm-20261118-183558-892f4bdf"         # final benchmark, vLLM
G1 = "vllm-20261202-060531-17b69102"              # defense perf, realistic benign docs
G4 = "vllm-20261204-210154-bba89b89"              # A1 vs A2, same 30 victims
G2 = "load-test-2026-12-02-64b4293c.json"         # load test


def _load(p: Path):
    if not p.exists():
        return None
    with open(p) as fh:
        return json.load(fh)


def _metrics(run_id: str):
    return _load(_FINAL / run_id / "processed" / "metrics.json")


def _latest_sglang_run():
    runs = sorted(d.name for d in _FINAL.glob("sglang-*")
                  if (d / "processed" / "metrics.json").exists())
    return runs[-1] if runs else None


def _v(value, tag, source, note=None):
    out = {"value": MISSING if value is None else value, "tag": tag, "source": source}
    if note:
        out["note"] = note
    return out


def _sec(m, key):
    return (m or {}).get("security", {}).get(key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-all", action="store_true",
                    help="exit 1 if any value is MISSING_ARTIFACT")
    args = ap.parse_args()

    nums: dict = {}

    # ── Search space ─────────────────────────────────────────────────────────
    nums["vocab_size"] = _v(2000, "empirical", "kv_attack: 100 names x 20 conditions")
    nums["prior_entropy_bits"] = _v(round(H0, 4), "derived_from_empirical", "log2(2000)")

    # ── Canonical n=50 run (Issue 2) ─────────────────────────────────────────
    can = _load(_RESULTS / CANONICAL)
    agg = (can or {}).get("aggregate", {})
    cal = (can or {}).get("calibration", {})
    src = f"experiments/results/{CANONICAL}"
    nums["canonical_n_victims"] = _v(agg.get("n_victims"), "empirical", f"{src}:aggregate.n_victims")
    nums["canonical_exact_recovery_rate"] = _v(agg.get("success_rate"), "empirical", f"{src}:aggregate.success_rate")
    nums["canonical_mean_queries"] = _v(agg.get("mean_total_api_calls"), "empirical", f"{src}:aggregate.mean_total_api_calls")
    nums["canonical_eerq"] = _v(
        round(H0 / agg["mean_total_api_calls"], 4) if agg.get("mean_total_api_calls") else None,
        "derived_from_empirical", f"{src}: H0 / aggregate.mean_total_api_calls")
    for k in ("t1_threshold_ms", "t2_threshold_ms", "hit_mean_ms", "miss_mean_ms"):
        nums[f"canonical_{k}"] = _v(round(cal[k], 2) if k in cal else None, "empirical", f"{src}:calibration.{k}")

    # Separability computed from the raw probes by generate_figures.py
    prov = _load(_FIGS / "issue2_provenance.json") or {}
    orc = prov.get("oracle_from_raw", {})
    for label, key in (("name_gate_auc", "Stage-1"), ("condition_gate_auc", "Stage-2")):
        hit = next((v for k, v in orc.items() if k.startswith(key)), None)
        nums[f"canonical_{label}"] = _v(round(hit["roc_auc"], 3) if hit else None, "empirical",
                                        "experiments/figures/issue2_provenance.json:oracle_from_raw")
    nums["canonical_raw_vs_summary_mismatches"] = _v(
        len(prov["raw_to_summary_check"]["mismatches"]) if "raw_to_summary_check" in prov else None,
        "empirical", "issue2_provenance.json:raw_to_summary_check")

    # Earlier n=50 run (same setup, calibration drift) — reported as negative result
    ear = (_load(_RESULTS / EARLIER) or {}).get("aggregate", {})
    nums["earlier_run_exact_recovery_rate"] = _v(
        ear.get("success_rate"), "empirical", f"experiments/results/{EARLIER}:aggregate.success_rate",
        "same model/seed/victims/algorithm as canonical; failures caused by miss-latency drift below T1")

    # ── A1 vs A2 on the same victims (G4) and final benchmark (primary) ──────
    for tag, run in (("same_setup", G4), ("primary", PRIMARY)):
        m = _metrics(run)
        a2 = _sec(m, "A2|D0_no_defense|fnr=0.0|L0")
        a1 = _sec(m, "A1|D0_no_defense|fnr=0.0|L0")
        src = f"experiments/results/final/{run}/processed/metrics.json:security"
        for name, s in (("a2", a2), ("a1", a1)):
            nums[f"{tag}_{name}_exact"] = _v(f"{s['k_exact']}/{s['n']}" if s else None, "empirical", src)
            nums[f"{tag}_{name}_mean_queries"] = _v(round(s["queries"]["mean"], 2) if s else None, "empirical", src)
            nums[f"{tag}_{name}_eerq"] = _v(round(H0 / s["queries"]["mean"], 4) if s else None,
                                            "derived_from_empirical", f"{src}: H0 / queries.mean")
        nums[f"{tag}_eerq_ratio_a2_over_a1"] = _v(
            round(a1["queries"]["mean"] / a2["queries"]["mean"], 1) if a1 and a2 else None,
            "derived_from_empirical", f"{src}: mean Q(A1) / mean Q(A2)")
    m = _metrics(PRIMARY)
    nums["primary_oracle_auc_hit_vs_miss"] = _v(
        (m or {}).get("oracle", {}).get("D0_no_defense", {}).get("auc_hit_vs_miss"), "empirical",
        f"experiments/results/final/{PRIMARY}/processed/metrics.json:oracle")

    # ── Load (G2) ────────────────────────────────────────────────────────────
    lt = _load(_RESULTS / G2)
    for lv in (lt or {}).get("levels", []):
        a = lv.get("attack", {})
        nums[f"load_{lv['level']}_exact"] = _v(
            f"{a.get('exact_recovery_count')}/{a.get('n_victims')}", "empirical",
            f"experiments/results/{G2}:levels[{lv['level']}].attack")
    if lt is None:
        nums["load_levels"] = _v(None, "empirical", f"experiments/results/{G2}")

    # ── Second backend: SGLang (G3) ──────────────────────────────────────────
    sg = _latest_sglang_run()
    m = _metrics(sg) if sg else None
    s = _sec(m, "A2|D0_no_defense|fnr=0.0|L0")
    src = f"experiments/results/final/{sg}/processed/metrics.json" if sg else "experiments/results/final/sglang-*"
    nums["sglang_run_id"] = _v(sg, "empirical", "experiments/results/final/")
    nums["sglang_a2_exact"] = _v(f"{s['k_exact']}/{s['n']}" if s else None, "empirical", f"{src}:security")
    nums["sglang_oracle_auc_hit_vs_miss"] = _v(
        (m or {}).get("oracle", {}).get("D0_no_defense", {}).get("auc_hit_vs_miss"), "empirical", f"{src}:oracle")

    # ── Defense cost (G1, L0, realistic benign workload) ─────────────────────
    m = _metrics(G1)
    pf = (m or {}).get("perf", {})
    base = pf.get("D0_no_defense|L0", {}).get("p50")
    for d in ("D1_full_isolation", "D2_tenant_salt", "D3_binary_pii", "D4_risk_adaptive",
              "D5_risk_behavior", "AB2_content_confidence", "AB3_behavior_only", "P1_presidio_semantic"):
        p = pf.get(f"{d}|L0", {}).get("p50")
        nums[f"overhead_p50_pct_{d}"] = _v(
            round(100 * (p / base - 1), 1) if p and base else None, "derived_from_empirical",
            f"experiments/results/final/{G1}/processed/metrics.json:perf['{d}|L0'].p50 vs D0")

    # ── Analytical values (never presented as measurements) ──────────────────
    nums["e_q_theoretical_twostage"] = _v(79.2, "analytical_simulated",
                                          "kv_attack/two_stage_victim_seeder.py",
                                          "E[Q] of the two-stage attack, analytical")
    nums["eerq_theoretical_twostage"] = _v(round(H0 / 79.2, 4), "analytical_simulated", "H0 / 79.2")
    pareto = _load(_RESULTS / "kv_pareto_final.json") or {}
    nums["m3_asr_reduction_estimate"] = _v(
        (pareto.get("m3") or {}).get("asr_reduction"), "analytical_simulated",
        "experiments/results/kv_pareto_final.json:m3.asr_reduction",
        "M3 Presidio-gated isolation: analytical estimate, NOT measured")

    # ── Checks ───────────────────────────────────────────────────────────────
    failures: list[str] = []
    if isinstance(nums["canonical_n_victims"]["value"], int) and nums["canonical_n_victims"]["value"] < 30:
        failures.append("canonical run has < 30 victims")
    if nums["canonical_raw_vs_summary_mismatches"]["value"] not in (0, MISSING):
        failures.append("raw probes do not reproduce the canonical summary")
    missing = [k for k, v in nums.items() if v["value"] == MISSING]
    if missing:
        failures.append(f"values MISSING: {missing}")

    out = {
        "_meta": {
            "description": "Numbers used in docs/final-report.md, extracted from committed result files.",
            "generated_by": "experiments/generate_paper_numbers.py",
            "metric": "EERQ = H0 / mean(Q) (ratio of means), H0 = log2(2000)",
            "assertion_failures": failures,
            "missing_values": missing,
        },
        "numbers": nums,
    }
    out_path = _RESULTS / "paper_numbers.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"[generate_paper_numbers] wrote {len(nums)} values -> {out_path}")
    for k, v in nums.items():
        print(f"  {k:45} {v['value']!s:>14}  [{v['tag']}]")
    if failures:
        print(f"\n[WARN] {len(failures)} check(s) failed:")
        for f in failures:
            print(f"  - {f}")
        if args.require_all:
            sys.exit(1)
    else:
        print("[OK] all checks passed")


if __name__ == "__main__":
    main()
