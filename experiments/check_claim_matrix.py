#!/usr/bin/env python3
"""
experiments/check_claim_matrix.py
==================================
Check every numeric claim in docs/paper/claim_evidence_matrix.md against the
committed result files, so the matrix (and the report that uses the same
numbers) cannot drift from the data.

This script is intentionally not a markdown parser. It holds the value the
matrix states for each claim and asserts it against the live data. When a
number in the matrix changes, change the matching line here in the same commit.

Run `python experiments/generate_paper_numbers.py` first.

Usage
-----
  python experiments/check_claim_matrix.py
  python experiments/check_claim_matrix.py --strict   # exit 1 on any failure
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_RES = _REPO / "experiments" / "results"
_FIGS = _REPO / "experiments" / "figures"

NATURAL = "natural-error-realistic-2026-12-06-f80d23ea.json"
PRIMARY = "vllm-20261118-183558-892f4bdf"
G1 = "vllm-20261202-060531-17b69102"
G3 = "sglang-20261205-090839-ec174520"


def _load(p: Path):
    if not p.exists():
        print(f"[FAIL] missing artifact: {p}")
        return None
    return json.loads(p.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    failures: list[str] = []

    def check(name, got, want, tol=0.0):
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            ok = abs(got - want) <= tol
        else:
            ok = got == want
        print(f"  {'OK  ' if ok else 'FAIL'} {name}: matrix {want!r}, data {got!r}")
        if not ok:
            failures.append(name)

    pn = (_load(_RES / "paper_numbers.json") or {}).get("numbers", {})
    v = lambda k: pn.get(k, {}).get("value")

    print("=== Attack ===")
    check("vocab_size", v("vocab_size"), 2000)
    check("H0 bits", v("prior_entropy_bits"), round(math.log2(2000), 4))
    check("canonical n", v("canonical_n_victims"), 50)
    check("canonical exact recovery", v("canonical_exact_recovery_rate"), 0.98)
    check("raw-vs-summary mismatches", v("canonical_raw_vs_summary_mismatches"), 0)
    check("name gate AUC", v("canonical_name_gate_auc"), 0.986)
    check("condition gate AUC", v("canonical_condition_gate_auc"), 1.0)
    check("T1 ms", v("canonical_t1_threshold_ms"), 492.48, 0.01)
    check("T2 ms", v("canonical_t2_threshold_ms"), 162.83, 0.01)
    check("canonical mean queries", v("canonical_mean_queries"), 79.44, 0.01)
    check("canonical EERQ", v("canonical_eerq"), 0.138, 0.0005)
    check("earlier run exact recovery", v("earlier_run_exact_recovery_rate"), 0.68)
    check("G4 A2 exact", v("same_setup_a2_exact"), "30/30")
    check("G4 A1 exact", v("same_setup_a1_exact"), "30/30")
    check("G4 A2 mean Q", v("same_setup_a2_mean_queries"), 93.27, 0.01)
    check("G4 A1 mean Q", v("same_setup_a1_mean_queries"), 1086.77, 0.01)
    check("G4 A2 EERQ", v("same_setup_a2_eerq"), 0.1176, 0.0001)
    check("G4 A1 EERQ", v("same_setup_a1_eerq"), 0.0101, 0.0001)
    check("G4 EERQ ratio", v("same_setup_eerq_ratio_a2_over_a1"), 11.7, 0.05)
    check("primary A2 exact", v("primary_a2_exact"), "18/18")
    check("primary A1 exact", v("primary_a1_exact"), "9/9")
    check("primary EERQ ratio", v("primary_eerq_ratio_a2_over_a1"), 12.6, 0.05)
    check("primary oracle AUC", v("primary_oracle_auc_hit_vs_miss"), 1.0)
    for lv, want in zip(("L0", "L1", "L2", "L3", "L4"), ("30/30",) * 4 + ("29/30",)):
        check(f"load {lv}", v(f"load_{lv}_exact"), want)
    check("SGLang run", v("sglang_run_id"), G3)
    check("SGLang A2 D0 L0", v("sglang_a2_exact"), "9/9")
    check("SGLang oracle AUC", v("sglang_oracle_auc_hit_vs_miss"), 1.0)

    print("\n=== Defenses ===")
    prim = _load(_RES / "final" / PRIMARY / "processed" / "metrics.json") or {}
    g1 = _load(_RES / "final" / G1 / "processed" / "metrics.json") or {}
    g3 = _load(_RES / "final" / G3 / "processed" / "metrics.json") or {}
    sec = lambda m, k: (lambda s: f"{s['k_exact']}/{s['n']}" if s else None)(m.get("security", {}).get(k))
    for d in ("D1_full_isolation", "D2_tenant_salt", "D3_binary_pii", "D4_risk_adaptive"):
        check(f"primary {d}", sec(prim, f"A2|{d}|fnr=0.0|L0"), "0/18")
    check("G1 P1", sec(g1, "A2|P1_presidio_semantic|fnr=0.0|L0"), "0/18")
    check("primary D5", sec(prim, "A2|D5_risk_behavior|fnr=0.0|L0"), "1/18")
    check("primary D4 FNR 0", sec(prim, "A2|D4_risk_adaptive|fnr=0.0|L0"), "0/18")
    check("primary D4 FNR 1.0", sec(prim, "A2|D4_risk_adaptive|fnr=1.0|L0"), "18/18")
    for d, want in (("D2_tenant_salt", 4.8), ("D3_binary_pii", 83.5), ("D4_risk_adaptive", 111.2),
                    ("D5_risk_behavior", 305.8), ("D1_full_isolation", 467.8),
                    ("AB2_content_confidence", 107.9), ("AB3_behavior_only", 115.9),
                    ("P1_presidio_semantic", 215.9)):
        check(f"overhead {d}", v(f"overhead_p50_pct_{d}"), want, 0.05)
    check("G1 sensitive requests shared under D4", g1.get("perf", {}).get("D4_risk_adaptive|L0", {})
          .get("sensitive_share_rate"), 0.0)
    for d in ("D1_full_isolation", "D2_tenant_salt", "D3_binary_pii", "D4_risk_adaptive",
              "D5_risk_behavior", "AB2_content_confidence", "AB3_behavior_only", "P1_presidio_semantic"):
        check(f"SGLang {d}", sec(g3, f"A2|{d}|fnr=0.0|L0"), "0/9")
    pf3 = g3.get("perf", {})
    base = pf3.get("D0_no_defense|L0", {}).get("p50")
    for d, want in (("D2_tenant_salt", 63.4), ("D4_risk_adaptive", 147.2), ("D3_binary_pii", 195.8),
                    ("D5_risk_behavior", 464.6), ("D1_full_isolation", 580.8)):
        p = pf3.get(f"{d}|L0", {}).get("p50")
        check(f"SGLang overhead {d}", round(100 * (p / base - 1), 1) if p and base else None, want, 0.05)

    nat = _load(_RES / NATURAL) or {}
    bd = nat.get("benchmark_detector", {})
    r = lambda x: round(x, 2) if isinstance(x, (int, float)) else x
    check("natural benchmark MEDICAL FNR", r(bd.get("MEDICAL", {}).get("fnr_d3")), 0.76)
    check("natural benchmark MEDICAL FNR no name", r(bd.get("MEDICAL", {}).get("fnr_d3_no_name")), 0.95)
    check("natural benchmark ENTERPRISE FNR", r(bd.get("ENTERPRISE_CONFIDENTIAL", {}).get("fnr_d3")), 0.70)
    check("natural benchmark ENTERPRISE FNR no name",
          r(bd.get("ENTERPRISE_CONFIDENTIAL", {}).get("fnr_d3_no_name")), 0.88)
    check("natural PresidioGate MEDICAL FNR", r(nat.get("MEDICAL", {}).get("overall_fnr")), 0.36)
    check("natural PresidioGate ENTERPRISE FNR", r(nat.get("ENTERPRISE_CONFIDENTIAL", {}).get("overall_fnr")), 0.20)

    print("\n=== Analytical ===")
    check("E[Q] analytical", v("e_q_theoretical_twostage"), 79.2)
    check("M3 ASR reduction (estimate)", v("m3_asr_reduction_estimate"), 0.9995)

    print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
    return 1 if (failures and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
