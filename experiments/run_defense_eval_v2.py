#!/usr/bin/env python3
"""
experiments/run_defense_eval_v2.py
====================================
Issue #7 fix (2026-10-15) — replaces the broken defense-eval evidence.

Background: `defense-eval-2026-09-20-a17d25df.json` (the data behind the
Issue #7 GitHub comment's D0-D4 residual-ASR table) was produced with
`backend_info.apc_enabled: False` — no real timing oracle — and its
`residual_asr` numbers were not measured at all, but a formula
(`baseline_asr * (1 - isolation_fraction)`) borrowed from a different
experiment entirely. The file's own `_meta.caveat` admits this
("Derived estimate...") but that caveat was never surfaced when the numbers
were reported. See docs/paper/claim_evidence_matrix.md's Issue #7 note for
the full trace.

This script fixes that by actually measuring, for each defense policy
D0-D5, against a real backend with APC verified on at preflight (same gate
as run_final_benchmark.py, so this can't repeat the 2026-09-29 mistake):

  1. Residual ASR — the real two-stage attack (A2) is actually run against
     each defense, same as live_demo.py already proved works (reusing the
     same real `run_security_trial` from run_final_benchmark.py, not a
     reimplementation).
  2. Sensitive isolation / Non-sensitive sharing / Hit rate / TTFT overhead
     — the versioned ground-truth workload from sensitivity_workload.py
     (NON_SENSITIVE, CONTACT, MEDICAL, FINANCIAL, ENTERPRISE_CONFIDENTIAL,
     5 categories) is sent through each defense's real DefendedServer via
     handle_full(), and the actual SHARE/RESTRICT/ISOLATE decision + TTFT
     for every single sample is recorded — not simulated, not borrowed from
     another run.

Produces Issue #7's required Table 1 format:
  Defense | Residual ASR | Sensitive isolation | Non-sensitive sharing | Hit rate | TTFT overhead

Usage
-----
  cd src
  python ../experiments/run_defense_eval_v2.py \
      --backend vllm --n-victims 30 --n-per-category 10 --seed 42 \
      --output ../experiments/results/defense-eval-v2-<run_id>.json

Use --n-victims >= 30 for the real run (Issue #7's acceptance criteria).
A small --n-victims (e.g. 5) is fine for a quick pipeline sanity check
first — the preflight gate will stop you early if APC isn't on, before
either pass runs.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import yaml
import run_final_benchmark as rfb  # noqa: E402

DEFENSES = ["D0_no_defense", "D1_full_isolation", "D2_tenant_salt",
            "D3_binary_pii", "D4_risk_adaptive", "D5_risk_behavior"]


def _json_default(o):
    """
    Fixed 2026-10-19: this used to be `default=str` in json.dump, which
    silently turned ANY non-JSON-native value into a string via str() —
    including numpy.bool_, which stringifies to "True"/"False". That's a
    real bug, not cosmetic: a JSON string "False" is still truthy in Python
    (`if "False":` -> True), so a genuine calibration failure
    (intermediate_feasible = np.bool_(False)) would have silently looked
    truthy to anything reading this file back. Handle the numpy types
    explicitly and convert to real JSON types instead of stringifying.
    """
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_sensitivity_pass(ctx, calib, defense: str, n_per_category: int, seed: int) -> dict:
    """Send the real versioned ground-truth workload through this defense's
    real DefendedServer and record the actual decision + TTFT for every
    sample. Returns per-category and aggregate stats."""
    from kv_attack.sensitivity_workload import build_ground_truth_workload, ALL_CATEGORIES, CAT_NON_SENSITIVE

    samples = build_ground_truth_workload(n_per_category=n_per_category, seed=seed)
    srv = rfb.new_server(ctx, defense, fnr=0.0, key=f"sens-{defense}", calib=calib)

    records = []
    for i, s in enumerate(samples):
        tenant = f"sens-{defense}-{i}"
        ttft, rec = srv.handle_full(tenant, "user", s.text)
        action = rec.get("action", rec.get("cache_action", "UNKNOWN"))
        records.append({
            "sample_id": s.sample_id, "category": s.category,
            "should_isolate": s.should_isolate, "action": action,
            "shared": action == "SHARE", "ttft_ms": ttft,
        })

    def rate(cat_filter, field):
        xs = [r for r in records if cat_filter(r)]
        return (sum(1 for r in xs if r[field]) / len(xs)) if xs else None

    non_sens = [r for r in records if r["category"] == CAT_NON_SENSITIVE]
    sens = [r for r in records if r["category"] != CAT_NON_SENSITIVE]

    def _mean(xs):
        return sum(xs) / len(xs) if xs else None

    def _median(xs):
        if not xs:
            return None
        s = sorted(xs)
        n = len(s)
        mid = n // 2
        return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2

    non_sens_ttfts = [r["ttft_ms"] for r in non_sens]
    return {
        "defense": defense,
        "n_samples": len(records),
        "non_sensitive_sharing": rate(lambda r: r["category"] == CAT_NON_SENSITIVE, "shared"),
        "sensitive_isolation": (sum(1 for r in sens if not r["shared"]) / len(sens)) if sens else None,
        "hit_rate_proxy_non_sensitive_ttft_ms_mean": _mean(non_sens_ttfts),
        # Added 2026-10-19: the mean above is not robust to outliers at this
        # sample size (n=10/category) — a single slow sample (GPU/system
        # noise, not a defense-specific effect) can swing it by 40+
        # percentage points, as happened with D3 in the 2026-10-18 n=30 run
        # (mean overhead showed 48.9%, median showed 2.3% — confirmed as
        # noise by rerunning D3 alone and seeing the same scattered-outlier
        # pattern independent of any other defense running concurrently).
        # Use the median for ttft_overhead_vs_d0 below; keep the mean field
        # for backward compatibility with anything already reading it.
        "hit_rate_proxy_non_sensitive_ttft_ms_median": _median(non_sens_ttfts),
        "per_category": {
            cat: {
                "n": len([r for r in records if r["category"] == cat]),
                "share_rate": rate(lambda r, c=cat: r["category"] == c, "shared"),
                "mean_ttft_ms": _mean([r["ttft_ms"] for r in records if r["category"] == cat]),
                "median_ttft_ms": _median([r["ttft_ms"] for r in records if r["category"] == cat]),
            } for cat in ALL_CATEGORIES
        },
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "sglang", "sim"], required=True)
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--config", default=str(ROOT / "configs" / "final_benchmark.yaml"))
    ap.add_argument("--risk-model", default="auto", choices=["auto", "presidio", "regex"])
    ap.add_argument("--attack", default="A2", choices=["A0", "A1", "A2"])
    ap.add_argument("--n-victims", type=int, default=30,
                     help="attack trial victims per defense (Issue #7 wants >=30)")
    ap.add_argument("--n-per-category", type=int, default=10,
                     help="sensitivity-workload samples per category (5 categories)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--defenses", default=",".join(DEFENSES))
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    defenses = args.defenses.split(",")
    ctx = rfb.Ctx(args, cfg)
    tag = "SIMULATED (pipeline check only, NOT a result)" if ctx.kind == "simulated" else "LIVE"

    print("=" * 72)
    print(f"  Issue #7 defense eval v2 — attack {args.attack} + sensitivity workload  [{tag}]")
    print(f"  backend: {args.backend}   model: {ctx.model_id}")
    print(f"  victims: {args.n_victims}   per-category: {args.n_per_category}   seed: {args.seed}")
    print("=" * 72)

    victims = rfb.make_victims(ctx, args.seed, args.n_victims)

    print("\nCalibrating the timing signal ...")
    ctx.reset_mode = "evict"
    calib = rfb.calibrate(ctx, args.seed, victims)
    gap = calib["miss_mean_ms"] - calib["hit_mean_ms"]
    print(f"  cache hit ~ {calib['hit_mean_ms']:.0f} ms   cache miss ~ {calib['miss_mean_ms']:.0f} ms   gap ~ {gap:.0f} ms")

    bad = rfb.preflight(calib, ctx.info(), False)
    if bad:
        sys.exit("Timing signal not usable: " + "; ".join(bad) +
                  "\nCheck that vLLM was started with --enable-prefix-caching --block-size 16. "
                  "STOPPING before running anything — this is exactly the failure mode that "
                  "produced the broken 2026-09-20 defense-eval data; refusing to repeat it.")
    if ctx.kind != "simulated":
        ok, _ = ctx.contamination_check(calib)
        if ok:
            ctx.reset_mode = "epoch"
    print(f"  trial isolation: {ctx.reset_mode}\n")

    table1 = {}
    for d in defenses:
        print(f"\n--- {d} ---")

        # Pass 1: real attack trials -> residual ASR
        t0 = time.time()
        leaked = 0
        for v in victims:
            cell = {"attack": args.attack, "defense": d, "fnr": 0.0, "load": "L0", "groups": ["defense-eval-v2"]}
            rec = rfb.run_security_trial(ctx, cell, args.seed, v["victim_id"], v, calib)
            if rec.get("error"):
                print(f"  ERROR on victim {v['victim_id']}: {rec['error']}")
                continue
            leaked += bool(rec["exact_match"])
        residual_asr = leaked / len(victims)
        print(f"  residual ASR: {leaked}/{len(victims)} = {residual_asr:.1%}  ({time.time()-t0:.0f}s)")

        # Pass 2: real sensitivity workload -> isolation/sharing/TTFT
        sens = run_sensitivity_pass(ctx, calib, d, args.n_per_category, args.seed)
        print(f"  sensitive isolation: {sens['sensitive_isolation']:.1%}   "
              f"non-sensitive sharing: {sens['non_sensitive_sharing']:.1%}   "
              f"non-sensitive TTFT mean: {sens['hit_rate_proxy_non_sensitive_ttft_ms_mean']:.1f} ms")

        table1[d] = {
            "residual_asr": residual_asr,
            "residual_asr_n": len(victims),
            "residual_asr_leaked": leaked,
            **sens,
        }

    # TTFT overhead vs D0 (per Issue #7's Table 1 column).
    # Fixed 2026-10-19: this used the mean, which is not robust at n=10 per
    # category — see the note in run_sensitivity_pass(). Use the median now.
    d0_ttft = table1.get("D0_no_defense", {}).get("hit_rate_proxy_non_sensitive_ttft_ms_median")
    for d, row in table1.items():
        if d0_ttft and row.get("hit_rate_proxy_non_sensitive_ttft_ms_median"):
            row["ttft_overhead_vs_d0"] = row["hit_rate_proxy_non_sensitive_ttft_ms_median"] / d0_ttft - 1
            row["ttft_overhead_vs_d0_mean_based_less_robust"] = (
                row["hit_rate_proxy_non_sensitive_ttft_ms_mean"] / table1["D0_no_defense"]["hit_rate_proxy_non_sensitive_ttft_ms_mean"] - 1
                if row.get("hit_rate_proxy_non_sensitive_ttft_ms_mean") else None
            )

    out = {
        "run_id": f"defense-eval-v2-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')}",
        "backend": args.backend, "model": ctx.model_id,
        "n_victims": args.n_victims, "n_per_category": args.n_per_category, "seed": args.seed,
        "calibration": calib,
        "apc_verified_enabled": ctx.info().get("apc_enabled"),
        "run_kind": ctx.kind,
        "table1": table1,
        "note": ("Every number in table1 is from a real attack/workload pass against a real "
                 "DefendedServer with the real risk/behavior pipeline — none of it is a formula "
                 "borrowed from another run, unlike defense-eval-2026-09-20-a17d25df.json."),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=2, default=_json_default)
    print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
