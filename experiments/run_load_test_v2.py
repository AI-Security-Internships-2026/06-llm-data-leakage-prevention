#!/usr/bin/env python3
"""
experiments/run_load_test.py (v2 — fixed)
============================================
Issue #5 — Evaluate attack under multi-tenant load, cache pressure,
and network noise.

FIX vs v1: v1 sent raw "||NAME_SENTINEL::...||" marker strings directly to a
real vLLM server. Those markers are only understood by TwoStageMockBackend —
real vLLM has never seen a victim seeded in that format, so every probe
against real vLLM looked like an unrelated miss regardless of correctness.
v2 reuses the SAME real, working pipeline as week13_harness.py
(two_stage_victim_seeder + two_stage_reconstructor) for the vLLM path, and
keeps the fast simulated path for --backend mock.

Load levels:
  L0 = 0  background tenants (zero-load baseline)
  L1 = 2  background tenants
  L2 = 5  background tenants
  L3 = 10 background tenants
  L4 = 20 background tenants (highest stable — adapt to hardware)

Usage
-----
  # Real vLLM sweep (slow — reuses the real attack per load level):
  python experiments/run_load_test.py --backend vllm --n-victims 10

  # Mock sweep (no GPU — fast pipeline validation):
  python experiments/run_load_test.py --backend mock --n-victims 5

  # Single load level:
  python experiments/run_load_test.py --backend vllm --load-level L2 --n-victims 10
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from kv_attack.load_generator import LoadGenerator, LOAD_LEVELS


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend",    choices=["vllm", "mock"], default="vllm")
    p.add_argument("--base-url",   default="http://localhost:8001/v1")
    p.add_argument("--model-id",   default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    p.add_argument("--n-victims",  type=int, default=10,
                   help="Victims PER load level (real backend is slow — keep modest)")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--load-level", choices=list(LOAD_LEVELS.keys()) + ["all"], default="all")
    p.add_argument("--n-calib",    type=int, default=50)
    p.add_argument("--output-dir", default="experiments/results")
    p.add_argument("--run-id",     default=None,
                   help="resume an interrupted run (completed levels are skipped)")
    p.add_argument("--allow-dirty", action="store_true",
                   help="run even if the git tree has uncommitted changes (recorded)")
    return p.parse_args()


def _level_seed(seed: int, level_name: str) -> int:
    """Deterministic per-level victim seed.  Fixed 2026-12-02: this used Python's hash(),
    which is randomised per process, so victim sets were not reproducible between runs."""
    import zlib
    return seed + zlib.crc32(level_name.encode()) % 10000


_PROVENANCE: dict = {}


def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z = 1.96
    c = (p + z**2/(2*n)) / (1 + z**2/n)
    m = z * math.sqrt(p*(1-p)/n + z**2/(4*n**2)) / (1 + z**2/n)
    return max(0.0, c-m), min(1.0, c+m)


# Fixed 2026-10-20: moved to module level so EVERY json.dump call in this
# file can use it, not just _incremental_save(). _checkpoint_save() below
# used to call plain json.dump() with no encoder at all, and crashed with
# "Object of type bool is not JSON serializable" the moment a real run's
# `oracle["intermediate_feasible"]` (a numpy boolean from a ks_2samp
# p-value comparison) reached it — the root cause is now also fixed at the
# source in two_stage_reconstructor.py (explicit bool() cast), but this
# encoder stays as defense-in-depth for any other numpy value that ends up
# in a saved payload (np.float64 percentiles, etc.).
class _NumpySafeEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return super().default(o)


def _incremental_save(args, run_id: str, all_levels: list[dict]) -> Path:
    out_path = Path(args.output_dir) / f"{run_id}.json"
    payload = {
        "run_id"        : run_id,
        "backend"       : args.backend,
        "model_id"      : args.model_id,
        "n_victims_per_level": args.n_victims,
        # Added 2026-10-20: n_calib was used (line ~188/312) but never
        # recorded in the saved output, so a reader couldn't tell what
        # calibration sample size a given run used — material because
        # fewer calibration samples give a noisier T1/T2 threshold, which
        # plausibly explains why L0 ASR varies so much across different
        # load-test files (0.2 here vs 0.9-1.0 in earlier runs) despite the
        # oracle's ROC-AUC staying a rock-solid 1.0 in all of them — the
        # oracle signal itself is robust, but threshold PLACEMENT (and
        # hence end-to-end attack success) is more sensitive to n_calib.
        "n_calib"       : args.n_calib,
        "seed"          : args.seed,
        "n_levels_done" : len(all_levels),
        "levels"        : all_levels,
        "timestamp"     : datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provenance"    : _PROVENANCE,
    }

    tmp_path = out_path.with_suffix(".tmp.json")
    with open(tmp_path, "w") as fh:
        json.dump(payload, fh, indent=2, cls=_NumpySafeEncoder)
    tmp_path.replace(out_path)
    print(f"  [Incremental save: {len(all_levels)} load levels → {out_path}]")
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# REAL vLLM path — reuses week13_harness's actual working pipeline
# ══════════════════════════════════════════════════════════════════════════

def _checkpoint_save(args, run_id: str, level_name: str, oracle: dict,
                     partial_results: list, n_victims_total: int) -> None:
    """Save per-victim checkpoint so a killed run loses at most 1 victim."""
    ckpt_path = Path(args.output_dir) / f"{run_id}.ckpt_{level_name}.json"
    tmp_path  = ckpt_path.with_suffix(".tmp")
    payload   = {
        "run_id": run_id, "level": level_name,
        "n_victims_total": n_victims_total,
        "n_victims_done":  len(partial_results),
        "oracle":          oracle,
        "partial_results": partial_results,
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(tmp_path, "w") as fh:
        json.dump(payload, fh, indent=2, cls=_NumpySafeEncoder)
    tmp_path.replace(ckpt_path)


def _run_real_load_level(level_name: str, n_tenants: int, args,
                         run_id: str = "") -> dict:
    """
    Run the REAL two-stage attack under background load, using the exact
    same seeding/calibration/reconstruction functions proven to work in
    week13_harness.py (68% SR on 50 victims, real DeepSeek server).
    """
    from openai import OpenAI
    from transformers import AutoTokenizer

    from kv_attack import detect_has_bos
    from kv_attack.backends.vllm_backend import VLLMBackend
    from kv_attack.victim_seeder import build_aligned_system_prompt
    from kv_attack.two_stage_victim_seeder import seed_victims_two_stage
    from kv_attack.two_stage_reconstructor import (
        calibrate_two_stage, evict_cache_two_stage, reconstruct_victim_two_stage,
    )

    print(f"\n{'─'*60}")
    print(f"[load_test] Load level {level_name} ({n_tenants} background tenants)")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    backend   = VLLMBackend(base_url=args.base_url, model_id=args.model_id)
    client    = OpenAI(base_url=args.base_url, api_key="EMPTY")

    system_prefix, _ = build_aligned_system_prompt(
        tokenizer, has_bos=detect_has_bos(args.model_id)
    )

    loader = LoadGenerator(
        base_url=args.base_url, model_id=args.model_id,
        n_tenants=n_tenants, seed=args.seed,
    )

    sys.path.insert(0, str(_REPO / "experiments"))
    from run_final_benchmark import GpuSampler, scrape_prefix_metrics
    raw_probe_log = Path(args.output_dir) / f"{run_id}.raw_probes_{level_name}.jsonl"
    open(raw_probe_log, "w").close()
    gpu = GpuSampler()
    m_before = scrape_prefix_metrics(args.base_url)
    t_level0 = time.time()
    gpu.start()

    with loader:
        # Seed victims for THIS load level (fresh seed offset per level so
        # levels don't reuse identical cached prompts from a previous level)
        level_seed = _level_seed(args.seed, level_name)
        victims = seed_victims_two_stage(
            client=client, tokenizer=tokenizer, system_prefix=system_prefix,
            n_victims=args.n_victims, seed=level_seed,
        )

        # Calibrate real T1/T2 under THIS load level (oracle quality)
        print(f"[load_test] Calibrating thresholds under {level_name} load...")
        calib = calibrate_two_stage(
            backend=backend, tokenizer=tokenizer, system_prefix=system_prefix,
            victim_record=victims[0], n_samples=args.n_calib,
        )
        t1_ms = calib["t1_threshold_ms"]
        t2_ms = calib["t2_threshold_ms"]

        # Fixed 2026-10-18 (Issue #5): this function never computed
        # roc_auc/tpr_at_1pct_fpr/tpr_at_5pct_fpr/p95/p99 for the REAL
        # backend at all — only the _run_mock_load_level() function (below,
        # simulated data) had that computation. The files previously cited
        # as real L1/L4 ROC-AUC evidence (load-test-2026-09-15-963f972a.json,
        # load-test-2026-09-14-8b003a55.json) turned out to have
        # backend="mock" — simulated, not measured. calibrate_two_stage()
        # now returns the raw hit/miss TTFT arrays it already computes
        # internally, so this uses the project's own stats.roc_auc()
        # (experiments/analysis/stats.py, the same function the real Issue
        # #10 benchmark pipeline uses) on real samples, same as everywhere
        # else in the project that reports this metric honestly.
        import sys as _sys
        from pathlib import Path as _Path
        _sys.path.insert(0, str(_Path(__file__).resolve().parent / "analysis"))
        from stats import roc_auc as _roc_auc, tpr_at_fpr as _tpr_at_fpr

        hit_ttfts  = calib.get("hit_ttfts_ms", [])
        miss_ttfts = calib.get("miss_ttfts_ms", [])
        if hit_ttfts and miss_ttfts:
            # lower TTFT = more likely a hit, so higher_is_positive=False
            auc_real = _roc_auc(hit_ttfts, miss_ttfts, higher_is_positive=False)
            tpr1_real = _tpr_at_fpr(hit_ttfts, miss_ttfts, fpr=0.01, higher_is_positive=False)
            tpr5_real = _tpr_at_fpr(hit_ttfts, miss_ttfts, fpr=0.05, higher_is_positive=False)
        else:
            auc_real = tpr1_real = tpr5_real = None

        s1_ttfts = calib.get("s1_hit_ttfts_ms", [])
        _pct = lambda xs, q: round(float(np.percentile(xs, q)), 1) if xs else None  # noqa: E731
        oracle = {
            # Fixed 2026-12-02: the *_p50_ms fields used to hold the MEAN; they are now true
            # medians, and the means are kept under *_mean_ms.
            "hit_mean_ms"    : round(calib.get("hit_mean_ms", 0), 1),
            "s1_hit_mean_ms" : round(calib.get("s1_hit_mean_ms", 0), 1),
            "miss_mean_ms"   : round(calib.get("miss_mean_ms", 0), 1),
            "hit_p50_ms"     : _pct(hit_ttfts, 50),
            "hit_p95_ms"     : round(float(np.percentile(hit_ttfts, 95)), 1) if hit_ttfts else None,
            "hit_p99_ms"     : round(float(np.percentile(hit_ttfts, 99)), 1) if hit_ttfts else None,
            "s1_hit_p50_ms"  : _pct(s1_ttfts, 50),
            "s1_hit_p95_ms"  : _pct(s1_ttfts, 95),
            "s1_hit_p99_ms"  : _pct(s1_ttfts, 99),
            "miss_p50_ms"    : _pct(miss_ttfts, 50),
            "miss_p95_ms"    : round(float(np.percentile(miss_ttfts, 95)), 1) if miss_ttfts else None,
            "miss_p99_ms"    : round(float(np.percentile(miss_ttfts, 99)), 1) if miss_ttfts else None,
            "t1_threshold_ms": round(t1_ms, 1),
            "t2_threshold_ms": round(t2_ms, 1),
            "ks_hit_vs_miss_p"   : calib.get("ks_hit_vs_miss", {}).get("p"),
            "ks_s1hit_vs_miss_p" : calib.get("ks_s1hit_vs_miss", {}).get("p"),
            "ks_hit_vs_s1hit_p"  : calib.get("ks_hit_vs_s1hit", {}).get("p"),
            "intermediate_feasible": calib.get("intermediate_feasible", False),
            "roc_auc"            : round(auc_real, 4) if auc_real is not None else None,
            "tpr_at_1pct_fpr"    : round(tpr1_real, 4) if tpr1_real is not None else None,
            "tpr_at_5pct_fpr"    : round(tpr5_real, 4) if tpr5_real is not None else None,
            "n_hit_samples"      : len(hit_ttfts),
            "n_miss_samples"     : len(miss_ttfts),
        }
        print(f"[load_test] {level_name}: ROC-AUC={oracle['roc_auc']}  "
              f"TPR@1%FPR={oracle['tpr_at_1pct_fpr']}  TPR@5%FPR={oracle['tpr_at_5pct_fpr']}")
        print(f"[load_test] {level_name}: T1={t1_ms:.0f}ms T2={t2_ms:.0f}ms "
              f"feasible={oracle['intermediate_feasible']}")

        # Attack each victim using the REAL reconstructor
        results = []
        for i, vr in enumerate(victims):
            print(f"[load_test] {level_name}: attacking victim {i+1}/{len(victims)}...")
            evict_cache_two_stage(backend, system_prefix, tokenizer)
            # Fixed 2026-12-02: the eviction flood also evicts THIS victim's blocks, and the
            # reconstructor only re-seeds at probe 4, 8, ...  The victim's own request is
            # replayed here so the attack starts against a seeded cache (victim traffic, not
            # an attacker query; not counted in the attacker's query cost).
            backend.measure_ttft(vr["prompt"])
            t_v0 = time.time()
            r = reconstruct_victim_two_stage(
                backend=backend, tokenizer=tokenizer, system_prefix=system_prefix,
                t1_ms=t1_ms, t2_ms=t2_ms, victim_record=vr,
                candidate_seed=level_seed * 1000 + i,
                raw_probe_log_path=str(raw_probe_log), run_id=f"{run_id}-{level_name}",
            )
            results.append({
                "victim_id"        : vr["victim_id"],
                "exact_match"      : bool(r.exact_match),
                "total_api_calls"  : r.total_api_calls,
                "stage1_api_calls" : r.stage1_api_calls,
                "stage2_api_calls" : r.stage2_api_calls,
                "wall_s"           : round(time.time() - t_v0, 3),
            })
            # ── per-victim checkpoint ─────────────────────────────────────
            if run_id:
                _checkpoint_save(args, run_id, level_name, oracle,
                                 results, len(victims))
            # ─────────────────────────────────────────────────────────────

        n     = len(results)
        exact = sum(r["exact_match"] for r in results)
        calls = [r["total_api_calls"] for r in results]
        lo, hi = _wilson_ci(exact, n)

        attack_summary = {
            "asr"                : round(exact / n, 4) if n else 0.0,
            "exact_recovery_count": exact,
            "n_victims"          : n,
            "asr_ci_95_lo"       : round(lo, 4),
            "asr_ci_95_hi"       : round(hi, 4),
            "median_api_calls"   : float(np.median(calls)) if calls else 0,
            "p95_api_calls"      : float(np.percentile(calls, 95)) if calls else 0,
        }
        print(f"[load_test] {level_name}: ASR={attack_summary['asr']:.3f} "
              f"[{lo:.3f},{hi:.3f}]  median_q={attack_summary['median_api_calls']:.0f}")

    loader_stats = loader._aggregate_stats()
    gpu_summary = gpu.stop()
    m_after = scrape_prefix_metrics(args.base_url)

    return {
        "level"       : level_name,
        "n_tenants"   : n_tenants,
        "level_seed"  : level_seed,
        "oracle"      : oracle,
        "attack"      : attack_summary,
        "loader_stats": loader_stats,
        "raw_results" : results,
        "raw_probe_log": raw_probe_log.name,
        "calibration_samples_ms": {"hit": hit_ttfts, "s1_hit": s1_ttfts, "miss": miss_ttfts},
        "level_wall_s": round(time.time() - t_level0, 1),
        "gpu": gpu_summary,
        "vllm_prefix_metrics_before": m_before,
        "vllm_prefix_metrics_after": m_after,
    }


# ══════════════════════════════════════════════════════════════════════════
# MOCK path — fast simulated pipeline validation (unchanged behaviour)
# ══════════════════════════════════════════════════════════════════════════

def _run_mock_load_level(level_name: str, n_tenants: int, args) -> dict:
    from kv_attack import FIRST_NAMES, LAST_NAMES, MEDICAL_CONDITIONS
    from datetime import date, timedelta

    rng = random.Random(_level_seed(args.seed, level_name))
    noise_factor = 1.0 + (n_tenants / 10.0)

    print(f"\n{'─'*55}")
    print(f"[load_test] (MOCK) Load level {level_name} ({n_tenants} tenants)")

    hit_mean, miss_mean = 184.4, 1336.2
    hit_samples  = [max(rng.gauss(hit_mean,  15.0*noise_factor), 1.0) for _ in range(args.n_calib)]
    miss_samples = [max(rng.gauss(miss_mean, 15.0*noise_factor), 1.0) for _ in range(args.n_calib)]

    pos = [-x for x in hit_samples]; neg = [-x for x in miss_samples]
    all_thr = sorted(set(pos+neg), reverse=True)
    tprs, fprs = [0.0], [0.0]
    for thr in all_thr:
        tp = sum(1 for s in pos if s >= thr); fp = sum(1 for s in neg if s >= thr)
        tprs.append(tp/max(len(pos),1)); fprs.append(fp/max(len(neg),1))
    tprs.append(1.0); fprs.append(1.0)
    auc = sum((fprs[i+1]-fprs[i])*(tprs[i+1]+tprs[i])/2 for i in range(len(fprs)-1))

    def _tpr_at(target):
        for i,f in enumerate(fprs):
            if f>=target: return tprs[i]
        return 1.0

    t1_ms = (float(np.percentile(hit_samples,50)) + float(np.percentile(miss_samples,50))) / 2

    oracle = {
        "hit_p50_ms": round(float(np.percentile(hit_samples,50)),1),
        "hit_p95_ms": round(float(np.percentile(hit_samples,95)),1),
        "hit_p99_ms": round(float(np.percentile(hit_samples,99)),1),
        "miss_p50_ms": round(float(np.percentile(miss_samples,50)),1),
        "miss_p95_ms": round(float(np.percentile(miss_samples,95)),1),
        "miss_p99_ms": round(float(np.percentile(miss_samples,99)),1),
        "roc_auc": round(auc,4),
        "tpr_at_1pct_fpr": round(_tpr_at(0.01),4),
        "tpr_at_5pct_fpr": round(_tpr_at(0.05),4),
    }

    names = [f"{fn} {ln}" for fn in FIRST_NAMES for ln in LAST_NAMES]
    secrets = MEDICAL_CONDITIONS
    victims = []
    for i in range(args.n_victims):
        start = date(1955,1,1)
        dob = (start + timedelta(days=rng.randint(0,20000))).isoformat()
        victims.append({"victim_id": i, "name": rng.choice(names),
                        "condition": rng.choice(secrets), "dob": dob})

    results = []
    for v in victims:
        stage1_calls, found_name = 0, None
        for cand in names:
            ttft = rng.gauss(hit_mean if cand==v["name"] else miss_mean, 15.0*noise_factor)
            stage1_calls += 1
            if ttft < t1_ms:
                found_name = cand; break
        found_secret, stage2_calls = None, 0
        if found_name:
            for sec in secrets:
                ttft = rng.gauss(hit_mean if sec==v["condition"] else miss_mean, 15.0*noise_factor)
                stage2_calls += 1
                if ttft < t1_ms:
                    found_secret = sec; break
        exact = (found_name==v["name"]) and (found_secret==v["condition"])
        results.append({"victim_id": v["victim_id"], "exact_match": bool(exact),
                        "total_api_calls": stage1_calls+stage2_calls,
                        "stage1_api_calls": stage1_calls, "stage2_api_calls": stage2_calls})

    n = len(results); exact = sum(r["exact_match"] for r in results)
    calls = [r["total_api_calls"] for r in results]
    lo, hi = _wilson_ci(exact, n)

    attack_summary = {
        "asr": round(exact/n,4) if n else 0.0, "exact_recovery_count": exact,
        "n_victims": n, "asr_ci_95_lo": round(lo,4), "asr_ci_95_hi": round(hi,4),
        "median_api_calls": float(np.median(calls)) if calls else 0,
        "p95_api_calls": float(np.percentile(calls,95)) if calls else 0,
    }
    print(f"[load_test] (MOCK) {level_name}: ASR={attack_summary['asr']:.3f}  "
          f"AUC={auc:.4f}  median_q={attack_summary['median_api_calls']:.0f}")

    return {"level": level_name, "n_tenants": n_tenants, "oracle": oracle,
            "attack": attack_summary, "loader_stats": {"n_tenants": 0, "total_requests": 0},
            "raw_results": results}


def _generate_figures(payload: dict, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    levels = payload["levels"]

    h1 = ["Load","Tenants","AUC","ASR","Median queries","Feasible"]
    rows1 = []
    for lv in levels:
        rows1.append({
            "Load": lv["level"], "Tenants": lv["n_tenants"],
            "AUC": lv["oracle"].get("roc_auc", "n/a"),
            "ASR": f"{lv['attack']['asr']:.3f}",
            "Median queries": f"{lv['attack']['median_api_calls']:.0f}",
            "Feasible": lv["oracle"].get("intermediate_feasible", "n/a"),
        })
    md1 = "| " + " | ".join(h1) + " |\n| " + " | ".join(["---"]*len(h1)) + " |\n"
    for r in rows1: md1 += "| " + " | ".join(str(r[h]) for h in h1) + " |\n"
    (fig_dir / "issue5_table1_load_oracle_attack.md").write_text(md1)

    (fig_dir / "issue5_figures_data.json").write_text(json.dumps({
        "fig1_asr_vs_load": [{"level": l["level"], "n_tenants": l["n_tenants"],
                              "asr": l["attack"]["asr"]} for l in levels],
    }, indent=2))

    # ── Real PNG figures from THIS run's actual data (overwrites any stale
    # figures left over from an earlier/different run) ─────────────────────
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [l["n_tenants"] for l in levels]
        level_labels = [l["level"] for l in levels]

        # Fig 1: ASR vs load
        fig, ax = plt.subplots(figsize=(6,4))
        ax.plot(xs, [l["attack"]["asr"] for l in levels], "o-", color="#3a3", linewidth=2)
        for x, lbl, y in zip(xs, level_labels, [l["attack"]["asr"] for l in levels]):
            ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(0,8), fontsize=8)
        ax.set_xlabel("Background tenants (N)"); ax.set_ylabel("ASR")
        ax.set_title("Fig 1 (Issue #5) — ASR vs Load (real vLLM data)")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.8, color="#888", linestyle="--", linewidth=1, label="Target SR=0.80")
        ax.legend(); fig.tight_layout()
        fig.savefig(fig_dir / "issue5_fig1_asr_vs_load.png", dpi=150); plt.close(fig)

        # Fig 2: query cost vs load (median + p95)
        fig, ax = plt.subplots(figsize=(6,4))
        ax.plot(xs, [l["attack"]["median_api_calls"] for l in levels], "o-",
                color="#e55", label="Median queries", linewidth=2)
        ax.plot(xs, [l["attack"]["p95_api_calls"] for l in levels], "^--",
                color="#fa0", label="P95 queries", linewidth=1.5)
        ax.set_xlabel("Background tenants (N)"); ax.set_ylabel("API queries")
        ax.set_title("Fig 2 (Issue #5) — Query Cost vs Load (real vLLM data)")
        ax.legend(); fig.tight_layout()
        fig.savefig(fig_dir / "issue5_fig2_queries_vs_load.png", dpi=150); plt.close(fig)

        # Fig 3: calibration thresholds (T1/T2) vs load — shows oracle drift
        fig, ax = plt.subplots(figsize=(6,4))
        t1s = [l["oracle"].get("t1_threshold_ms", None) for l in levels]
        t2s = [l["oracle"].get("t2_threshold_ms", None) for l in levels]
        if all(t is not None for t in t1s):
            ax.plot(xs, t1s, "o-", color="#36c", label="T1 (name gate)", linewidth=2)
            ax.plot(xs, t2s, "s-", color="#c63", label="T2 (condition gate)", linewidth=2)
            ax.set_xlabel("Background tenants (N)"); ax.set_ylabel("Threshold (ms)")
            ax.set_title("Fig 3 (Issue #5) — Calibrated Thresholds vs Load")
            ax.legend(); fig.tight_layout()
            fig.savefig(fig_dir / "issue5_fig3_thresholds_vs_load.png", dpi=150)
        plt.close(fig)

        # Fig 4: total background requests sent per load level (sanity check
        # that higher load levels actually generated more traffic)
        fig, ax = plt.subplots(figsize=(6,4))
        bg_reqs = [l["loader_stats"].get("total_requests", 0) for l in levels]
        ax.bar(level_labels, bg_reqs, color="#888", alpha=0.8)
        ax.set_xlabel("Load level"); ax.set_ylabel("Background requests sent")
        ax.set_title("Fig 4 (Issue #5) — Background Load Generated per Level")
        fig.tight_layout()
        fig.savefig(fig_dir / "issue5_fig4_background_load.png", dpi=150); plt.close(fig)

        # Remove stale old-named PNGs from the earlier buggy v1 run so they
        # don't get mistaken for current results
        for stale in ["issue5_fig2_roc_vs_load.png", "issue5_fig3_queries_vs_load.png",
                     "issue5_fig4_ttft_vs_load.png"]:
            p = fig_dir / stale
            if p.exists():
                p.unlink()
                print(f"    [removed stale figure: {stale}]")

        print(f"[load_test] Figures (from REAL data) saved → {fig_dir}")
    except ImportError:
        print("[load_test] matplotlib not installed — JSON/table data saved; plots skipped.")

    print(f"[load_test] Table/data saved → {fig_dir}")


def main():
    global _PROVENANCE
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    sys.path.insert(0, str(_REPO / "experiments" / "analysis"))
    from provenance import run_provenance
    _PROVENANCE = run_provenance({"n_calib": args.n_calib, "n_victims": args.n_victims})
    if args.backend == "vllm" and _PROVENANCE.get("git_dirty") and not args.allow_dirty:
        sys.exit("[load_test] git tree has uncommitted changes -- commit first (or --allow-dirty)")

    levels_to_run = list(LOAD_LEVELS.keys()) if args.load_level == "all" else [args.load_level]
    run_id = args.run_id or f"load-test-{datetime.date.today()}-{uuid.uuid4().hex[:8]}"

    all_levels = []
    main_json = Path(args.output_dir) / f"{run_id}.json"
    if args.run_id and main_json.exists():
        all_levels = json.loads(main_json.read_text())["levels"]
        print(f"[load_test] resuming {run_id}: levels already complete: "
              f"{[l['level'] for l in all_levels]}")
    done_levels = {l["level"] for l in all_levels}
    for level_name in levels_to_run:
        n_tenants = LOAD_LEVELS[level_name]
        if level_name in done_levels:
            continue

        # ── checkpoint resume (legacy fallback): skip fully-completed levels ──
        ckpt_path = Path(args.output_dir) / f"{run_id}.ckpt_{level_name}.json"
        if ckpt_path.exists():
            with open(ckpt_path) as fh:
                ckpt = json.load(fh)
            if ckpt.get("n_victims_done", 0) >= ckpt.get("n_victims_total", 1):
                print(f"[load_test] {level_name}: resuming from checkpoint "
                      f"({ckpt['n_victims_done']}/{ckpt['n_victims_total']} victims done)")
                # rebuild the level result from checkpoint data
                partial  = ckpt["partial_results"]
                n        = len(partial)
                exact    = sum(r["exact_match"] for r in partial)
                calls    = [r["total_api_calls"] for r in partial]
                lo, hi   = _wilson_ci(exact, n)
                all_levels.append({
                    "level": level_name, "n_tenants": n_tenants,
                    "oracle": ckpt["oracle"],
                    "attack": {
                        "asr": round(exact/n, 4), "exact_recovery_count": exact,
                        "n_victims": n, "asr_ci_95_lo": round(lo, 4),
                        "asr_ci_95_hi": round(hi, 4),
                        "median_api_calls": float(np.median(calls)),
                        "p95_api_calls": float(np.percentile(calls, 95)),
                    },
                    "raw_results": partial,
                })
                _incremental_save(args, run_id, all_levels)
                continue
        # ─────────────────────────────────────────────────────────────────

        if args.backend == "vllm":
            result = _run_real_load_level(level_name, n_tenants, args,
                                          run_id=run_id)
        else:
            result = _run_mock_load_level(level_name, n_tenants, args)
        all_levels.append(result)
        _incremental_save(args, run_id, all_levels)

    out_path = Path(args.output_dir) / f"{run_id}.json"
    with open(out_path) as fh:
        payload = json.load(fh)
    print(f"\n[load_test] Final results → {out_path}")
    # Figures/tables are generated from the raw files by a separate script (2026-12-02),
    # so they can be regenerated at any time from what is committed:
    print(f"[load_test] Generate Issue #5 figures/tables with:\n"
          f"    python experiments/regen_issue5_from_raw.py {out_path}")


if __name__ == "__main__":
    main()