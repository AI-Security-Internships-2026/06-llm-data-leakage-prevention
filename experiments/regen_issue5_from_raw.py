#!/usr/bin/env python3
"""
experiments/regen_issue5_from_raw.py
=====================================
Issue #5 (GitHub #20) -- load-robustness figures and tables, generated only from a
committed load-test run (run_load_test_v2.py, 2026-12-02 version or later):

  <run>.json                       per-level summary + calibration samples + server metrics
  <run>.raw_probes_<LEVEL>.jsonl   every attack probe at that level

For every level the per-victim results stored in <run>.json are first re-derived from
the raw probes; the script stops if they do not match.

Outputs (experiments/figures/)
  issue5_fig1_asr_vs_load.png        exact recovery vs load, Wilson 95% CI
  issue5_fig2_roc_by_load.png        ROC curves by load (calibration samples: hit vs miss;
                                     attack probes: stage-1 name gate)
  issue5_fig3_query_cost_vs_load.png median / p95 queries per victim
  issue5_fig4_ttft_percentiles.png   TTFT p50/p95/p99 of miss / partial / full hit by load
  issue5_table1_load_oracle_attack.md / .csv
  issue5_table2_load_throughput.md / .csv
  issue5_figures_data.json           all numbers + input sha256

Usage
  python experiments/regen_issue5_from_raw.py experiments/results/load-test-<date>-<id>.json
"""
from __future__ import annotations

import collections
import csv
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "experiments" / "figures"
sys.path.insert(0, str(ROOT / "experiments" / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import raw_probes as rp  # noqa: E402
from analysis.metrics import vllm_cache_hit_rate  # noqa: E402
from stats import quantiles  # noqa: E402

COLORS = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]


def roc_curve(pos, neg):
    """(fpr, tpr) points; low TTFT = positive."""
    p, n = -np.asarray(pos, float), -np.asarray(neg, float)
    thr = np.unique(np.concatenate([p, n]))[::-1]
    fpr = [0.0] + [float(np.mean(n >= t)) for t in thr] + [1.0]
    tpr = [0.0] + [float(np.mean(p >= t)) for t in thr] + [1.0]
    return fpr, tpr


def _table(name, title, header, rows, note):
    md = f"## {title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    md += "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows) + f"\n{note}\n"
    (FIG / f"{name}.md").write_text(md)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    (FIG / f"{name}.csv").write_text(buf.getvalue())


def main(run_path: Path):
    run = json.loads(run_path.read_text())
    if run.get("backend") != "vllm":
        raise SystemExit(f"{run_path.name}: backend={run.get('backend')} -- only real-backend runs are evidence")
    K = rp.attack_constants()
    inputs = {run_path.name: rp.sha256(run_path)}
    lv = []
    for L in run["levels"]:
        raw_path = run_path.parent / L["raw_probe_log"]
        raw = rp.load_jsonl(raw_path)
        inputs[raw_path.name] = rp.sha256(raw_path)
        # victim ids in the raw log are the seeded victims of this level
        byv = rp.by_victim(raw)
        rebuilt = {v: rp.rebuild_victim(st, K) for v, st in byv.items()}
        prob = rp.check_against_summary(rebuilt, L["raw_results"])
        if prob:
            print("\n".join(prob))
            raise SystemExit(f"{L['level']}: raw probes do not reproduce the stored per-victim results")
        cs = L["calibration_samples_ms"]
        gates = rp.gate_samples(byv, rebuilt)
        states = rp.labelled_ttfts(byv, rebuilt)
        calls = [r["total_api_calls"] for r in rebuilt.values()]
        k = sum(r["exact_match"] for r in rebuilt.values())
        ls = L.get("loader_stats") or {}
        lv.append({
            "level": L["level"], "n_tenants": L["n_tenants"], "n_victims": len(rebuilt),
            "calib_oracle": rp.oracle_metrics(cs["hit"], cs["miss"]),
            "calib_partial_vs_miss": rp.oracle_metrics(cs["s1_hit"], cs["miss"]),
            "attack_name_gate": rp.oracle_metrics(*gates["stage1_name_gate"]),
            "attack_cond_gate": rp.oracle_metrics(*gates["stage2_cond_gate"]),
            "ttft_by_state_attack": {s: quantiles(v, (50, 95, 99)) for s, v in states.items() if v},
            "ttft_by_state_calib": {s: quantiles(cs[k2], (50, 95, 99)) for s, k2 in
                                    (("full", "hit"), ("partial", "s1_hit"), ("miss", "miss"))},
            "thresholds_ms": {"t1": L["oracle"]["t1_threshold_ms"], "t2": L["oracle"]["t2_threshold_ms"]},
            "recovery": rp.recovery(k, len(rebuilt)),
            "median_calls": float(np.median(calls)), "p95_calls": float(np.percentile(calls, 95)),
            "median_attack_wall_s": float(np.median([r.get("wall_s", np.nan) for r in L["raw_results"]])),
            "outcome_modes": dict(collections.Counter(r["outcome_mode"] for r in rebuilt.values())),
            "background_rps": ls.get("aggregate_rps"), "background_requests": ls.get("total_requests"),
            "background_errors": ls.get("total_errors"),
            "background_mean_latency_s": ls.get("mean_latency_s"),
            "cache_hit_rate_server": vllm_cache_hit_rate(L),
            "gpu": L.get("gpu"),
            "_roc_calib": roc_curve(cs["hit"], cs["miss"]),
            "_roc_attack": roc_curve(*gates["stage1_name_gate"]),
            "_calls": calls,
        })

    x = [d["n_tenants"] for d in lv]
    names = [d["level"] for d in lv]

    # Fig 1
    fig, ax = plt.subplots(figsize=(6.5, 4))
    r = [d["recovery"] for d in lv]
    a = np.array([q["rate"] for q in r])
    lo = np.clip(a - np.array([q["wilson95"][0] for q in r]), 0, None)
    hi = np.clip(np.array([q["wilson95"][1] for q in r]) - a, 0, None)
    ax.errorbar(x, a, yerr=[lo, hi], fmt="o-", capsize=5, color="#2ca02c")
    for xi, n, q in zip(x, names, r):
        ax.annotate(f"{n}\n{q['k']}/{q['n']}", (xi, q["rate"]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("background tenants")
    ax.set_ylabel("exact recovery (Wilson 95% CI)")
    ax.set_title("Issue 5 Fig 1 - Attack success vs multi-tenant load")
    fig.tight_layout()
    fig.savefig(FIG / "issue5_fig1_asr_vs_load.png", dpi=150)
    plt.close(fig)

    # Fig 2
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for i, d in enumerate(lv):
        c = COLORS[i % len(COLORS)]
        axs[0].plot(*d["_roc_calib"], color=c, label=f"{d['level']} AUC={d['calib_oracle']['roc_auc']:.3f}")
        axs[1].plot(*d["_roc_attack"], color=c, label=f"{d['level']} AUC={d['attack_name_gate']['roc_auc']:.3f}")
    for ax, t in zip(axs, ("calibration samples: full hit vs miss", "attack probes: stage-1 name gate")):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(0, 1)
        ax.set_xlabel("false-positive rate (symlog)")
        ax.set_ylabel("true-positive rate")
        ax.set_title(t, fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Issue 5 Fig 2 - ROC of the timing oracle by load level (empirical)")
    fig.tight_layout()
    fig.savefig(FIG / "issue5_fig2_roc_by_load.png", dpi=150)
    plt.close(fig)

    # Fig 3
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x, [d["median_calls"] for d in lv], "o-", label="median")
    ax.plot(x, [d["p95_calls"] for d in lv], "s--", label="p95")
    ax.set_xlabel("background tenants")
    ax.set_ylabel("queries per victim")
    ax.set_title("Issue 5 Fig 3 - Query cost vs load")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "issue5_fig3_query_cost_vs_load.png", dpi=150)
    plt.close(fig)

    # Fig 4
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, s in zip(axs, ("full", "partial", "miss")):
        for q, m in (("p50", "o-"), ("p95", "s--"), ("p99", "^:")):
            ax.plot(x, [d["ttft_by_state_calib"][s][q] for d in lv], m, label=q)
        ax.set_title(f"{s} (calibration samples)", fontsize=10)
        ax.set_xlabel("background tenants")
        ax.legend(fontsize=8)
    axs[0].set_ylabel("TTFT (ms)")
    fig.suptitle("Issue 5 Fig 4 - TTFT p50/p95/p99 by cache state and load")
    fig.tight_layout()
    fig.savefig(FIG / "issue5_fig4_ttft_percentiles.png", dpi=150)
    plt.close(fig)

    f3 = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    rows1 = [(d["level"], d["n_tenants"], d["n_victims"],
              f3(d["calib_oracle"]["roc_auc"]), f3(d["calib_oracle"]["tpr_at_1pct_fpr"]),
              f3(d["calib_oracle"]["tpr_at_5pct_fpr"]),
              f3(d["attack_name_gate"]["roc_auc"]), f3(d["attack_name_gate"]["tpr_at_1pct_fpr"]),
              f"{d['recovery']['k']}/{d['recovery']['n']} = {d['recovery']['rate']:.2f} "
              f"[{d['recovery']['wilson95'][0]:.2f}, {d['recovery']['wilson95'][1]:.2f}]",
              f"{d['median_calls']:.0f} / {d['p95_calls']:.0f}",
              ", ".join(f"{k}={v}" for k, v in sorted(d["outcome_modes"].items())))
             for d in lv]
    _table("issue5_table1_load_oracle_attack", "Issue 5 Table 1 - Oracle quality and attack success by load",
           ["Load", "Tenants", "Victims", "AUC (calib hit vs miss)", "TPR@1%FPR", "TPR@5%FPR",
            "AUC (attack name gate)", "TPR@1%FPR (name gate)", "Exact recovery [Wilson 95%]",
            "Median / P95 queries", "Victim outcomes"], rows1,
           f"Source: `{run_path.name}` + per-level raw probe logs (all empirical). Calibration samples = "
           f"controlled full-hit / partial / miss requests measured at that load; attack probes = every "
           f"stage-1 probe, labelled by ground truth. Thresholds were calibrated once per level and never "
           f"re-tuned per victim.")
    rows2 = [(d["level"], d["n_tenants"],
              "n/a" if d["background_rps"] is None else f"{d['background_rps']:.2f}",
              f"{d['background_requests']} / {d['background_errors']}",
              f3(d["cache_hit_rate_server"]),
              f"{d['ttft_by_state_calib']['miss']['p95']:.0f}",
              f"{d['ttft_by_state_calib']['full']['p95']:.0f}",
              "n/a" if not d["gpu"] else f"{d['gpu']['util_mean']:.0f}% (max {d['gpu']['util_max']:.0f}%)",
              "n/a" if not d["gpu"] else f"{d['gpu']['mem_mib_max']:.0f}",
              f"{d['median_attack_wall_s']:.0f}")
             for d in lv]
    _table("issue5_table2_load_throughput", "Issue 5 Table 2 - Server behaviour by load",
           ["Load", "Tenants", "Background throughput (req/s)", "Background requests / errors",
            "Prefix-cache hit rate (server-wide)", "Miss TTFT p95 (ms)", "Full-hit TTFT p95 (ms)",
            "GPU util mean", "GPU mem max (MiB)", "Median attack wall time / victim (s)"], rows2,
           "Cache hit rate from vLLM prefix-cache counters before/after the level (all traffic, tokens). "
           "GPU from nvidia-smi sampled every second ('n/a' if the driver does not report it).")

    out = {"generated_by": "experiments/regen_issue5_from_raw.py", "run": run_path.name,
           "inputs_sha256": inputs, "attack_constants": K,
           "levels": [{k: v for k, v in d.items() if not k.startswith("_")} for d in lv]}
    (FIG / "issue5_figures_data.json").write_text(json.dumps(out, indent=2, default=float))
    print((FIG / "issue5_table1_load_oracle_attack.md").read_text())
    print((FIG / "issue5_table2_load_throughput.md").read_text())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
