#!/usr/bin/env python3
"""
experiments/regen_issue6_from_raw.py
=====================================
Issue #6 (GitHub #21) -- cross-backend figures/table regenerated from the committed
probe-level TTFT logs of the matched vLLM-vs-SGLang run.

ROC-AUC / TPR are computed from the observed probe TTFTs (each probe labelled by its
ground-truth cache state), NOT from calibration means/stds.  The per-victim summary
stored in the run file is re-derived from the raw probes first; the script stops if
it does not match exactly.

Inputs (experiments/results/)
  backend-cmp-2026-10-28-f16ac019.json
  backend-cmp-2026-10-28-f16ac019.json.raw_probes_vllm.jsonl
  backend-cmp-2026-10-28-f16ac019.json.raw_probes_sglang.jsonl

Outputs (experiments/figures/)
  issue6_fig1_cache_signal.png      TTFT by ground-truth cache state, per backend
  issue6_fig2_asr_with_ci.png       exact recovery, Wilson 95% CI
  issue6_fig3_query_cost.png        queries per victim (median / p95)
  issue6_table_backend_comparison.md
  issue6_figures_data.json          every number above + input sha256

Usage
  python experiments/regen_issue6_from_raw.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
sys.path.insert(0, str(ROOT / "experiments" / "analysis"))
import raw_probes as rp  # noqa: E402

RUN = RES / "backend-cmp-2026-10-28-f16ac019.json"
LABEL = {"vllm": "vLLM", "sglang": "SGLang"}
COLOR = {"vllm": "#1f77b4", "sglang": "#ff7f0e"}


def _vllm_version() -> str:
    src = (ROOT / "src" / "kv_attack" / "backends" / "vllm_backend.py").read_text(encoding="utf-8")
    m = re.search(r'FRAMEWORK_VER\s*=\s*"([^"]+)"', src)
    return m.group(1) if m else "unknown"


def _ecdf(xs):
    xs = np.sort(np.asarray(xs, float))
    return xs, np.arange(1, xs.size + 1) / xs.size


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    if not RUN.exists():
        raise SystemExit(f"REQUIRED input missing: {RUN}")
    run = json.loads(RUN.read_text())
    K = rp.attack_constants()
    chars = {c["backend"]: c for c in run["characterizations"]}
    summ = {s["backend"]: s for s in run["attack_summaries"]}
    per_victim = {b["backend"]: b["results"] for b in run["raw_results"]}

    data, inputs = {}, {RUN.name: rp.sha256(RUN)}
    for b in ("vllm", "sglang"):
        raw_path = RES / f"{RUN.name}.raw_probes_{b}.jsonl"
        raw = rp.load_jsonl(raw_path)
        inputs[raw_path.name] = rp.sha256(raw_path)
        byv = rp.by_victim(raw)
        rebuilt = {v: rp.rebuild_victim(st, K) for v, st in byv.items()}
        prob = rp.check_against_summary(rebuilt, per_victim[b])
        if prob:
            print("\n".join(prob))
            raise SystemExit(f"[issue6] {b}: raw probes do not reproduce the stored per-victim results")
        gates = rp.gate_samples(byv, rebuilt)
        states = rp.labelled_ttfts(byv, rebuilt)
        calls = [r["total_api_calls"] for r in rebuilt.values()]
        k = sum(r["exact_match"] for r in rebuilt.values())
        ch = chars[b]
        version = ch["framework_version"]
        version_note = ""
        if b == "vllm" and version == "vllm":
            version = _vllm_version()
            version_note = ("run file recorded the literal string 'vllm' (bug in "
                            "run_backend_comparison.py, fixed); version taken from VLLMBackend.FRAMEWORK_VER")
        data[b] = {
            "raw_file": raw_path.name, "n_probes": len(raw), "n_victims": len(byv),
            "framework_version": version, "framework_version_note": version_note,
            "model": run["model_id"], "seed": run["seed"],
            "thresholds_ms": {"t1": ch["t1_empirical_ms"], "t2": ch["t2_empirical_ms"]},
            "calibration_means_ms": {"hit": ch["hit_distribution"]["mean_ms"],
                                     "partial": ch["s1_hit_mean_ms"],
                                     "miss": ch["miss_distribution"]["mean_ms"]},
            "superseded_analytic_auc": ch["roc_auc"],
            "stage1_name_gate": rp.oracle_metrics(*gates["stage1_name_gate"]),
            "stage2_cond_gate": rp.oracle_metrics(*gates["stage2_cond_gate"]),
            "full_vs_miss": rp.oracle_metrics(states["full"], states["miss"]),
            "state_ttfts": states,
            "recovery": rp.recovery(k, len(rebuilt)),
            "calls": calls,
            "median_calls": float(np.median(calls)), "p95_calls": float(np.percentile(calls, 95)),
            "outcome_modes": dict(collections.Counter(r["outcome_mode"] for r in rebuilt.values())),
            "summary_check": {"victims_reproduced": len(rebuilt), "mismatches": 0},
        }
        assert data[b]["recovery"]["k"] == summ[b]["exact_recovery_count"]

    # ── Fig 1: cache-signal distributions ──
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, b in zip(axs, ("vllm", "sglang")):
        d = data[b]
        for s, c in (("miss", "#d62728"), ("partial", "#ff7f0e"), ("full", "#2ca02c")):
            xs = d["state_ttfts"][s]
            if xs:
                x, y = _ecdf(xs)
                ax.step(x, y, where="post", color=c, lw=1.7, label=f"{s} (n={len(xs)})")
        ax.axvline(d["thresholds_ms"]["t1"], color="#555", ls="--", lw=1, label=f"T1={d['thresholds_ms']['t1']} ms")
        ax.axvline(d["thresholds_ms"]["t2"], color="#999", ls=":", lw=1.2, label=f"T2={d['thresholds_ms']['t2']} ms")
        g1 = d["stage1_name_gate"]
        ax.set_title(f"{LABEL[b]} {d['framework_version']}: name-gate AUC={g1['roc_auc']:.3f}, "
                     f"TPR@1%FPR={g1['tpr_at_1pct_fpr']:.2f}", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("probe TTFT (ms, log)")
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("ECDF")
    fig.suptitle("Issue 6 Fig 1 - Cache-timing signal per backend, from every attack probe "
                 "(ground-truth labelled)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "issue6_fig1_cache_signal.png", dpi=150)
    plt.close(fig)

    # ── Fig 2: exact recovery with CI ──
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, b in enumerate(("vllm", "sglang")):
        r = data[b]["recovery"]
        lo, hi = r["wilson95"]
        ax.bar(i, r["rate"], color=COLOR[b], width=0.55)
        ax.errorbar(i, r["rate"], yerr=[[max(r["rate"] - lo, 0)], [max(hi - r["rate"], 0)]],
                    fmt="none", ecolor="black", capsize=6)
        ax.text(i, hi + 0.03, f"{r['k']}/{r['n']}", ha="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{LABEL[b]} {data[b]['framework_version']}" for b in ("vllm", "sglang")])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Exact recovery (Wilson 95% CI)")
    ax.set_title("Issue 6 Fig 2 - Exact recovery per backend", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "issue6_fig2_asr_with_ci.png", dpi=150)
    plt.close(fig)

    # ── Fig 3: query cost ──
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for b in ("vllm", "sglang"):
        x, y = _ecdf(data[b]["calls"])
        ax.step(x, y, where="post", color=COLOR[b], lw=1.8,
                label=f"{LABEL[b]}: median={data[b]['median_calls']:.0f}, p95={data[b]['p95_calls']:.0f}")
    ax.set_xlabel("queries per victim")
    ax.set_ylabel("ECDF")
    ax.set_title("Issue 6 Fig 3 - Query cost per backend (re-derived from raw probes)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "issue6_fig3_query_cost.png", dpi=150)
    plt.close(fig)

    # ── Table ──
    hdr = ["Backend", "Version", "Model", "AUC name gate", "TPR@1%FPR name gate",
           "AUC condition gate", "Exact recovery (Wilson 95%)", "Median queries", "P95 queries", "Notes"]
    rows = []
    for b in ("vllm", "sglang"):
        d = data[b]
        r = d["recovery"]
        modes = ", ".join(f"{k}={v}" for k, v in sorted(d["outcome_modes"].items()))
        rows.append([LABEL[b], d["framework_version"], d["model"],
                     _f(d["stage1_name_gate"]["roc_auc"]), _f(d["stage1_name_gate"]["tpr_at_1pct_fpr"], 2),
                     _f(d["stage2_cond_gate"]["roc_auc"]) + f" (n_pos={d['stage2_cond_gate']['n_pos']})",
                     f"{r['k']}/{r['n']} = {r['rate']:.3f} [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]",
                     f"{d['median_calls']:.0f}", f"{d['p95_calls']:.0f}", f"outcomes: {modes}"])
    v, s = data["vllm"], data["sglang"]
    s_wrong_cond = s["stage2_cond_gate"]["neg_ttft_ms"]["p50"] if s["stage2_cond_gate"]["n_neg"] else None
    table = "\n".join(["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] +
                      ["| " + " | ".join(r) + " |" for r in rows])
    md = f"""## Issue 6 Table - vLLM vs SGLang (empirical, from probe-level TTFT)

{table}

**How the numbers are computed.** Every value comes from the committed per-probe logs
(`{v['raw_file']}`, {v['n_probes']} probes; `{s['raw_file']}`, {s['n_probes']} probes). Each probe is
labelled by its ground-truth cache state (`experiments/analysis/raw_probes.py`). *Name gate* = stage-1
decision (true name = partial hit vs wrong name = miss); *condition gate* = stage-2 decision (true condition
= full hit vs wrong condition = partial hit) for victims whose name was recovered. The stored per-victim
results were re-derived from the raw probes and match exactly ({v['n_victims']}/{v['n_victims']} and
{s['n_victims']}/{s['n_victims']} victims).

**Correction.** The previously reported AUC of {v['superseded_analytic_auc']} for both backends was not
measured: it was a Gaussian d' approximation from calibration means/stds, capped at 0.9999
(`_roc_auc_from_calib`). Measured on the actual attack probes, the name-gate AUC is
{v['stage1_name_gate']['roc_auc']:.3f} on vLLM and {s['stage1_name_gate']['roc_auc']:.3f} on SGLang.

**Matched conditions.** Same model (`{v['model']}`), seed {v['seed']}, same 30 victims and candidate orders,
same harness and a single invocation (`run_backend_comparison.py --backend-a vllm --backend-b sglang`),
same GPU host. Unavoidable difference: each backend's own prefix-cache implementation (vLLM APC with
16-token blocks vs SGLang RadixAttention); each backend was calibrated separately (vLLM T1/T2 =
{v['thresholds_ms']['t1']}/{v['thresholds_ms']['t2']} ms, SGLang {s['thresholds_ms']['t1']}/{s['thresholds_ms']['t2']} ms).

**Negative result (SGLang).** Reconstruction succeeds on {s['recovery']['k']}/{s['recovery']['n']} SGLang
victims. Unlike the earlier interpretation ("oracle transfers perfectly, only reconstruction fails"), the raw
probes show the timing oracle itself is weaker during the attack on SGLang:
- name gate: true-name probes p95 = {s['stage1_name_gate']['pos_ttft_ms']['p95']:.0f} ms vs wrong-name median
  {s['stage1_name_gate']['neg_ttft_ms']['p50']:.0f} ms, so many true-name probes look like misses
  (TPR@1%FPR {s['stage1_name_gate']['tpr_at_1pct_fpr']:.2f}; vLLM {v['stage1_name_gate']['tpr_at_1pct_fpr']:.2f});
- condition gate: full hits and partial hits still separate (AUC {_f(s['stage2_cond_gate']['roc_auc'])}, but only
  {s['stage2_cond_gate']['n_pos']} positive probes), yet wrong-condition probes ran at a median {s_wrong_cond:.0f} ms
  during the attack, below the calibrated T2 = {s['thresholds_ms']['t2']} ms (calibration had measured partial hits
  at {s['calibration_means_ms']['partial']} ms), so wrong conditions were accepted: a threshold-calibration failure.
The full-hit vs miss contrast still separates on both backends (AUC {v['full_vs_miss']['roc_auc']:.3f} /
{s['full_vs_miss']['roc_auc']:.3f}), i.e. the cache side channel exists on SGLang, but the intermediate
(partial-hit) level the two-stage attack depends on is not reliable there. Reported as a negative result;
the attack was not re-tuned for SGLang.
"""
    (FIG / "issue6_table_backend_comparison.md").write_text(md)
    out = {"generated_by": "experiments/regen_issue6_from_raw.py", "inputs_sha256": inputs,
           "attack_constants": K,
           "backends": {b: {k2: v2 for k2, v2 in d.items() if k2 != "state_ttfts"} for b, d in data.items()}}
    (FIG / "issue6_figures_data.json").write_text(json.dumps(out, indent=2, default=float))
    print(md)


if __name__ == "__main__":
    main()
