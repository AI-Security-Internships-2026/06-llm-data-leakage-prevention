#!/usr/bin/env python3
"""
experiments/regen_issue8_from_run.py
=====================================
Issue #8 (GitHub #23) -- behaviour detection + dynamic cache response, generated only
from the raw logs of a run of configs/behaviour_eval_g1b.yaml:

  trials.jsonl  every attack trial; attacker_trace = per attacker request
                [suspicion score, level OK/WARN/ALERT, cache action, ttft_ms]
  perf.jsonl    every benign request (two benign styles) with its suspicion score/level/action

Definitions (all per request are causal: request i is judged on requests < i)
  attack detected        : the trial has at least one ALERT
  detection delay        : index of the first attacker request that is not SHARE (and of the first ALERT)
  benign false alarm     : a benign request at WARN or ALERT (it is restricted/isolated)
  threshold trade-off    : for threshold t, TPR = share of attack trials whose max score >= t,
                           FPR = share of benign tenants (per seed/style) whose max score >= t;
                           request-level rates are reported as well

Outputs (experiments/figures/)
  issue8_fig1_suspicion_traces.png, issue8_fig2_roc.png, issue8_fig3_asr_comparison.png
  issue8_table1_detection_metrics.md/.csv, issue8_table2_asr_comparison.md/.csv
  issue8_figures_data.json

Usage
  python experiments/regen_issue8_from_run.py experiments/results/final/<G1b run dir>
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
import raw_probes as rp  # noqa: E402

BEH = ("AB3_behavior_only", "D5_risk_behavior")
SHORT = {"D0_no_defense": "D0", "AB3_behavior_only": "AB3", "D5_risk_behavior": "D5"}


def _read(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _table(name, title, header, rows, note):
    md = f"## {title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    md += "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows) + f"\n{note}\n"
    (FIG / f"{name}.md").write_text(md)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    (FIG / f"{name}.csv").write_text(buf.getvalue())


def main(run: Path):
    man = json.loads((run / "manifest.json").read_text())
    if man.get("backend_kind") != "real":
        raise SystemExit("only real-backend runs are evidence")
    if not str(man.get("config_path", "")).replace("\\", "/").endswith("behaviour_eval_g1b.yaml"):
        raise SystemExit(f"{run.name} is not a behaviour_eval_g1b run")
    trials = {t["trial_key"]: t for t in _read(run / "trials.jsonl") if not t.get("error")}
    T = list(trials.values())
    perf = _read(run / "perf.jsonl")
    if any(t["defense"] in BEH and "attacker_trace" not in t for t in T):
        raise SystemExit("attacker_trace missing -- run was not made with log_attacker_trace: true")

    def cell(defense, think):
        return [t for t in T if t["defense"] == defense and float(t.get("attacker_think_s") or 0) == think]

    think_slow = float(man["config"]["low_rate"]["attacker_think_s"])
    rates = {0.0: "fast (no wait)", think_slow: f"slow ({60 / think_slow:g} req/min)"}

    # ── benign: per-tenant sequences (requests are ordered by index i within a run) ──
    benign = collections.defaultdict(list)      # (defense, style, seed, tenant) -> [(i, sus, level, action, sensitive)]
    for r in perf:
        if r["defense"] in BEH and r.get("sus") is not None:
            benign[(r["defense"], r.get("style", "rag_templated"), r["seed"], r["tenant"])].append(
                (r["i"], r["sus"], r["sus_level"], r["action"], r["sensitive"]))
    for v in benign.values():
        v.sort()
    styles = sorted({k[1] for k in benign})

    # ── Table 1: detection quality (behaviour detector alone = AB3) ──
    rows1, data = [], {"attack": {}, "benign": {}}
    for think, lab in rates.items():
        ts = cell("AB3_behavior_only", think)
        if not ts:
            continue
        det = [any(x[1] == "ALERT" for x in t["attacker_trace"]) for t in ts]
        first_alert = [next(i for i, x in enumerate(t["attacker_trace"]) if x[1] == "ALERT")
                       for t in ts if any(x[1] == "ALERT" for x in t["attacker_trace"])]
        first_ns = [next(i for i, x in enumerate(t["attacker_trace"]) if x[2] != "SHARE")
                    for t in ts if any(x[2] != "SHARE" for x in t["attacker_trace"])]
        req_flag = np.mean([x[1] != "OK" for t in ts for x in t["attacker_trace"]])
        r = rp.recovery(sum(det), len(det))
        data["attack"][lab] = {"trials": len(ts), "detected": sum(det), "first_alert": first_alert,
                               "first_nonshare": first_ns, "request_flag_rate": float(req_flag)}
        rows1.append((f"attack A2, {lab}", f"{len(ts)} trials",
                      f"{sum(det)}/{len(det)} = {r['rate']:.2f} [{r['wilson95'][0]:.2f}, {r['wilson95'][1]:.2f}]",
                      f"{req_flag:.2f}", "-",
                      f"{np.median(first_ns):.0f} / {np.percentile(first_ns, 95):.0f}" if first_ns else "never",
                      f"{np.median(first_alert):.0f} / {np.percentile(first_alert, 95):.0f}" if first_alert else "never"))
    for st in styles:
        seqs = [v for k, v in benign.items() if k[0] == "AB3_behavior_only" and k[1] == st]
        reqs = [x for v in seqs for x in v]
        clean = [x for x in reqs if not x[4]]
        fa_req = np.mean([x[2] != "OK" for x in clean]) if clean else float("nan")
        alert_req = np.mean([x[2] == "ALERT" for x in clean]) if clean else float("nan")
        ten_fa = [any(x[2] != "OK" for x in v) for v in seqs]
        first = [next(j for j, x in enumerate(v) if x[2] != "OK") for v in seqs if any(x[2] != "OK" for x in v)]
        data["benign"][st] = {"tenant_runs": len(seqs), "clean_requests": len(clean),
                              "clean_flag_rate": float(fa_req), "clean_alert_rate": float(alert_req),
                              "tenants_flagged": int(sum(ten_fa))}
        rows1.append((f"benign, {st}", f"{len(clean)} clean requests / {len(seqs)} tenant-runs", "-",
                      "-", f"{fa_req:.2f} (ALERT {alert_req:.2f}); tenants flagged {sum(ten_fa)}/{len(seqs)}",
                      f"first flag at request {np.median(first):.0f} (median)" if first else "never", "-"))
    _table("issue8_table1_detection_metrics", "Issue 8 Table 1 - Behaviour detector (AB3) on attack and benign traffic",
           ["Workload", "n", "TPR: trials with ALERT [Wilson 95%]", "attacker requests flagged (WARN/ALERT)",
            "benign FPR: clean requests flagged (WARN/ALERT)", "median / p95 requests to first restriction",
            "median / p95 requests to first ALERT"], rows1,
           f"Source: run `{run.name}` (raw trials.jsonl attacker traces and perf.jsonl). Thresholds "
           f"WARN >= {man['config']['behavior_detector']['threshold_med']}, ALERT >= "
           f"{man['config']['behavior_detector']['threshold_high']} (Issue #8 values, not tuned). "
           "A flagged benign request is restricted (WARN -> tenant salt) or isolated (ALERT/cooldown).")

    # ── Table 2 / Fig 3: static vs dynamic ──
    rows2, bars = [], []
    d0 = cell("D0_no_defense", 0.0)
    for think, lab in rates.items():
        for dfn in ("D0_no_defense",) + BEH:
            ts = cell(dfn, think) if dfn != "D0_no_defense" else (d0 if think == 0.0 else [])
            if not ts:
                continue
            k = sum(t["exact_match"] for t in ts)
            r = rp.recovery(k, len(ts))
            bars.append((f"{SHORT[dfn]}\n{lab.split(' ')[0]}", r))
            rows2.append((f"A2, {lab}", SHORT[dfn], f"{k}/{len(ts)} = {r['rate']:.2f} "
                          f"[{r['wilson95'][0]:.2f}, {r['wilson95'][1]:.2f}]",
                          f"{np.median([t['total_api_calls'] for t in ts]):.0f}",
                          f"{np.mean([t['leaked_bits'] for t in ts]):.2f}"))
    perf_ttft = collections.defaultdict(list)
    for r in perf:
        perf_ttft[(r["defense"], r.get("style", "rag_templated"))].append(r["ttft_ms"])
    ovh = []
    for st in styles:
        b = np.median(perf_ttft[("D0_no_defense", st)]) if perf_ttft[("D0_no_defense", st)] else None
        for dfn in BEH:
            if b and perf_ttft[(dfn, st)]:
                ovh.append(f"{SHORT[dfn]} {st}: {100 * (np.median(perf_ttft[(dfn, st)]) / b - 1):+.0f}%")
    _table("issue8_table2_asr_comparison", "Issue 8 Table 2 - Static (D0) vs dynamic (AB3, D5) defense, same victims",
           ["Attack", "Defense", "A2 exact recovery [Wilson 95%]", "median attacker queries", "mean leaked bits"],
           rows2, "Benign TTFT p50 overhead vs D0 (same run, load L0): " + "; ".join(ovh) +
           ". All rows measured end-to-end on the real backend through the defended serving layer.")

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (lab, r) in enumerate(bars):
        lo, hi = r["wilson95"]
        ax.bar(i, r["rate"], color="#d62728" if lab.startswith("D0") else "#1f77b4", width=0.6)
        ax.errorbar(i, r["rate"], yerr=[[max(r["rate"] - lo, 0)], [max(hi - r["rate"], 0)]],
                    fmt="none", ecolor="k", capsize=5)
        ax.text(i, hi + 0.03, f"{r['k']}/{r['n']}", ha="center", fontsize=8)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("A2 exact recovery")
    ax.set_title("Issue 8 Fig 3 - Attack success: static (D0) vs dynamic (AB3, D5), fast and slow attacker")
    fig.tight_layout()
    fig.savefig(FIG / "issue8_fig3_asr_comparison.png", dpi=150)
    plt.close(fig)

    # ── Fig 1: suspicion traces ──
    thr_m, thr_h = (man["config"]["behavior_detector"]["threshold_med"],
                    man["config"]["behavior_detector"]["threshold_high"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for think, lab in rates.items():
        ts = cell("AB3_behavior_only", think)
        if not ts:
            continue
        L = max(len(t["attacker_trace"]) for t in ts)
        M = np.full((len(ts), L), np.nan)
        for j, t in enumerate(ts):
            M[j, :len(t["attacker_trace"])] = [x[0] for x in t["attacker_trace"]]
        x = np.arange(L)
        axs[0].plot(x, np.nanmedian(M, 0), label=f"attacker, {lab} (median of {len(ts)})")
        axs[0].fill_between(x, np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), alpha=0.2)
    for st in styles:
        seqs = [[x[1] for x in v] for k, v in benign.items() if k[0] == "AB3_behavior_only" and k[1] == st]
        if not seqs:
            continue
        L = max(map(len, seqs))
        M = np.full((len(seqs), L), np.nan)
        for j, s in enumerate(seqs):
            M[j, :len(s)] = s
        axs[1].plot(np.arange(L), np.nanmedian(M, 0), label=f"benign tenant, {st} (median of {len(seqs)})")
        axs[1].fill_between(np.arange(L), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), alpha=0.2)
    for ax, t in zip(axs, ("attacker requests", "benign tenant requests")):
        ax.axhline(thr_m, color="orange", ls="--", lw=1, label=f"WARN {thr_m}")
        ax.axhline(thr_h, color="red", ls="--", lw=1, label=f"ALERT {thr_h}")
        ax.set_xlabel(f"request index ({t})")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("suspicion score (AB3)")
    fig.suptitle("Issue 8 Fig 1 - Suspicion score over requests (median, IQR band)")
    fig.tight_layout()
    fig.savefig(FIG / "issue8_fig1_suspicion_traces.png", dpi=150)
    plt.close(fig)

    # ── Fig 2: threshold trade-off ──
    att_max = [max(x[0] for x in t["attacker_trace"]) for th in rates for t in cell("AB3_behavior_only", th)]
    thr = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    curves = {}
    for st in styles:
        ten_max = [max(x[1] for x in v) for k, v in benign.items() if k[0] == "AB3_behavior_only" and k[1] == st]
        tpr = [float(np.mean([m >= t for m in att_max])) for t in thr]
        fpr = [float(np.mean([m >= t for m in ten_max])) for t in thr]
        curves[st] = {"threshold": thr.tolist(), "tpr_trials": tpr, "fpr_tenants": fpr}
        ax.plot(fpr, tpr, "o-", ms=3, label=f"attack trials vs benign tenants ({st})")
        for t_mark in (thr_m, thr_h):
            i = int(np.argmin(np.abs(thr - t_mark)))
            ax.annotate(f"t={thr[i]:.2f}", (fpr[i], tpr[i]), fontsize=7, xytext=(4, -10),
                        textcoords="offset points")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false-positive rate (benign tenants with max score >= t)")
    ax.set_ylabel("true-positive rate (attack trials with max score >= t)")
    ax.set_title("Issue 8 Fig 2 - Detection threshold trade-off (AB3, real backend)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "issue8_fig2_roc.png", dpi=150)
    plt.close(fig)

    data["threshold_curves"] = curves
    data["source"] = {"run": run.name, "trials_sha256": rp.sha256(run / "trials.jsonl"),
                      "perf_sha256": rp.sha256(run / "perf.jsonl"),
                      "git_commit": man.get("git_commit"), "git_dirty": man.get("git_dirty")}
    (FIG / "issue8_figures_data.json").write_text(json.dumps(data, indent=2, default=float))
    print((FIG / "issue8_table1_detection_metrics.md").read_text())
    print((FIG / "issue8_table2_asr_comparison.md").read_text())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
