#!/usr/bin/env python3
"""
experiments/regen_issue9_from_runs.py
======================================
Issue #9 (GitHub #24) -- detector error -> cache decision -> timing leakage, generated
from committed raw logs only:

  --primary  run vllm-20261118-183558-892f4bdf   controlled FALSE-NEGATIVE sweep (D4/D5, injected
                                                 FNR 0/0.1/0.3/0.5/1.0, live A2 attack)
  --g1       G1 run (benign_docs: realistic)     controlled FALSE-POSITIVE sweep (D3/D4/D5, injected
                                                 FPR 0/0.1/0.3/0.5) + detector variants D1/D3/P1/D4/D5
                                                 on the PII-free benign workload, A2 trials for P1
  --natural  natural-error-realistic-*.json      natural (non-injected) detector errors per category

Outputs (experiments/figures/)
  issue9_fig1_fnr_leakage.png            injected FNR -> A2 exact recovery and leaked bits
  issue9_fig2_fpr_utility.png            injected FPR -> TTFT p50/p95, throughput, cache hit
  issue9_fig3_error_propagation_flow.png injected FNR -> victim request shared -> name recovered -> exact
  issue9_fig4_pareto.png                 detector/policy variants: residual ASR vs benign TTFT overhead
  issue9_table1_detector_comparison.md   detector variants under the same conditions
  issue9_table2_category_leakage.md      natural errors by category (supported vs unsupported)
  issue9_figures_data.json

Usage
  python experiments/regen_issue9_from_runs.py --primary <dir> --g1 <dir> --natural <file>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "experiments" / "figures"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "analysis"))
from analysis import metrics as M  # noqa: E402
import raw_probes as rp  # noqa: E402

SHORT = {"D0_no_defense": "D0", "D1_full_isolation": "D1", "D2_tenant_salt": "D2", "D3_binary_pii": "D3",
         "D4_risk_adaptive": "D4", "D5_risk_behavior": "D5", "P1_presidio_semantic": "P1"}
LABEL = {"D1_full_isolation": "D1 full isolation (no detector)",
         "D3_binary_pii": "D3 Presidio only, binary isolation",
         "P1_presidio_semantic": "P1 Presidio + BART semantic, binary isolation",
         "D4_risk_adaptive": "D4 Presidio risk-adaptive (proposed)",
         "D5_risk_behavior": "D5 risk + behaviour adaptive (proposed)"}
COL = {"D3_binary_pii": "#ff7f0e", "D4_risk_adaptive": "#2ca02c", "D5_risk_behavior": "#1f77b4",
       "D1_full_isolation": "#7f7f7f", "P1_presidio_semantic": "#bcbd22"}


def _ci(c):
    return f"[{c['wilson95'][0]:.2f}, {c['wilson95'][1]:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--g1", required=True)
    ap.add_argument("--natural", required=True)
    a = ap.parse_args()
    prim, g1 = Path(a.primary), Path(a.g1)
    m = M.compute(prim, [g1])                  # same merge as reproduce_paper (perf from G1)
    sec, perf = m["security"], m["perf"]
    trials = [t for t in M.load_run(prim)["trials"] + M.load_run(g1)["trials"] if not t.get("error")]
    cfg = json.loads((prim / "manifest.json").read_text())["config"]
    fnrs = [0.0] + list(cfg["fn_sweep"]["fnr"])
    g1cfg = json.loads((g1 / "manifest.json").read_text())["config"]
    fprs = [0.0] + list(g1cfg["perf"]["fpr_sweep"]["fpr"])

    def cell(d, fnr=0.0):
        return sec.get(f"A2|{d}|fnr={float(fnr)}|L0")

    out = {"sources": {"primary": prim.name, "g1": g1.name, "natural": Path(a.natural).name},
           "merge_notes": m.get("merge_notes")}

    # Fig 1: FNR -> leakage
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for d in ("D4_risk_adaptive", "D5_risk_behavior"):
        cs = [cell(d, x) for x in fnrs]
        a_ = np.array([c["asr"] for c in cs])
        lo = np.clip(a_ - [c["wilson95"][0] for c in cs], 0, None)
        hi = np.clip(np.array([c["wilson95"][1] for c in cs]) - a_, 0, None)
        axs[0].errorbar(fnrs, a_, yerr=[lo, hi], marker="o", capsize=4, color=COL[d], label=SHORT[d])
        axs[1].plot(fnrs, [c["leaked_bits_mean"] for c in cs], "o-", color=COL[d], label=SHORT[d])
    axs[0].plot([0, 1], [0, 1], "k:", alpha=.4, label="ASR = FNR")
    axs[0].set_ylabel("A2 exact recovery (Wilson 95%)")
    axs[1].set_ylabel("mean leaked bits per victim (max 10.97)")
    for ax in axs:
        ax.set_xlabel("injected detector false-negative rate")
        ax.legend(fontsize=8)
    fig.suptitle("Issue 9 Fig 1 - Detector false negatives -> residual leakage (measured, live attack)")
    fig.tight_layout()
    fig.savefig(FIG / "issue9_fig1_fnr_leakage.png", dpi=150)
    plt.close(fig)

    # Fig 2: FPR -> utility
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for d in g1cfg["perf"]["fpr_sweep"]["defenses"]:
        ps = [perf.get(M.perf_key(d, "L0", x)) for x in fprs]
        if not all(ps):
            continue
        axs[0].plot(fprs, [p["p50"] for p in ps], "o-", color=COL[d], label=f"{SHORT[d]} p50")
        axs[0].plot(fprs, [p["p95"] for p in ps], "s--", color=COL[d], alpha=.6, label=f"{SHORT[d]} p95")
        axs[1].plot(fprs, [p["throughput_rps_mean"] for p in ps], "o-", color=COL[d], label=SHORT[d])
        axs[2].plot(fprs, [p["cache_hit_rate_mean"] for p in ps], "o-", color=COL[d], label=SHORT[d])
    base = perf.get(M.perf_key("D0_no_defense", "L0"))
    for ax, t in zip(axs, ("benign TTFT (ms)", "throughput (req/s)", "prefix-cache hit rate")):
        if base:
            ax.axhline({"benign TTFT (ms)": base["p50"], "throughput (req/s)": base["throughput_rps_mean"],
                        "prefix-cache hit rate": base["cache_hit_rate_mean"]}[t], color="#d62728", ls=":",
                       label="D0 (no defense)")
        ax.set_xlabel("injected detector false-positive rate")
        ax.set_title(t, fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("Issue 9 Fig 2 - Detector false positives -> utility cost (benign workload, L0)")
    fig.tight_layout()
    fig.savefig(FIG / "issue9_fig2_fpr_utility.png", dpi=150)
    plt.close(fig)

    # Fig 3: error-propagation flow (per injected FNR)
    flow = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, d in zip(axs, ("D4_risk_adaptive", "D5_risk_behavior")):
        rows = []
        for x in fnrs:
            ts = [t for t in trials if t["attack"] == "A2" and t["defense"] == d and float(t["fnr"]) == x
                  and t["load"] == "L0" and not t.get("attacker_think_s")]
            if not ts:
                continue
            att = sum(t["n_attacker_requests"] for t in ts)
            att_shared = sum(t["attacker_actions"].get("SHARE", 0) for t in ts)
            rows.append({"fnr": x, "n": len(ts),
                         "victim_first_request_shared": float(np.mean([t["victim_action"] == "SHARE" for t in ts])),
                         "attacker_requests_shared": att_shared / att if att else None,
                         "name_recovered": float(np.mean([t["name_ok"] for t in ts])),
                         "exact_recovery": float(np.mean([t["exact_match"] for t in ts]))})
        flow[d] = rows
        w = 0.2
        keys = ("victim_first_request_shared", "attacker_requests_shared", "name_recovered", "exact_recovery")
        for j, k in enumerate(keys):
            ax.bar(np.arange(len(rows)) + (j - 1.5) * w, [r[k] for r in rows], w, label=k.replace("_", " "))
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"FNR {r['fnr']:g}" for r in rows], fontsize=8)
        ax.set_title(SHORT[d], fontsize=10)
    axs[0].set_ylabel("fraction")
    axs[0].legend(fontsize=7)
    fig.suptitle("Issue 9 Fig 3 - Error propagation: detector miss -> cache shared -> name -> exact recovery")
    fig.tight_layout()
    fig.savefig(FIG / "issue9_fig3_error_propagation_flow.png", dpi=150)
    plt.close(fig)
    out["flow"] = flow

    # Table 1 + Fig 4: detector / policy variants under the same conditions
    variants = ["D1_full_isolation", "D3_binary_pii", "P1_presidio_semantic", "D4_risk_adaptive", "D5_risk_behavior"]
    rows1, pts = [], []
    for d in variants:
        c, p = cell(d), perf.get(M.perf_key(d, "L0"))
        if not (c and p):
            continue
        ov = (p.get("overhead_vs_D0") or {})
        rows1.append((LABEL[d], f"{1 - p['sensitive_share_rate']:.2f}", f"{p['clean_isolation_rate']:.2f}",
                      f"{p['sensitive_share_rate']:.2f}", f"{c['k_exact']}/{c['n']} = {c['asr']:.2f} {_ci(c)}",
                      f"{p['cache_hit_rate_mean']:.2f}" if p["cache_hit_rate_mean"] is not None else "n/a",
                      f"{ov.get('p50_pct', 0):+.0f}% / {ov.get('p95_pct', 0):+.0f}%",
                      f"{p['decide_ms_mean']:.1f}"))
        pts.append((d, ov.get("p50_pct", 0.0), c["asr"], c["wilson95"]))
    hdr = ["Detector / policy", "Recall (sensitive benign isolated)", "FPR (clean benign isolated)",
           "Sensitive shared", "Residual A2 ASR [Wilson 95%]", "Hit rate", "TTFT p50 / p95 overhead vs D0",
           "Decision ms (mean)"]
    note = ("Benign columns: PII-free benign workload of run "
            f"`{g1.name}`, load L0 (30% of requests contain name + email + phone + condition). Residual ASR: "
            f"live A2 attack, 18 trials per row (`{prim.name}`; P1 from `{g1.name}`). D2 (tenant salt) is not "
            "a detector variant and is reported in Table IV. Decision time is not included in TTFT; P1's BART "
            "judge runs on the CPU. Natural detector errors on this workload are 0 for the Presidio-based "
            "variants; detector-specific errors on harder text are in Table 2.")
    (FIG / "issue9_table1_detector_comparison.md").write_text(
        "## Issue 9 Table 1 - Detector / policy variants under the same conditions\n\n| " + " | ".join(hdr)
        + " |\n|" + "---|" * len(hdr) + "\n" + "".join("| " + " | ".join(r) + " |\n" for r in rows1)
        + "\n" + note + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for d, ovh, asr, ci in pts:
        ax.errorbar(ovh, asr, yerr=[[max(asr - ci[0], 0)], [max(ci[1] - asr, 0)]], fmt="o", ms=9,
                    color=COL[d], capsize=3)
        ax.annotate(SHORT[d], (ovh, asr), xytext=(6, 6), textcoords="offset points")
    ax.set_xlabel("benign TTFT p50 overhead vs D0 (%)")
    ax.set_ylabel("residual A2 exact recovery")
    ax.set_title("Issue 9 Fig 4 - Security vs performance of detector variants (measured)")
    fig.tight_layout()
    fig.savefig(FIG / "issue9_fig4_pareto.png", dpi=150)
    plt.close(fig)

    # Table 2: natural errors by category
    nat = json.loads(Path(a.natural).read_text())
    rows2 = []
    bench = nat.get("benchmark_detector")

    def f2(x):
        return "n/a" if x is None else f"{x:.2f}"
    for cat, sup in (("MEDICAL", "partial"), ("ENTERPRISE_CONFIDENTIAL", "not supported")):
        v = nat[cat]
        rows2.append((cat, sup, "PresidioGate (M3 pipeline: PERSON, DATE_TIME, MEDICAL_LICENSE, "
                      "US_DRIVER_LICENSE + keyword list of ~20 conditions)", v["n"],
                      f2(v['overall_fnr']), f"{f2(v['no_name_fnr'])} (n={v['no_name_n']})",
                      f"{f2(1 - v['with_name_recall'])} (n={v['with_name_n']})", "-"))
        if bench:
            b = bench[cat]
            rows2.append((cat, sup, "benchmark content detector (D3/D4/D5: src/detector.py, no condition "
                          "keyword list)", b["n"], f2(b["fnr_d3"]),
                          f"{f2(b['fnr_d3_no_name'])} (n={b['no_name_n']})",
                          f"{f2(b['fnr_d3_with_name'])} (n={b['with_name_n']})",
                          f"{f2(b['exposed_d4'])} (no name {f2(b['exposed_d4_no_name'])}, "
                          f"with name {f2(b['exposed_d4_with_name'])}); levels {b['risk_levels']}"))
    benign_sens = perf.get(M.perf_key("D4_risk_adaptive", "L0"))
    rows2.append(("CONTACT + MEDICAL (benign workload requests: name, email, phone, condition)",
                  "supported", "benchmark content detector", "272 sensitive requests",
                  f2(benign_sens['sensitive_share_rate']) if benign_sens else "n/a", "-", "-",
                  f2(benign_sens['sensitive_share_rate']) if benign_sens else "n/a"))
    hdr2 = ["Category", "Presidio support", "Detector", "n",
            "FNR (no PII reported -> D3 shares)", "FNR without a name", "FNR with a name",
            "Exposed under D4 (risk LOW/CLEAN -> shared)"]
    vers = nat.get("versions") or {}
    note = ("" if bench else " **This file predates the benchmark-detector measurement: only PresidioGate "
            "was measured, which is NOT the detector used by D3/D4/D5.**")
    (FIG / "issue9_table2_category_leakage.md").write_text(
        "## Issue 9 Table 2 - Natural detector errors by category\n\n| " + " | ".join(hdr2) + " |\n|"
        + "---|" * len(hdr2) + "\n" + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows2)
        + f"\nNatural errors: `{Path(a.natural).name}` (independently written test set; versions {vers}; "
        f"determinism flips in 3 repeats (PresidioGate): {nat.get('determinism_flips_in_3_repeats')})."
        + note + " A request that is shared is exposed to the cross-tenant attack exactly like an "
        "injected miss (Fig 1 / Fig 3, controlled sweep). MEDIUM risk is RESTRICTED (tenant salt) by D4, "
        "which also keeps it away from another tenant.\n")

    out["table1_rows"] = rows1
    out["table2_rows"] = rows2
    out["inputs_sha256"] = {p.name: rp.sha256(p) for p in (prim / "trials.jsonl", g1 / "trials.jsonl",
                                                           g1 / "perf.jsonl", Path(a.natural))}
    (FIG / "issue9_figures_data.json").write_text(json.dumps(out, indent=2, default=float))
    print((FIG / "issue9_table1_detector_comparison.md").read_text())
    print((FIG / "issue9_table2_category_leakage.md").read_text())


if __name__ == "__main__":
    main()
