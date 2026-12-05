#!/usr/bin/env python3
"""
experiments/generate_figures.py
================================
Issue #2 (GitHub #17) -- Figures A-C and Tables A-B, generated ONLY from committed
raw / per-victim result files.  No number in this script is typed by hand; the
script stops (non-zero exit) if a required file is missing or if the per-victim
summary cannot be re-derived exactly from the raw probe log.

Inputs (all under experiments/results/)
  kv_week13_final_rerun.json                     canonical n=50 two-stage run WITH raw probes
  kv_week13_final_rerun.json.raw_probes.jsonl    one line per probe (3,107 lines)
  kv_week13_final.json                           earlier n=50 run (summary only, no raw probes;
                                                 kept for transparency + failure analysis)
  final/vllm-20261118-183558-892f4bdf/trials.jsonl
                                                 same-testbed A0/A1/A2 comparison (Issue #10)

Outputs (experiments/figures/)
  fig_a_ttft_ecdf.png/.json          TTFT ECDF by ground-truth cache state (miss/partial/full)
  fig_b_query_cost.png/.json         query-cost distributions, same model/template/server
  fig_c_recovery_ci.png/.json        exact recovery with Wilson 95% CI
  fig_a2_calibration_drift.png       why the earlier run reached only 68%
  table_a_attack_comparison.md/.csv
  table_b_state_comparison.md/.csv
  issue2_failure_analysis.md
  issue2_provenance.json             input sha256 + raw->summary reproduction check

Usage
  python experiments/generate_figures.py
"""
from __future__ import annotations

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
RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "experiments" / "analysis"))
import raw_probes as rp  # noqa: E402
from stats import quantiles  # noqa: E402

RERUN = RES / "kv_week13_final_rerun.json"
RERUN_RAW = RES / "kv_week13_final_rerun.json.raw_probes.jsonl"
EARLIER = RES / "kv_week13_final.json"
FINAL_RUN = RES / "final" / "vllm-20261118-183558-892f4bdf"
FINAL_TRIALS = FINAL_RUN / "trials.jsonl"
H0 = float(np.log2(2000))


def _need(p: Path) -> Path:
    if not p.exists():
        raise SystemExit(f"[generate_figures] REQUIRED input missing: {p.relative_to(ROOT)}")
    return p


def _md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)


def _csv(headers, rows) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=headers, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _ecdf(xs):
    xs = np.sort(np.asarray(xs, float))
    return xs, np.arange(1, xs.size + 1) / xs.size


def _q(xs, q):
    return float(np.percentile(np.asarray(xs, float), q))


# ───────────────────────────── load + verify ─────────────────────────────────
K = rp.attack_constants()
rerun = json.loads(_need(RERUN).read_text())
raw = rp.load_jsonl(_need(RERUN_RAW))
byv = rp.by_victim(raw)
rebuilt = {v: rp.rebuild_victim(st, K) for v, st in byv.items()}
problems = rp.check_against_summary(
    rebuilt, rerun["results"], fields=("stage1_api_calls", "stage2_api_calls",
                                       "total_api_calls", "exact_match"))
if problems:
    print("\n".join(problems))
    raise SystemExit("[generate_figures] raw probes do NOT reproduce the stored summary -- refusing to plot")
print(f"[generate_figures] {RERUN_RAW.name}: {len(raw)} probes, {len(byv)} victims; "
      f"summary re-derived exactly for {len(rebuilt)}/{len(rerun['results'])} victims")

earlier = json.loads(_need(EARLIER).read_text())
trials = {}
for ln in _need(FINAL_TRIALS).read_text().splitlines():
    t = json.loads(ln)
    if not t.get("error"):
        trials[t["trial_key"]] = t
same_tb = {a: [t for t in trials.values() if t["attack"] == a and t["defense"] == "D0_no_defense"
               and t["load"] == "L0" and float(t["fnr"]) == 0.0] for a in ("A0", "A1", "A2")}
final_manifest = json.loads((FINAL_RUN / "manifest.json").read_text())


def _find_g4():
    """Completed REAL run of configs/linear_baseline_g4.yaml (A1 vs A2 on the same 30 victims),
    if one has been committed.  Newest wins."""
    best = None
    for mp in sorted((RES / "final").glob("*/manifest.json")):
        m = json.loads(mp.read_text())
        if (m.get("backend_kind") == "real" and m.get("status") == "complete"
                and str(m.get("config_path", "")).replace("\\", "/").endswith("linear_baseline_g4.yaml")):
            best = mp.parent
    return best


G4_RUN = _find_g4()
g4 = None
if G4_RUN:
    _t = {}
    for ln in (G4_RUN / "trials.jsonl").read_text().splitlines():
        t = json.loads(ln)
        if not t.get("error"):
            _t[t["trial_key"]] = t
    g4 = {a: [t for t in _t.values() if t["attack"] == a and t["defense"] == "D0_no_defense"]
          for a in ("A1", "A2")}
    print(f"[generate_figures] same-setup baseline run found: {G4_RUN.name} "
          f"(A1 n={len(g4['A1'])}, A2 n={len(g4['A2'])})")

calib = rerun["calibration"]
T1, T2 = calib["t1_threshold_ms"], calib["t2_threshold_ms"]
states = rp.labelled_ttfts(byv, rebuilt)
gates = rp.gate_samples(byv, rebuilt)


# ───────────────────────────── Fig A ─────────────────────────────────────────
def fig_a():
    labels = {"miss": "Miss (no private block cached)",
              "partial": "Partial hit (name blocks cached)",
              "full": "Full hit (all private blocks cached)"}
    colors = {"miss": "#d62728", "partial": "#ff7f0e", "full": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for s in ("miss", "partial", "full"):
        x, y = _ecdf(states[s])
        ax.step(x, y, where="post", color=colors[s], lw=1.8, label=f"{labels[s]}, n={len(states[s])}")
    ax.axvline(T1, color="#555", ls="--", lw=1, label=f"T1 calibrated = {T1:.1f} ms")
    ax.axvline(T2, color="#999", ls=":", lw=1.2, label=f"T2 calibrated = {T2:.1f} ms")
    ax.set_xscale("log")
    ax.set_xlabel("TTFT (ms, log scale)")
    ax.set_ylabel("ECDF")
    ax.set_title("Fig A - TTFT by ground-truth cache state\n"
                 f"{RERUN.name}: every attack probe, n={len(raw)}")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_a_ttft_ecdf.png", dpi=150)
    plt.close(fig)
    (FIG / "fig_a_ttft_ecdf.json").write_text(json.dumps({
        "source": [RERUN_RAW.name], "label_rule": rp.__doc__.split("Ground-truth")[1].strip(),
        "thresholds_ms": {"t1_calibrated": T1, "t2_calibrated": T2},
        "states": {s: {"n": len(v), **quantiles(v, (5, 50, 95, 99))} for s, v in states.items()},
    }, indent=2))


# ───────────────────────────── Table B ───────────────────────────────────────
def table_b():
    rows, data = [], {}
    comps = [("Stage-1 name gate: partial hit vs miss", *gates["stage1_name_gate"]),
             ("Stage-2 condition gate: full hit vs partial hit", *gates["stage2_cond_gate"]),
             ("Full hit vs miss", states["full"], states["miss"])]
    for name, pos, neg in comps:
        m = rp.oracle_metrics(pos, neg)
        data[name] = m
        rows.append({
            "State comparison": name,
            "n (hit / non-hit)": f"{m['n_pos']} / {m['n_neg']}",
            "TTFT median hit (ms)": f"{np.median(pos):.1f}",
            "TTFT median non-hit (ms)": f"{np.median(neg):.1f}",
            "Gap (ms)": f"{m['median_gap_ms']:.1f}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "TPR@1%FPR": f"{m['tpr_at_1pct_fpr']:.3f}",
            "TPR@5%FPR": f"{m['tpr_at_5pct_fpr']:.3f}",
        })
    h = list(rows[0])
    note = (f"\n\nComputed from individual attack probes in `{RERUN_RAW.name}`, each labelled by its "
            "ground-truth cache state (see `experiments/analysis/raw_probes.py`). Gap = difference of "
            "medians. Every value is empirical; nothing is derived from means/stds.\n")
    (FIG / "table_b_state_comparison.md").write_text(
        "## Table B - Cache-state separability (empirical, from raw probes)\n\n" + _md_table(h, rows) + note)
    (FIG / "table_b_state_comparison.csv").write_text(_csv(h, rows))
    return data


# ───────────────────────────── Table A / Fig B / Fig C ───────────────────────
def _row(label, n, k, calls, time_s, time_kind, source):
    r = rp.recovery(k, n)
    return {"Attack": label, "N": n, "Exact recovery": f"{k}/{n}",
            "ASR": f"{r['rate']:.3f}",
            "Wilson 95% CI": f"[{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]",
            "Median queries": f"{np.median(calls):.0f}" if calls else "n/a",
            "P95 queries": f"{_q(calls, 95):.0f}" if calls else "n/a",
            "Median time (s)": f"{np.median(time_s):.1f} ({time_kind})" if time_s else "n/a",
            "Source": source}


def attacks():
    rr = list(rebuilt.values())
    rows = [_row("A2 two-stage - canonical rerun (raw probes)", len(rr),
                 sum(r["exact_match"] for r in rr), [r["total_api_calls"] for r in rr],
                 [r["logged_probe_model_time_s"] for r in rr], "sum of probe TTFTs",
                 f"{RERUN_RAW.name}")]
    er = earlier["results"]
    rows.append(_row("A2 two-stage - earlier run (summary only, no raw probes)", len(er),
                     sum(r["exact_match"] for r in er), [r["total_api_calls"] for r in er],
                     None, "", f"{EARLIER.name}"))
    for a, lab in (("A2", "A2 two-stage"), ("A1", "A1 linear scan, early exit"),
                   ("A0", "A0 exhaustive enumeration")):
        ts = same_tb[a]
        rows.append(_row(f"{lab} - same-testbed benchmark", len(ts),
                         sum(t["exact_match"] for t in ts), [t["total_api_calls"] for t in ts],
                         [t["attack_time_model_s"] for t in ts], "sum of attacker TTFTs",
                         f"final/{FINAL_RUN.name}/trials.jsonl (D0, L0, seeds "
                         f"{sorted({t['seed'] for t in ts})})"))
    g4_note = ""
    if g4:
        g4m = json.loads((G4_RUN / "manifest.json").read_text())
        for a, lab in (("A2", "A2 two-stage"), ("A1", "A1 linear scan, early exit")):
            ts = g4[a]
            rows.insert(1 if a == "A2" else 2, _row(
                f"{lab} - same-setup baseline run (n={len(ts)})", len(ts),
                sum(t["exact_match"] for t in ts), [t["total_api_calls"] for t in ts],
                [t["attack_time_model_s"] for t in ts], "sum of attacker TTFTs",
                f"final/{G4_RUN.name}/trials.jsonl (seeds {sorted({t['seed'] for t in ts})})"))
        q2 = [t["total_api_calls"] for t in g4["A2"]]
        q1 = [t["total_api_calls"] for t in g4["A1"]]
        g4_note = f"""

**Main same-setup comparison (run `{G4_RUN.name}`).** A1 and A2 attacked the SAME {len(q1)} victims
(same seeds), same model, template and server (`{g4m.get('server_flags')}`), no defense. Median
queries {np.median(q2):.0f} (A2) vs {np.median(q1):.0f} (A1); EERQ = H0/mean(Q) {H0/np.mean(q2):.4f} vs
{H0/np.mean(q1):.4f} bits/query, i.e. A2 is {np.mean(q1)/np.mean(q2):.1f}x more query-efficient."""
    h = list(rows[0])
    a2 = same_tb["A2"]
    a1 = same_tb["A1"]
    note = g4_note + f"""

**Same-testbed benchmark rows.** The last three rows come from one run
(`{FINAL_RUN.name}`): same model (`{final_manifest['config']['model_id']}`), same
two-stage template, same vLLM server and flags (`{final_manifest['server_flags']}`), same victims per
seed. On this testbed the two-stage attack needs a median of {np.median([t['total_api_calls'] for t in a2]):.0f}
queries vs {np.median([t['total_api_calls'] for t in a1]):.0f} for the linear scan
(EERQ = H0/mean(Q): {H0/np.mean([t['total_api_calls'] for t in a2]):.4f} vs
{H0/np.mean([t['total_api_calls'] for t in a1]):.4f} bits/query, ratio
{np.mean([t['total_api_calls'] for t in a1])/np.mean([t['total_api_calls'] for t in a2]):.1f}x).

**Not included:** `kv_attack_results_50.json` (Week-10 linear baseline, n=50). It used a different
model (`meta-llama/Llama-3.1-8B-Instruct`), a different 17-block template and gave the DOB to the
attacker, so it is not the same setup as the two-stage runs.

**Two n=50 runs.** The canonical rerun (raw probes committed, {sum(r['exact_match'] for r in rr)}/50) and
the earlier run ({sum(r['exact_match'] for r in er)}/50) used the same model, seed, victims and attack
algorithm (only logging code changed between them);
the difference is explained in `issue2_failure_analysis.md` (calibration drift).

Time: "sum of probe TTFTs" is model-side time of the logged candidate probes (excludes reseed /
confirmation requests); "sum of attacker TTFTs" covers every attacker request. Both are derived from
the raw logs.
"""
    (FIG / "table_a_attack_comparison.md").write_text(
        "## Table A - Attack comparison\n\n" + _md_table(h, rows) + note)
    (FIG / "table_a_attack_comparison.csv").write_text(_csv(h, rows))

    # Fig B: query cost, same testbed (+ canonical rerun)
    series = [("A2 two-stage (canonical rerun)", [r["total_api_calls"] for r in rr], "#2ca02c", "-"),
              ("A2 two-stage (same testbed)", [t["total_api_calls"] for t in a2], "#1f77b4", "--"),
              ("A1 linear, early exit (same testbed)", [t["total_api_calls"] for t in a1], "#ff7f0e", "-."),
              ("A0 exhaustive (same testbed)", [t["total_api_calls"] for t in same_tb["A0"]], "#d62728", ":")]
    if g4:
        series += [("A2 two-stage (baseline run, same victims)", [t["total_api_calls"] for t in g4["A2"]], "#17becf", "-"),
                   ("A1 linear (baseline run, same victims)", [t["total_api_calls"] for t in g4["A1"]], "#9467bd", "-")]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for lab, xs, c, ls in series:
        x, y = _ecdf(xs)
        ax.step(x, y, where="post", color=c, ls=ls, lw=1.8,
                label=f"{lab}: n={len(xs)}, median={np.median(xs):.0f}, p95={_q(xs, 95):.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("Queries per victim (log scale)")
    ax.set_ylabel("ECDF")
    ax.set_title("Fig B - Query cost: two-stage vs linear (same model, template, server)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_b_query_cost.png", dpi=150)
    plt.close(fig)
    (FIG / "fig_b_query_cost.json").write_text(json.dumps(
        {"sources": [RERUN_RAW.name, f"final/{FINAL_RUN.name}/trials.jsonl"],
         "series": {lab: {"n": len(xs), "calls": xs} for lab, xs, _, _ in series}}, indent=2))

    # Fig C
    bars = [("Two-stage\ncanonical rerun", sum(r["exact_match"] for r in rr), len(rr), "#2ca02c"),
            ("Two-stage\nearlier run", sum(r["exact_match"] for r in er), len(er), "#98df8a"),
            ("A2 two-stage\nsame testbed", sum(t["exact_match"] for t in a2), len(a2), "#1f77b4"),
            ("A1 linear\nsame testbed", sum(t["exact_match"] for t in a1), len(a1), "#ff7f0e"),
            ("A0 exhaustive\nsame testbed", sum(t["exact_match"] for t in same_tb["A0"]),
             len(same_tb["A0"]), "#d62728")]
    if g4:
        bars += [("A2 two-stage\nbaseline run", sum(t["exact_match"] for t in g4["A2"]), len(g4["A2"]), "#17becf"),
                 ("A1 linear\nbaseline run", sum(t["exact_match"] for t in g4["A1"]), len(g4["A1"]), "#9467bd")]
    fig, ax = plt.subplots(figsize=(8 + (2 if g4 else 0), 4.5))
    out = []
    for i, (lab, k, n, c) in enumerate(bars):
        r = rp.recovery(k, n)
        lo, hi = r["wilson95"]
        ax.bar(i, r["rate"], color=c, width=0.6)
        ax.errorbar(i, r["rate"], yerr=[[max(r["rate"] - lo, 0.0)], [max(hi - r["rate"], 0.0)]], fmt="none",
                    ecolor="black", capsize=6, lw=1.5)
        ax.text(i, min(hi + 0.03, 1.08), f"{k}/{n}", ha="center", fontsize=9)
        out.append({"label": lab.replace("\n", " "), **r})
    ax.axhline(0.8, color="#888", ls="--", lw=1, label="pre-registered target 0.80")
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Exact recovery (name + condition)")
    ax.set_title("Fig C - Exact recovery with Wilson 95% CI")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_c_recovery_ci.png", dpi=150)
    plt.close(fig)
    (FIG / "fig_c_recovery_ci.json").write_text(json.dumps(
        {"sources": [RERUN_RAW.name, EARLIER.name, f"final/{FINAL_RUN.name}/trials.jsonl"],
         "bars": out}, indent=2))


# ───────────────────────────── failure analysis (68% run) ────────────────────
def failure_analysis():
    c = earlier["calibration"]
    t1 = c["t1_threshold_ms"]
    rows, xs_ok, ys_ok, xs_bad, ys_bad = [], [], [], [], []
    for r in earlier["results"]:
        gt = r["ground_truth"]
        wrong = [s["mean_ttft"] for s in r["top_scan_s1"] if s["name"] != gt["name"]]
        if not wrong:
            continue
        lowest_wrong = min(wrong)
        if r["exact_match"]:
            xs_ok.append(r["victim_id"]); ys_ok.append(lowest_wrong)
        else:
            xs_bad.append(r["victim_id"]); ys_bad.append(lowest_wrong)
            rows.append({"victim": r["victim_id"],
                         "name correct": gt["name"] == r["recovered"]["name"],
                         "condition correct": gt["condition"] == r["recovered"]["condition"],
                         "stage-1 calls": r["stage1_api_calls"],
                         "lowest wrong-name TTFT (ms)": f"{lowest_wrong:.1f}",
                         "below T1?": lowest_wrong < t1})
    n_fail = len([r for r in earlier["results"] if not r["exact_match"]])
    fa_rows = [r for r in rows if not r["name correct"] and r["below T1?"]]
    n_false_accept = len(fa_rows)
    fa_ttfts = [float(r["lowest wrong-name TTFT (ms)"]) for r in fa_rows]
    other = [r for r in rows if r not in fa_rows]
    other_txt = "".join(
        f"\n- victim {r['victim']}: no wrong-name probe fell below T1 and the true name was not "
        f"accepted either ({r['stage-1 calls']} stage-1 calls = full scan), so the attack fell back to "
        f"the lowest-TTFT guess, which was wrong." for r in other)

    # rerun, from raw: per-victim median wrong-name stage-1 TTFT
    rx, ry = [], []
    for v, st in sorted(byv.items()):
        w = [p["ttft_ms"] for p in st[1] if p["candidate"] != p["truth"]]
        if w:
            rx.append(v); ry.append(float(np.min(w)))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    ax = axs[0]
    ax.axhspan(c["miss_mean_ms"] - c["miss_std_ms"], c["miss_mean_ms"] + c["miss_std_ms"],
               color="#d62728", alpha=0.12, label=f"calibration miss mean +/- sd ({c['miss_mean_ms']:.0f} ms)")
    ax.axhline(t1, color="#555", ls="--", lw=1, label=f"T1 = {t1:.1f} ms")
    ax.scatter(xs_ok, ys_ok, s=18, color="#2ca02c", label="victim recovered")
    ax.scatter(xs_bad, ys_bad, s=26, color="#d62728", marker="x", label="victim failed")
    ax.set_title(f"Earlier run ({EARLIER.name}): {sum(r['exact_match'] for r in earlier['results'])}/50",
                 fontsize=9)
    ax.set_xlabel("victim index (= time order)")
    ax.set_ylabel("lowest wrong-name stage-1 TTFT (ms)")
    ax.legend(fontsize=7)
    ax = axs[1]
    cr = rerun["calibration"]
    ax.axhspan(cr["miss_mean_ms"] - cr["miss_std_ms"], cr["miss_mean_ms"] + cr["miss_std_ms"],
               color="#d62728", alpha=0.12, label=f"calibration miss mean +/- sd ({cr['miss_mean_ms']:.0f} ms)")
    ax.axhline(cr["t1_threshold_ms"], color="#555", ls="--", lw=1, label=f"T1 = {cr['t1_threshold_ms']:.1f} ms")
    ax.scatter(rx, ry, s=18, color="#1f77b4", label="lowest wrong-name TTFT (all probes)")
    ax.set_title(f"Canonical rerun ({RERUN.name}): {sum(r['exact_match'] for r in rebuilt.values())}/50",
                 fontsize=9)
    ax.set_xlabel("victim index (= time order)")
    ax.legend(fontsize=7)
    fig.suptitle("Fig A2 - Miss latency vs calibrated threshold T1 over the course of each run", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_a2_calibration_drift.png", dpi=150)
    plt.close(fig)

    h = list(rows[0]) if rows else []
    md = f"""## Issue #2 - Why the earlier n=50 run reached {sum(r['exact_match'] for r in earlier['results'])}/50

Source: `{EARLIER.name}` (per-victim `top_scan_s1` = the 3 lowest stage-1 TTFTs kept by that run).
Calibration of that run: miss mean {c['miss_mean_ms']:.1f} +/- {c['miss_std_ms']:.1f} ms,
partial-hit mean {c['s1_hit_mean_ms']:.1f} ms, T1 = {t1:.1f} ms.

{n_false_accept} of {n_fail} failed victims accepted a WRONG name at stage 1 whose TTFT was below T1.
Wrong-name probes are cache misses; during calibration misses took ~{c['miss_mean_ms']:.0f} ms, but for these
victims a miss took only {min(fa_ttfts):.0f}-{max(fa_ttfts):.0f} ms, i.e. below the fixed threshold. The
server's miss latency drifted downward after calibration (left panel of `fig_a2_calibration_drift.png`;
the last four victims all fail on their first probes), so the one-shot calibration became invalid. Once a
wrong name is accepted, stage 2 cannot succeed.
{other_txt}

In the canonical rerun (right panel) miss latency stayed close to its calibration value for the whole run
and {sum(r['exact_match'] for r in rebuilt.values())}/50 victims were recovered. Same model, seed, victims
and attack algorithm; the only code changes between the two runs were logging (raw-probe output, recorded
threshold fields), not the attack.

This is a limitation of the attack (fixed one-shot calibration under non-stationary server latency) and is
reported as such.

{_md_table(h, rows) if rows else ''}
"""
    (FIG / "issue2_failure_analysis.md").write_text(md)
    return {"n_fail": n_fail, "n_false_accept_below_t1": n_false_accept}


if __name__ == "__main__":
    fig_a()
    tb = table_b()
    attacks()
    fa = failure_analysis()
    prov = {
        "generated_by": "experiments/generate_figures.py",
        "inputs": {str(p.relative_to(ROOT)).replace("\\", "/"): rp.sha256(p)
                   for p in (RERUN, RERUN_RAW, EARLIER, FINAL_TRIALS, FINAL_RUN / "manifest.json")
                   + ((G4_RUN / "trials.jsonl", G4_RUN / "manifest.json") if G4_RUN else ())},
        "attack_constants": K,
        "raw_to_summary_check": {"victims": len(rebuilt), "mismatches": problems,
                                 "fields": ["stage1_api_calls", "stage2_api_calls",
                                            "total_api_calls", "exact_match"]},
        "oracle_from_raw": tb,
        "failure_analysis": fa,
        "rerun_reproduction_command": (
            "cd src && python -m kv_attack.week13_harness --backend vllm --n-victims 50 "
            "--n-calib 200 --seed 42 --output ../experiments/results/kv_week13_final_rerun.json"),
    }
    (FIG / "issue2_provenance.json").write_text(json.dumps(prov, indent=2, default=float))
    for f in ("fig_a_ttft_ecdf.png", "fig_b_query_cost.png", "fig_c_recovery_ci.png",
              "fig_a2_calibration_drift.png", "table_a_attack_comparison.md",
              "table_b_state_comparison.md", "issue2_failure_analysis.md", "issue2_provenance.json"):
        print(f"  wrote experiments/figures/{f}")
