#!/usr/bin/env python3
"""
experiments/diagnose_behaviour_fp.py
=====================================
Issue #8 diagnostic: WHICH behaviour features make benign tenants look like probing?

The G1b run logged each benign request's suspicion score and level, but not the four
feature values.  The detector is deterministic given (prompt, TTFT, timestamp), so this
script replays the benign requests of the AB3 (behaviour-only) perf runs through the same
ProbeDetector with the same virtual clock as DefendedServer:
  * prompts are rebuilt with run_final_benchmark.benign_workload (same seed, config, style);
  * the per-trial session nonce of the system prefix is reproduced; the block-alignment pad
    words (which need the tokenizer) are omitted, a negligible difference for word overlap;
  * TTFTs come from the run's perf.jsonl; each tenant's clock advances by TTFT + 5 s think
    time (DefendedServer default for non-attacker roles); requests are replayed per tenant in
    index order (the run served them with 4 threads, so arrival order can differ slightly).
The replay is validated against the levels logged in the run (agreement reported).

Usage
  python experiments/diagnose_behaviour_fp.py experiments/results/final/<G1b run dir>
Outputs
  experiments/figures/issue8_benign_fp_diagnosis.md / .json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import run_final_benchmark as rfb  # noqa: E402
from kv_attack import victim_seeder as vs  # noqa: E402
from kv_attack.probe_detector import ProbeDetector  # noqa: E402

FEATS = ("repeated_prefix", "high_frequency", "substitution", "miss_streak")
DEFENSE = "AB3_behavior_only"
THINK_S = 5.0


class _Ctx:
    def __init__(self, sys_prefix):
        self.sys = sys_prefix


def main(run: Path):
    man = json.loads((run / "manifest.json").read_text())
    cfg = man["config"]
    bd = cfg["behavior_detector"]
    pcfg = cfg["perf"]
    calib = {r["seed"]: r["calibration"] for r in map(json.loads, (run / "calibration.jsonl").read_text().splitlines())}
    rows = [json.loads(l) for l in (run / "perf.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["defense"] == DEFENSE and r["level"] == "L0" and not r.get("fpr")]
    by_run = collections.defaultdict(dict)
    for r in rows:
        by_run[(r.get("style", "rag_templated"), r["seed"])][r["i"]] = r

    out, agree, total = {}, 0, 0
    for (style, seed), logged in sorted(by_run.items()):
        key = f"perf|{DEFENSE}|L0|{seed}" + (f"|style={style}" if style != "rag_templated" else "")
        epoch = f"{rfb.shash(key):08x}"
        ctx = _Ctx(f"Session {epoch}. " + vs._SYSTEM_PREFIX_RAW)
        reqs = rfb.benign_workload(ctx, seed, len(logged), pcfg, style=style)
        dets, clock = {}, collections.defaultdict(float)
        feats = collections.defaultdict(list)
        levels = collections.Counter()
        rates = collections.defaultdict(list)
        for q in reqs:
            lg = logged[q["i"]]
            assert lg["tenant"] == q["tenant"] and lg["sensitive"] == q["sensitive"], "workload rebuild mismatch"
            det = dets.setdefault(q["tenant"], ProbeDetector(
                client_id=q["tenant"], threshold_med=bd["threshold_med"],
                threshold_high=bd["threshold_high"], cooldown_probes=bd["cooldown_probes"]))
            clock[q["tenant"]] += lg["ttft_ms"] / 1e3 + THINK_S
            res = det.observe(q["prompt"], float(lg["ttft_ms"]),
                              cache_hit=bool(lg["ttft_ms"] < calib[seed]["t1_threshold_ms"]),
                              timestamp_s=clock[q["tenant"]])
            total += 1
            agree += res.level.value == lg["sus_level"]
            levels[res.level.value] += 1
            if not q["sensitive"]:
                for f in FEATS:
                    feats[f].append(float(res.features.get(f, 0.0)))
        for t, n in collections.Counter(q["tenant"] for q in reqs).items():
            rates[t] = 60.0 * (n - 1) / clock[t] if clock[t] else 0.0
        out[f"{style}|seed={seed}"] = {
            "clean_requests": len(feats["repeated_prefix"]),
            "feature_mean": {f: float(np.mean(v)) for f, v in feats.items()},
            "feature_share_ge_0_5": {f: float(np.mean([x >= 0.5 for x in v])) for f, v in feats.items()},
            "replayed_levels": dict(levels),
            "tenant_rate_req_per_min": {t: round(r, 1) for t, r in sorted(rates.items())}}

    agreement = agree / total if total else float("nan")
    w = {"repeated_prefix": 0.35, "high_frequency": 0.20, "substitution": 0.30, "miss_streak": 0.15}
    lines = ["## Issue 8 - Why benign tenants are flagged (behaviour detector, AB3)", "",
             f"Replay of the benign requests of run `{run.name}` through the same `ProbeDetector` "
             f"(thresholds WARN {bd['threshold_med']}, ALERT {bd['threshold_high']}). Replayed levels agree with "
             f"the levels logged in the run for {agreement:.1%} of {total} requests.", "",
             "| Style / seed | clean requests | mean repeated_prefix (w=0.35) | mean high_frequency (w=0.20) | "
             "mean substitution (w=0.30) | mean miss_streak (w=0.15) | mean tenant rate (req/min) |",
             "|---|---|---|---|---|---|---|"]
    for k, v in out.items():
        fm = v["feature_mean"]
        lines.append(f"| {k} | {v['clean_requests']} | {fm['repeated_prefix']:.2f} | {fm['high_frequency']:.2f} | "
                     f"{fm['substitution']:.2f} | {fm['miss_streak']:.2f} | "
                     f"{np.mean(list(v['tenant_rate_req_per_min'].values())):.1f} |")
    lines += ["", f"Score = 0.35 x repeated_prefix + 0.20 x high_frequency + 0.30 x substitution + 0.15 x "
              f"miss_streak. Detector baseline rate: 5 req/min (frequency feature is 0 at 5 req/min and 1 at "
              f"15 req/min). Feature weights {w}."]
    (ROOT / "experiments" / "figures" / "issue8_benign_fp_diagnosis.md").write_text("\n".join(lines) + "\n")
    (ROOT / "experiments" / "figures" / "issue8_benign_fp_diagnosis.json").write_text(json.dumps(
        {"run": run.name, "replay_agreement": agreement, "n_requests": total, "per_style_seed": out}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
