#!/usr/bin/env python3
"""
analyze_w15_intenant.py -- aggregate the Week-15 in-tenant attacker run.

Reads trials.jsonl from one run dir and reports, per defense, the exact-recovery
rate (and name-/condition-gate rates) with a Wilson 95% interval, split by whether
the attacker shared the victim's tenant (attacker_tenant == "tenant-victim") or not.

Analysis only: reads committed raw trials, computes nothing on a backend.
Usage:
    python experiments/analyze_w15_intenant.py experiments/results/final/<run-dir>
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: analyze_w15_intenant.py <run-dir>")
    run = Path(sys.argv[1])
    tf = run / "trials.jsonl"
    rows = [json.loads(l) for l in tf.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("error")]

    # group by (defense, attacker_tenant)
    g = defaultdict(list)
    for r in rows:
        atk = r.get("attacker_tenant", "tenant-attacker")
        where = "in-tenant" if atk == "tenant-victim" else "cross-tenant"
        g[(r["defense"], where)].append(r)

    order = ["D0_no_defense", "D1_full_isolation", "D2_tenant_salt",
             "D3_binary_pii", "D4_risk_adaptive", "D5_risk_behavior",
             "D5v2_risk_behavior_v2", "AB3_behavior_only", "AB3v2_behavior_v2_only"]

    def keyfn(k):
        d, w = k
        return (order.index(d) if d in order else 99, w)

    print(f"run: {run.name}")
    print(f"trials (no error): {len(rows)}")
    print()
    hdr = f"{'defense':<24}{'where':<13}{'exact':>10}  {'name_ok':>8} {'cond_ok':>8}  {'mean_Q':>8}  Wilson95"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for k in sorted(g, key=keyfn):
        d, where = k
        rs = g[k]
        n = len(rs)
        ex = sum(r["exact_match"] for r in rs)
        no = sum(r["name_ok"] for r in rs)
        co = sum(r["cond_ok"] for r in rs)
        q = [r.get("n_attacker_requests", 0) for r in rs]
        meanq = sum(q) / n if n else 0
        p, lo, hi = wilson(ex, n)
        print(f"{d:<24}{where:<13}{ex:>4}/{n:<5}  {no:>4}/{n:<3} {co:>4}/{n:<3}  "
              f"{meanq:>8.1f}  [{lo:.2f}, {hi:.2f}]")
        out[f"{d}|{where}"] = {"exact": ex, "n": n, "name_ok": no, "cond_ok": co,
                               "mean_q": round(meanq, 2), "wilson": [round(lo, 4), round(hi, 4)]}

    outp = run / "processed" / "w15_intenant_summary.json"
    outp.parent.mkdir(exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
