#!/usr/bin/env python3
"""
analyze_w15_behaviour_v2.py -- behaviour detector v1 vs v2 (Week-15).

Two questions, from committed raw files only:
  (1) SECURITY (trials.jsonl): does v2 still catch the attack?  Exact recovery per
      (defense, fnr) for AB3/AB3v2 and D5/D5v2, plus mean alerts and the index of
      the first non-SHARE action (detection speed).
  (2) COST / FALSE POSITIVES (perf.jsonl): on the benign workload, the fraction of
      benign requests the behaviour detector flags (sus_level != OK) and restricts
      (action != SHARE), split by whether the request carried PII (sensitive).
      AB3 vs AB3v2 isolates the behaviour detector's own FP (no content layer).

Analysis only; nothing runs on a backend.
Usage: python experiments/analyze_w15_behaviour_v2.py experiments/results/final/<run-dir>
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


def load(run, name):
    f = run / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def security(run):
    rows = [r for r in load(run, "trials.jsonl") if not r.get("error")]
    g = defaultdict(list)
    for r in rows:
        g[(r["defense"], float(r.get("fnr", 0.0)))].append(r)
    print("== SECURITY: exact recovery (attack still caught?) ==")
    hdr = f"{'defense':<26}{'fnr':>5}{'exact':>10}  {'mean_alerts':>11} {'first_nonshare':>14}  Wilson95"
    print(hdr); print("-" * len(hdr))
    out = {}
    for k in sorted(g, key=lambda x: (x[0], x[1])):
        rs = g[k]; n = len(rs)
        ex = sum(r["exact_match"] for r in rs)
        al = sum(r.get("n_alerts", 0) for r in rs) / n
        fns = [r.get("first_nonshare_attacker_req") for r in rs if r.get("first_nonshare_attacker_req") is not None]
        mfns = (sum(fns) / len(fns)) if fns else None
        p, lo, hi = wilson(ex, n)
        print(f"{k[0]:<26}{k[1]:>5}{ex:>4}/{n:<5}  {al:>11.1f} "
              f"{(f'{mfns:.1f}' if mfns is not None else '--'):>14}  [{lo:.2f}, {hi:.2f}]")
        out[f"{k[0]}|fnr={k[1]}"] = {"exact": ex, "n": n, "mean_alerts": round(al, 2),
                                     "mean_first_nonshare": (round(mfns, 2) if mfns is not None else None),
                                     "wilson": [round(lo, 4), round(hi, 4)]}
    return out


def perf(run):
    rows = load(run, "perf.jsonl")
    styles = sorted({r.get("style", "rag_templated") for r in rows})
    out = {}
    for style in styles + ["ALL"]:
        sub = rows if style == "ALL" else [r for r in rows if r.get("style", "rag_templated") == style]
        g = defaultdict(list)
        for r in sub:
            g[r["defense"]].append(r)
        print(f"\n== COST / FALSE POSITIVES on benign workload  [style={style}] ==")
        hdr = (f"{'defense':<26}{'n':>6}{'flag(!=OK)':>11}{'restrict(!=SHARE)':>18}"
               f"{'FP|clean':>12}{'FP|sens':>10}")
        print(hdr); print("-" * len(hdr))
        for d in sorted(g):
            rs = g[d]; n = len(rs)
            flag = sum(r.get("sus_level", "OK") != "OK" for r in rs)
            restr = sum(r.get("action", "SHARE") != "SHARE" for r in rs)
            clean = [r for r in rs if not r.get("sensitive")]
            sens = [r for r in rs if r.get("sensitive")]
            fpc = sum(x.get("action", "SHARE") != "SHARE" for x in clean)
            fps = sum(x.get("action", "SHARE") != "SHARE" for x in sens)
            rc = f"{fpc}/{len(clean)}" if clean else "-"
            rsn = f"{fps}/{len(sens)}" if sens else "-"
            print(f"{d:<26}{n:>6}{flag/n:>10.0%}{restr/n:>17.0%}{rc:>12}{rsn:>10}")
            out[f"{d}|{style}"] = {"n": n, "flag_rate": round(flag / n, 4),
                                   "restrict_rate": round(restr / n, 4),
                                   "fp_clean": rc, "fp_sensitive": rsn}
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: analyze_w15_behaviour_v2.py <run-dir>")
    run = Path(sys.argv[1])
    print(f"run: {run.name}\n")
    res = {"security": security(run), "perf": perf(run)}
    outp = run / "processed" / "w15_behaviour_v2_summary.json"
    outp.parent.mkdir(exist_ok=True)
    outp.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
