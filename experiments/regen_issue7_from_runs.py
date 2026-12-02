#!/usr/bin/env python3
"""
experiments/regen_issue7_from_runs.py
======================================
Issue #7 (GitHub #22) -- Fig 3 (sharing / isolation by risk level) and Table 2
(risk level -> detector condition -> cache action), from the raw benign-workload log of
the G1 run (PII-free documents) and from the decision rules in the source code.

Fig 1 (architecture), Fig 2 (security-performance Pareto) and Table 1 (defense comparison)
are produced by experiments/reproduce_paper.py (figures/final/fig1, fig7, table IV).

Usage
  python experiments/regen_issue7_from_runs.py experiments/results/final/<G1 run dir>
"""
from __future__ import annotations

import collections
import json

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "experiments" / "figures"
SRC = ROOT / "src"
SHOW = ["D3_binary_pii", "D4_risk_adaptive", "AB2_content_confidence", "D5_risk_behavior",
        "AB3_behavior_only", "P1_presidio_semantic"]
SHORT = {"D3_binary_pii": "D3", "D4_risk_adaptive": "D4", "AB2_content_confidence": "AB2",
         "D5_risk_behavior": "D5", "AB3_behavior_only": "AB3", "P1_presidio_semantic": "P1"}
ACT_COL = {"SHARE": "#2ca02c", "RESTRICT": "#ff7f0e", "ISOLATE": "#d62728"}


def _const(path: Path, name: str) -> str:
    """Module-level constant from a source file (parsed, not imported)."""
    import ast
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        tgt = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in tgt) and node.value is not None:
            v = ast.literal_eval(node.value)
            return ", ".join(sorted(v)) if isinstance(v, (set, frozenset)) else str(v)
    raise SystemExit(f"constant {name} not found in {path}")


def main(run: Path):
    man = json.loads((run / "manifest.json").read_text())
    if man["config"]["perf"].get("benign_docs") != "realistic":
        raise SystemExit("run does not use the PII-free benign workload")
    rows = [json.loads(l) for l in (run / "perf.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["level"] == "L0" and not r.get("fpr")
            and r.get("style", "rag_templated") == "rag_templated"]

    # Fig 3: action shares per defense, split by ground truth and by detected risk level
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    counts = {}
    for ax, split in zip(axs, ("ground truth", "detected risk level")):
        labels, stacks = [], collections.defaultdict(list)
        for d in SHOW:
            rs = [r for r in rows if r["defense"] == d]
            if not rs:
                continue
            groups = (("clean", [r for r in rs if not r["sensitive"]]),
                      ("sensitive", [r for r in rs if r["sensitive"]])) if split == "ground truth" else \
                tuple((lv, [r for r in rs if r["risk"] == lv]) for lv in ("LOW", "MEDIUM", "HIGH"))
            for g, gr in groups:
                if not gr:
                    continue
                labels.append(f"{SHORT[d]}\n{g}")
                c = collections.Counter(r["action"] for r in gr)
                counts[f"{d}|{split}|{g}"] = dict(c)
                for a in ACT_COL:
                    stacks[a].append(c.get(a, 0) / len(gr))
        bottom = [0.0] * len(labels)
        for a, col in ACT_COL.items():
            ax.bar(range(len(labels)), stacks[a], bottom=bottom, color=col, label=a)
            bottom = [b + v for b, v in zip(bottom, stacks[a])]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("share of benign requests")
        ax.set_title(f"by {split}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle(f"Issue 7 Fig 3 - Cache action by risk level (benign workload, L0, run {run.name})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "issue7_fig3_risk_level_breakdown.png", dpi=150)
    plt.close(fig)

    det = SRC / "detector.py"
    pd_ = SRC / "kv_attack" / "probe_detector.py"
    bd = man["config"]["behavior_detector"]
    md = f"""## Issue 7 Table 2 - Risk level -> detector condition -> cache action

Rules as implemented (values read from the source files and the run's config).

**Content risk** (`src/detector.py::_compute_risk`, `src/kv_attack/risk_signal.py`):

| Risk level | Detector condition | D3 action | D4 action | D5 action (with OK suspicion) |
|---|---|---|---|---|
| HIGH | any entity of a type in `_HIGH_RISK_TYPES` = {{{_const(det, '_HIGH_RISK_TYPES')}}}, or >= 3 entities of which at least one has score >= 0.7 | ISOLATE | ISOLATE (per-request salt) | ISOLATE |
| MEDIUM | any entity with score >= 0.7 (otherwise) | ISOLATE | RESTRICT (tenant salt) | RESTRICT |
| LOW | entities only with score < 0.7 | ISOLATE (any PII) | SHARE | SHARE |
| LOW (clean) | no entity (DATE_TIME / NRP ignored) | SHARE | SHARE | SHARE |

Confidence gate (AB2, D5): a detection whose max score is below {man['config']['confidence_gate']} is treated as LOW.
P1 = D3 rule with Presidio + BART zero-shot judge (`facebook/bart-large-mnli`, PII if score >= 0.70) for
requests Presidio does not rate HIGH.

**Behaviour suspicion** (`src/kv_attack/probe_detector.py`, `src/kv_attack/dynamic_policy.py`):
score = {_const(pd_, 'WEIGHT_PREFIX')} x repeated near-identical prefix + {_const(pd_, 'WEIGHT_FREQUENCY')} x high
request rate + {_const(pd_, 'WEIGHT_SUBSTITUTION')} x systematic slot substitution + {_const(pd_, 'WEIGHT_MISS_STREAK')} x
cache-miss streak.  WARN if score >= {bd['threshold_med']} -> RESTRICT; ALERT if score >= {bd['threshold_high']}
-> ISOLATE and {bd['cooldown_probes']} further requests ISOLATE (cooldown).  D5 = most restrictive of the content and
behaviour actions; AB3 = behaviour only.

**Observed in run `{run.name}`** (benign workload, load L0, 3 seeds; action counts):

| Defense | split | group | SHARE | RESTRICT | ISOLATE |
|---|---|---|---|---|---|
""" + "".join(f"| {SHORT[k.split('|')[0]]} | {k.split('|')[1]} | {k.split('|')[2]} | {v.get('SHARE', 0)} | "
              f"{v.get('RESTRICT', 0)} | {v.get('ISOLATE', 0)} |\n" for k, v in counts.items())
    (FIG / "issue7_table2_risk_action_mapping.md").write_text(md)
    (FIG / "issue7_figures_data.json").write_text(json.dumps(
        {"run": run.name, "counts": counts}, indent=2))
    print(md)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
