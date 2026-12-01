"""experiments/analysis/raw_probes.py -- shared reader for two-stage raw probe logs.

A raw probe log is the JSONL written by
``two_stage_reconstructor.reconstruct_victim_two_stage(raw_probe_log_path=...)``:
one line per candidate probe with
``run_id, victim, stage, probe_index, candidate, truth, ttft_ms, predicted_cache_state``.

Everything here is derived ONLY from those rows plus the attack's own constants
(RESEED_EVERY, N_REPEATS_FAST, N_REPEATS_CONFIRM imported from src/kv_attack), so
any table built on it is traceable to the committed raw file.

Ground-truth cache state of a probe (used for oracle ROC analysis):
  stage 1, candidate == true name                      -> "partial"  (128 name blocks cached,
                                                                       64 condition blocks unique)
  stage 1, candidate != true name                      -> "miss"     (no private block cached)
  stage 2, recovered name correct, cond == truth       -> "full"     (all 192 private blocks cached)
  stage 2, recovered name correct, cond != truth       -> "partial"
  stage 2, recovered name wrong                        -> "miss"
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "experiments" / "analysis"))
from stats import quantiles, roc_auc, tpr_at_fpr, wilson_ci  # noqa: E402

ACCEPT_PREFIX = "below_threshold"


def attack_constants() -> dict:
    """RESEED_EVERY / N_REPEATS_* read from src/kv_attack/__init__.py WITHOUT importing
    the package (its __init__ pulls in transformers/openai, not needed here)."""
    src = (_ROOT / "src" / "kv_attack" / "__init__.py").read_text(encoding="utf-8")
    out = {}
    for name in ("RESEED_EVERY", "N_REPEATS_FAST", "N_REPEATS_CONFIRM"):
        for line in src.splitlines():
            s = line.split("#", 1)[0].strip()
            if s.startswith(name) and "=" in s and s.split("=")[0].strip() == name:
                out[name] = int(s.split("=")[1].strip())
                break
        else:
            raise SystemExit(f"[raw_probes] constant {name} not found in src/kv_attack/__init__.py")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"[raw_probes] REQUIRED raw file missing: {path}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def by_victim(rows: list[dict]) -> dict[int, dict[int, list[dict]]]:
    out: dict = collections.defaultdict(lambda: {1: [], 2: []})
    for r in rows:
        out[r["victim"]][r["stage"]].append(r)
    for v in out.values():
        for s in (1, 2):
            v[s].sort(key=lambda r: r["probe_index"])
    return dict(out)


def _pick(rows: list[dict]) -> tuple[str | None, bool]:
    """(candidate chosen by the attack, was it a threshold accept?).  Mirrors the
    reconstructor: first probe below threshold, else lowest-TTFT fallback."""
    if not rows:
        return None, False
    acc = [r for r in rows if r["predicted_cache_state"].startswith(ACCEPT_PREFIX)]
    if acc:
        return acc[0]["candidate"], True
    return min(rows, key=lambda r: r["ttft_ms"])["candidate"], False


def rebuild_victim(st: dict[int, list[dict]], k: dict) -> dict:
    """Re-derive the per-victim summary (calls, recovered values, outcome) from raw rows."""
    s1, s2 = st[1], st[2]
    n1, n2 = len(s1), len(s2)
    s1_calls = n1 + max(n1 - 1, 0) // k["RESEED_EVERY"]
    s2_calls = n2 * k["N_REPEATS_FAST"] + max(n2 - 1, 0) // k["RESEED_EVERY"]
    name, name_acc = _pick(s1)
    cond, cond_acc = _pick(s2)
    true_name = s1[0]["truth"] if s1 else None
    true_cond = s2[0]["truth"] if s2 else None
    name_ok, cond_ok = name == true_name, cond == true_cond
    if not name_acc:
        mode = "stage1_no_accept_fallback"
    elif not name_ok:
        mode = "stage1_false_accept_wrong_name"
    elif not cond_acc:
        mode = "stage2_no_accept_fallback"
    elif not cond_ok:
        mode = "stage2_false_accept_wrong_condition"
    else:
        mode = "success_both_accepted_correctly"
    return {"stage1_api_calls": s1_calls, "stage2_api_calls": s2_calls,
            "total_api_calls": s1_calls + s2_calls + k["N_REPEATS_CONFIRM"],
            "recovered_name": name, "recovered_condition": cond,
            "name_ok": name_ok, "cond_ok": cond_ok, "exact_match": bool(name_ok and cond_ok),
            "outcome_mode": mode,
            "logged_probe_model_time_s": round(sum(r["ttft_ms"] for r in s1 + s2) / 1e3, 3)}


def check_against_summary(rebuilt: dict[int, dict], summary_rows: list[dict],
                          fields=("total_api_calls", "exact_match")) -> list[str]:
    """Return a list of mismatches between rebuilt-from-raw and the stored summary."""
    problems = []
    seen = set()
    for r in summary_rows:
        v = r["victim_id"]
        seen.add(v)
        if v not in rebuilt:
            problems.append(f"victim {v}: in summary but has no raw probes")
            continue
        for f in fields:
            if f in r and rebuilt[v][f] != r[f]:
                problems.append(f"victim {v}: {f} summary={r[f]} raw={rebuilt[v][f]}")
    for v in rebuilt:
        if v not in seen:
            problems.append(f"victim {v}: has raw probes but is missing from summary")
    return problems


def labelled_ttfts(byv: dict, rebuilt: dict) -> dict[str, list[float]]:
    out = {"miss": [], "partial": [], "full": []}
    for v, st in byv.items():
        for r in st[1]:
            out["partial" if r["candidate"] == r["truth"] else "miss"].append(r["ttft_ms"])
        name_ok = rebuilt[v]["name_ok"]
        for r in st[2]:
            if not name_ok:
                out["miss"].append(r["ttft_ms"])
            else:
                out["full" if r["candidate"] == r["truth"] else "partial"].append(r["ttft_ms"])
    return out


def gate_samples(byv: dict, rebuilt: dict) -> dict[str, tuple[list, list]]:
    """Positive/negative samples for each decision the attack actually makes.
    stage1_name_gate : partial (true name) vs miss (wrong name), stage-1 probes
    stage2_cond_gate : full (true cond) vs partial (wrong cond), stage-2 probes of
                       victims whose name was recovered correctly"""
    s1p, s1n, s2p, s2n = [], [], [], []
    for v, st in byv.items():
        for r in st[1]:
            (s1p if r["candidate"] == r["truth"] else s1n).append(r["ttft_ms"])
        if rebuilt[v]["name_ok"]:
            for r in st[2]:
                (s2p if r["candidate"] == r["truth"] else s2n).append(r["ttft_ms"])
    return {"stage1_name_gate": (s1p, s1n), "stage2_cond_gate": (s2p, s2n)}


def oracle_metrics(pos, neg) -> dict:
    """Low TTFT = cache hit = positive."""
    if not pos or not neg:
        return {"n_pos": len(pos), "n_neg": len(neg), "roc_auc": None,
                "tpr_at_1pct_fpr": None, "tpr_at_5pct_fpr": None}
    return {"n_pos": len(pos), "n_neg": len(neg),
            "roc_auc": roc_auc(pos, neg, higher_is_positive=False),
            "tpr_at_1pct_fpr": tpr_at_fpr(pos, neg, 0.01, higher_is_positive=False),
            "tpr_at_5pct_fpr": tpr_at_fpr(pos, neg, 0.05, higher_is_positive=False),
            "pos_ttft_ms": quantiles(pos, (50, 95, 99)),
            "neg_ttft_ms": quantiles(neg, (50, 95, 99)),
            "median_gap_ms": float(np.median(neg) - np.median(pos))}


def recovery(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "wilson95": [lo, hi]}
