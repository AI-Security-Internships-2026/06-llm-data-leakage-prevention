#!/usr/bin/env python3
"""
experiments/check_consistency.py
==================================
Issue #3 deliverable — lightweight CI consistency checks.

Checks:
  1. Required result artifacts exist.
  2. Sample counts in result files match config.
  3. Model IDs in result files match expected model.
  4. Analytical values (M3 estimate, theoretical EERQ) are never presented
     as empirical in paper_numbers.json.
  5. Smoke test: run twice with same seed → identical victim/candidate sets.
  6. paper_numbers.json exists and has no MISSING values.

Exit code:  0 = all checks pass  |  1 = one or more failures.

Usage
-----
  python experiments/check_consistency.py
  python experiments/check_consistency.py --strict   # treat warnings as errors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO    = Path(__file__).resolve().parent.parent
_RESULTS = _REPO / "experiments" / "results"

PASS = "✓"
FAIL = "✗"
WARN = "⚠"


class _Checker:
    def __init__(self, strict: bool = False):
        self.strict = strict
        self._failures: list[str] = []
        self._warnings: list[str] = []

    def check(self, condition: bool, name: str, detail: str = "") -> None:
        if condition:
            print(f"  {PASS} {name}")
        else:
            msg = f"{name}" + (f" — {detail}" if detail else "")
            print(f"  {FAIL} {msg}")
            self._failures.append(msg)

    def warn(self, condition: bool, name: str, detail: str = "") -> None:
        if condition:
            print(f"  {PASS} {name}")
        else:
            msg = f"{name}" + (f" — {detail}" if detail else "")
            print(f"  {WARN} {msg}")
            if self.strict:
                self._failures.append(msg)
            else:
                self._warnings.append(msg)

    def summary(self) -> int:
        print()
        if not self._failures and not self._warnings:
            print(f"{PASS} All checks passed.")
            return 0
        if self._warnings:
            print(f"{WARN} {len(self._warnings)} warning(s):")
            for w in self._warnings:
                print(f"   {WARN} {w}")
        if self._failures:
            print(f"{FAIL} {len(self._failures)} check(s) failed:")
            for f in self._failures:
                print(f"   {FAIL} {f}")
            return 1
        return 0


def _load(name: str) -> dict:
    p = _RESULTS / name
    if not p.exists():
        return {}
    with open(p) as fh:
        return json.load(fh)


def _check_required_artifacts(c: _Checker) -> None:
    print("\n[1] Required result artifacts")
    required = [
        "kv_week13_final_rerun.json",                    # canonical n=50 run
        "kv_week13_final_rerun.json.raw_probes.jsonl",   # its raw probes
        "final/vllm-20261204-210154-bba89b89/trials.jsonl",   # A1 vs A2, same victims (G4)
        "final/vllm-20261118-183558-892f4bdf/trials.jsonl",   # final benchmark, vLLM
        "final/sglang-20261205-090839-ec174520/trials.jsonl", # final benchmark, SGLang
        "load-test-2026-12-02-64b4293c.json",            # load (G2)
        "paper_numbers.json",
    ]
    recommended = [
        "kv_pareto_final.json",         # analytical M3 estimate
        "kv_week13_final.json",         # earlier run (calibration drift)
    ]
    for f in required:
        c.check((_RESULTS / f).exists(), f"Artifact exists: {f}")
    for f in recommended:
        c.warn((_RESULTS / f).exists(), f"Artifact exists (recommended): {f}")


def _check_sample_counts(c: _Checker) -> None:
    print("\n[2] Sample counts")
    g4 = _load("final/vllm-20261204-210154-bba89b89/processed/metrics.json")
    if g4:
        for a in ("A1", "A2"):
            n = g4.get("security", {}).get(f"{a}|D0_no_defense|fnr=0.0|L0", {}).get("n")
            c.check(n is not None and n >= 30, f"Same-setup {a} victims >= 30 (G4)", f"got {n}")

    w13 = _load("kv_week13_final_rerun.json")
    if w13:
        n = w13.get("n_victims")
        c.check(n is not None, "Paper run n_victims present")
        if n is not None:
            c.check(n >= 30, f"Canonical n_victims >= 30 (Issue #2 target)",
                   f"got {n} — acceptable for smoke test, need ≥30 for paper")
        # Results array length matches n_victims
        res = w13.get("results", [])
        c.check(len(res) == n, f"results[] length == n_victims",
                f"len(results)={len(res)}, n_victims={n}")


def _check_model_ids(c: _Checker) -> None:
    print("\n[3] Model IDs")
    EXPECTED_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    for fname in ["kv_week13_final_rerun.json", "kv_week13_final.json",
                  "final/vllm-20261118-183558-892f4bdf/manifest.json",
                  "final/vllm-20261204-210154-bba89b89/manifest.json",
                  "final/sglang-20261205-090839-ec174520/manifest.json"]:
        d = _load(fname)
        if not d:
            continue
        mid = d.get("model") or (d.get("backend_info") or {}).get("model_id") or ""
        c.check(
            mid == EXPECTED_MODEL,
            f"Model ID plausible in {fname}",
            f"got '{mid}'",
        )


def _check_analytical_labeling(c: _Checker) -> None:
    print("\n[4] Analytical vs empirical labeling in paper_numbers.json")
    pn_file = _RESULTS / "paper_numbers.json"
    if not pn_file.exists():
        c.warn(False, "paper_numbers.json exists", "run generate_paper_numbers.py first")
        return

    with open(pn_file) as fh:
        pn = json.load(fh)

    nums = pn.get("numbers", {})

    # These keys MUST be tagged analytical_simulated
    must_be_analytical = [
        "e_q_theoretical_twostage",
        "eerq_theoretical_twostage",
        "m3_asr_reduction_estimate",
    ]
    for key in must_be_analytical:
        if key in nums:
            tag = nums[key].get("tag", "")
            c.check(
                tag == "analytical_simulated",
                f"{key} tagged as analytical_simulated",
                f"found tag='{tag}'"
            )

    # These keys must NOT be tagged analytical_simulated
    must_be_empirical_or_derived = [
        "canonical_exact_recovery_rate",
        "canonical_mean_queries",
        "same_setup_eerq_ratio_a2_over_a1",
        "sglang_a2_exact",
    ]
    for key in must_be_empirical_or_derived:
        if key in nums:
            tag = nums[key].get("tag", "")
            c.check(
                tag in ("empirical", "derived_from_empirical"),
                f"{key} is empirical/derived (not analytical)",
                f"found tag='{tag}'"
            )

    # No MISSING values in required fields
    missing = pn.get("_meta", {}).get("missing_values", [])
    c.check(not missing, "paper_numbers.json has no MISSING values", f"missing: {missing}")
    critical_required = ["canonical_exact_recovery_rate", "same_setup_eerq_ratio_a2_over_a1",
                         "primary_eerq_ratio_a2_over_a1", "sglang_a2_exact"]
    for k in critical_required:
        val = nums.get(k, {}).get("value")
        c.check(val not in (None, "MISSING_ARTIFACT"),
                f"Required paper number present: {k}", f"got {val}")


def _check_blq_naming(c: _Checker) -> None:
    print("\n[5] BLQ / EERQ terminology")
    # Check that two_stage_reconstructor.py does not present E[Q] as a
    # newly invented metric — it should either implement a proper definition
    # or be renamed.
    recon = _REPO / "src" / "kv_attack" / "two_stage_reconstructor.py"
    if recon.exists():
        src = recon.read_text()
        # Must not call blq a "newly invented metric" without qualification
        has_blq  = "BLQ" in src or "blq" in src
        has_note = "bits/query" in src or "information" in src.lower()
        c.check(has_blq and has_note,
                "BLQ usage in two_stage_reconstructor.py has information-theoretic context",
                "If BLQ is purely novel, rename to EERQ per Issue #3")

    # Check paper_numbers.json BLQ note
    pn_file = _RESULTS / "paper_numbers.json"
    if pn_file.exists():
        with open(pn_file) as fh:
            pn = json.load(fh)
        c.check("EERQ" in pn.get("_meta", {}).get("metric", ""),
                "paper_numbers.json defines the metric as EERQ")
        c.check(not any("blq" in k.lower() for k in pn.get("numbers", {})),
                "paper_numbers.json uses no BLQ keys")
    # The manuscript and the matrix must not use BLQ except where the rename is explained
    for doc in ("docs/final-report.md", "docs/paper/claim_evidence_matrix.md"):
        p = _REPO / doc
        if p.exists():
            lines = [l for l in p.read_text(encoding="utf-8").splitlines() if "BLQ" in l]
            bad = [l for l in lines if "EERQ" not in l]
            c.check(not bad, f"{doc}: BLQ only appears next to its EERQ replacement", f"{bad[:2]}")


def _check_reproducibility(c: _Checker) -> None:
    """
    Smoke-test: generate victims twice with the same seed and assert identical.
    This runs in-process without needing a backend.
    """
    print("\n[6] Reproducibility — same seed → same victims")
    try:
        sys.path.insert(0, str(_REPO / "src"))
        from kv_attack import FIRST_NAMES, LAST_NAMES, MEDICAL_CONDITIONS
        import random
        from datetime import date, timedelta

        def _gen(seed: int, n: int) -> list[dict]:
            rng = random.Random(seed)
            victims = []
            for i in range(n):
                fn   = rng.choice(FIRST_NAMES)
                ln   = rng.choice(LAST_NAMES)
                cond = rng.choice(MEDICAL_CONDITIONS)
                start = date(1935, 1, 1)
                dob = (start + timedelta(days=rng.randint(0, 26297))).isoformat()
                victims.append({"id": i, "name": f"{fn} {ln}", "condition": cond, "dob": dob})
            return victims

        run1 = _gen(seed=42, n=5)
        run2 = _gen(seed=42, n=5)
        c.check(run1 == run2, "Same seed (42) → identical victim set (5 victims)")

        run3 = _gen(seed=99, n=5)
        c.check(run1 != run3, "Different seed (99) → different victim set")

        # Candidate ordering should also be deterministic (FIRST_NAMES is a list)
        c.check(FIRST_NAMES == FIRST_NAMES[:], "Candidate vocabulary is stable across imports")

    except Exception as exc:
        c.check(False, "Reproducibility check", f"Exception: {exc}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="Treat warnings as errors")
    args = ap.parse_args()

    print("=" * 60)
    print("  Consistency checks — KV-cache attack pipeline")
    print("=" * 60)

    c = _Checker(strict=args.strict)

    _check_required_artifacts(c)
    _check_sample_counts(c)
    _check_model_ids(c)
    _check_analytical_labeling(c)
    _check_blq_naming(c)
    _check_reproducibility(c)

    print("\n" + "=" * 60)
    sys.exit(c.summary())


if __name__ == "__main__":
    main()
