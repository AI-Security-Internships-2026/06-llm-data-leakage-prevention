#!/usr/bin/env python3
"""
experiments/diagnose_presidio_determinism.py
===============================================
Issue #9 diagnostic — isolates why PresidioGate.is_pii() gives different
results across runs on identical text (confirmed: 7/25 MEDICAL cases in
natural-error-realistic-2026-10-14-*.json flip between runs, all of them
cases where detection depends purely on spaCy NER, not the keyword regex
fast-path).

spaCy's pretrained pipelines have no dropout/randomness at inference time,
so identical input + identical model should be bit-exact *in principle* --
but multi-threaded BLAS (OpenBLAS/MKL) can produce non-bit-exact floating
point results across runs due to non-deterministic reduction order in
matrix multiplications, which can occasionally flip a near-boundary NER
decision. This script checks that hypothesis directly:

  1. Within a single process, same engine instance: call is_pii() on each
     flipped case N times. If this ever disagrees with itself, the issue is
     NOT about model loading / process startup -- it's live inference
     non-determinism (consistent with the BLAS-threading hypothesis).
  2. Prints BLAS thread-count env vars and spaCy build info, so we know
     what's actually set.
  3. Re-runs the same check with BLAS forced to 1 thread
     (OMP_NUM_THREADS / OPENBLAS_NUM_THREADS / MKL_NUM_THREADS = 1) via a
     subprocess, to see whether single-threading eliminates the flip.

Usage
-----
  python experiments/diagnose_presidio_determinism.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

# The exact 7 cases that flipped between the two committed runs.
FLIPPED_CASES = [
    "Hx significant for GERD, started on omeprazole 20mg daily.",
    "Diagnosed with vertigo, likely BPPV, Epley maneuver performed.",
    "RA flare, MTX increased to 20mg weekly.",
    "Patient Mary Johnson presents with endometriosis, chronic pelvic pain.",
    "James Williams diagnosed with psoriasis plaques on elbows.",
    "Linda Martinez, known GERD, started on omeprazole.",
    "Charles Lee has fibromyalgia with widespread pain.",
]

N_REPEATS = 50


def _env_report():
    keys = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]
    print("BLAS/thread env vars (unset = library default, usually all cores):")
    for k in keys:
        print(f"  {k} = {os.environ.get(k, '<unset>')}")
    try:
        import spacy
        print(f"\nspaCy version: {spacy.__version__}")
        nlp = spacy.load("en_core_web_lg")
        print(f"en_core_web_lg meta version: {nlp.meta.get('version')}")
    except Exception as e:
        print(f"(could not load spacy directly: {e})")


def _within_process_check():
    from kv_attack.pareto_runner import PresidioGate
    gate = PresidioGate()
    print(f"\n=== Within-process repeatability: same gate instance, "
          f"{N_REPEATS} calls per case ===")
    any_flip = False
    for text in FLIPPED_CASES:
        results = [bool(gate.is_pii(text)) for _ in range(N_REPEATS)]
        n_true = sum(results)
        stable = (n_true == 0 or n_true == N_REPEATS)
        flag = "STABLE" if stable else "FLIPS WITHIN ONE PROCESS"
        if not stable:
            any_flip = True
        print(f"  [{flag}] {n_true}/{N_REPEATS} True :: {text[:60]}")
    return any_flip


def _cross_process_check(thread_override: str | None):
    """Run a tiny child process N times (fresh process each time, like the
    real natural-error-realistic.py runs were), optionally forcing
    single-threaded BLAS, and report how many distinct result-vectors we see
    across fresh process launches."""
    env = os.environ.copy()
    if thread_override is not None:
        for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
            env[k] = thread_override

    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from kv_attack.pareto_runner import PresidioGate\n"
        "gate = PresidioGate()\n"
        "cases = %r\n"
        "print(','.join('1' if gate.is_pii(t) else '0' for t in cases))\n"
    ) % (str(_REPO / "src"), FLIPPED_CASES)

    vectors = set()
    label = f"OMP/OPENBLAS/MKL_NUM_THREADS={thread_override}" if thread_override else "default env"
    print(f"\n=== Cross-process repeatability ({label}), 8 fresh process launches ===")
    for i in range(8):
        out = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=120)
        vec = out.stdout.strip()
        if not vec:
            print(f"  run {i}: ERROR: {out.stderr[-500:]}")
            continue
        vectors.add(vec)
        print(f"  run {i}: {vec}")
    print(f"  -> {len(vectors)} distinct result-vector(s) across 8 fresh processes "
          f"({'STABLE' if len(vectors) == 1 else 'VARIES ACROSS PROCESSES'})")
    return vectors


def main() -> int:
    _env_report()
    within_flips = _within_process_check()
    default_vectors = _cross_process_check(thread_override=None)
    single_thread_vectors = _cross_process_check(thread_override="1")

    print("\n" + "=" * 72)
    print("DIAGNOSIS")
    print("=" * 72)
    if within_flips:
        print("Flips WITHIN a single process/instance -> not a model-loading or "
              "process-startup issue. Points to live inference non-determinism "
              "(e.g. BLAS thread-count reduction-order effects on a near-boundary "
              "NER score), or genuine statefulness inside AnalyzerEngine/spaCy "
              "between calls.")
    elif len(default_vectors) > 1 and len(single_thread_vectors) == 1:
        print("Stable within a process, stable with single-threaded BLAS, but "
              "VARIES across fresh default-env processes -> confirms the "
              "BLAS-threading hypothesis. Fix: pin OMP_NUM_THREADS=1 / "
              "OPENBLAS_NUM_THREADS=1 / MKL_NUM_THREADS=1 before running "
              "run_natural_error_realistic.py (and ideally everywhere Presidio "
              "runs in this project), then rerun to get one trustworthy FNR "
              "number instead of two disagreeing ones.")
    elif len(default_vectors) > 1 and len(single_thread_vectors) > 1:
        print("Still varies even with single-threaded BLAS -> NOT a BLAS-threading "
              "issue. Likely cause is elsewhere (e.g. spaCy/Presidio version "
              "mismatch between environments, a non-pinned transformer component, "
              "or something stateful in AnalyzerEngine() construction). Needs "
              "further investigation before the FNR number can be trusted -- "
              "do not cite either committed number yet.")
    else:
        print("No non-determinism reproduced here. If the two committed result "
              "files still disagree, the difference may have been environment- "
              "specific (different machine/library versions between the two "
              "original runs) rather than inherent to this environment -- worth "
              "checking whether both original runs used the exact same "
              "requirements.txt-pinned versions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())