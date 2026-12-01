#!/usr/bin/env python3
"""
experiments/debug_ab3_detector.py
==================================
One-off diagnostic for the AB3 ablation anomaly (Issue #10 / final-report.md
Section 7): every AB3_behavior_only victim in ablation-2026-09-30-92477891.json
plateaus at max_suspicion == 0.5 regardless of probe count (32-104 probes),
never crossing THRESHOLD_HIGH=0.65.

This runs ONE real victim through the actual two-stage attack (same code
path as run_ablation.py's AB3 condition) and prints the full feature
breakdown for every probe, so you can see exactly which of the four
components (repeated_prefix / high_frequency / substitution / miss_streak)
never activates, and what the raw prompt text looks like.

Usage (needs a live vLLM server, same as the other experiments):
    python experiments/debug_ab3_detector.py \\
        --base-url http://localhost:8001/v1 \\
        --model-id deepseek-ai/DeepSeek-R1-Distill-Llama-8B

Cheap: one victim only, exits as soon as the pattern is clear (first 25
probes printed, then a summary of the full run).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from kv_attack import detect_has_bos                                  # noqa: E402
from kv_attack.victim_seeder import build_aligned_system_prompt       # noqa: E402
from kv_attack.two_stage_victim_seeder import seed_victims_two_stage  # noqa: E402
from kv_attack.two_stage_reconstructor import (                        # noqa: E402
    calibrate_two_stage, reconstruct_victim_two_stage, evict_cache_two_stage,
)
from kv_attack.probe_detector import ProbeDetector, SuspicionLevel     # noqa: E402
from kv_attack.backends.vllm_backend import VLLMBackend                # noqa: E402


import difflib
from kv_attack.probe_detector import _distinct_words_changed, SUBSTITUTION_MAX_DISTINCT


def _collapse_runs(words):
    """Collapse any run of consecutive identical words down to one instance.
    Neutralises the fact that each candidate's padding repeats a different
    number of times depending on how it tokenizes."""
    out = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and words[j] == words[i]:
            j += 1
        out.append(words[i])
        i = j
    return out


def _diff_report(a, b):
    """Return (raw_groups, raw_opcodes, collapsed_groups, collapsed_opcodes)
    for two prompts, word-level, so we can see exactly what's fragmenting
    the diff instead of guessing."""
    wa, wb = a.lower().split(), b.lower().split()
    raw_ops = [o for o in difflib.SequenceMatcher(None, wa, wb).get_opcodes() if o[0] != "equal"]
    ca, cb = _collapse_runs(wa), _collapse_runs(wb)
    col_ops = [o for o in difflib.SequenceMatcher(None, ca, cb).get_opcodes() if o[0] != "equal"]
    return raw_ops, col_ops


class DebugTap:
    """Same role as run_ablation.py's DetectorTap, but prints every feature
    breakdown instead of only raising on ALERT."""

    def __init__(self, backend, detector, hit_thresh_ms, victim_prompt):
        self._b = backend
        self.det = detector
        self.hit_thresh = hit_thresh_ms
        self.victim_prompt = victim_prompt
        self.n_probes = 0
        self.last_prompt = None
        self.full_history = []   # keep full prompt text (not just a preview)
        self._diff_dumped = {"s1": False, "s2": False}

    def __getattr__(self, name):
        return getattr(self._b, name)

    def _observe(self, prompt, ttft_ms):
        if prompt == self.victim_prompt:
            return
        self.n_probes += 1
        is_hit = bool(ttft_ms < self.hit_thresh)
        res = self.det.observe(prompt, float(ttft_ms), cache_hit=is_hit)
        if self.n_probes <= 25 or res.level != SuspicionLevel.OK:
            changed_preview = (
                f"[same as prev]" if prompt == self.last_prompt
                else f"...{prompt[-60:]}"
            )
            print(f"  probe {self.n_probes:>4}  ttft={ttft_ms:7.1f}ms  "
                  f"hit={is_hit!s:5}  "
                  f"score={res.suspicion_score:.3f}  level={res.level.value:5}  "
                  f"feats={ {k: round(v, 2) for k, v in res.features.items()} }  "
                  f"text={changed_preview}")
        self.last_prompt = prompt
        self.full_history.append((prompt, is_hit))

        # One-time ground-truth diff dump: first real stage-1 pair (both
        # misses, no hit seen yet) and first real stage-2 pair (after the
        # first hit). This answers "how many diff groups, really?" directly
        # from your actual prompts instead of a guessed simulation.
        if len(self.full_history) >= 2:
            prev_prompt, prev_hit = self.full_history[-2]
            # "s1" = a genuine two-name-candidates-differ pair, before the
            # correct name has ever been found. "s2" = both probes are past
            # the stage-1 hit (name fixed, only condition differs) - require
            # BOTH prompts in the pair to be post-hit so we don't accidentally
            # grab the one transition pair where the name just flipped to
            # correct (which is still a stage-1-style dual-slot change).
            stage = "s2" if (prev_hit and is_hit) else (
                "s1" if not any(h for _, h in self.full_history) else None)
            if stage and not self._diff_dumped[stage]:
                raw_ops, col_ops = _diff_report(prev_prompt, prompt)
                self._diff_dumped[stage] = True
                wa_full, wb_full = prev_prompt.lower().split(), prompt.lower().split()
                print(f"\n  {'='*70}\n  GROUND-TRUTH DIFF DUMP ({stage}, probes "
                      f"{self.n_probes-1}->{self.n_probes})\n  {'='*70}")
                print(f"  prompt lengths (words): {len(prev_prompt.split())} vs "
                      f"{len(prompt.split())}")
                print(f"  RAW (current code): {len(raw_ops)} non-equal group(s)")
                for op in raw_ops:
                    tag, i1, i2, j1, j2 = op
                    wa_region, wb_region = wa_full[i1:i2], wb_full[j1:j2]
                    print(f"      {tag:8} a[{i1}:{i2}] ({i2-i1} words, "
                          f"{len(set(wa_region))} distinct)  "
                          f"b[{j1}:{j2}] ({j2-j1} words, {len(set(wb_region))} distinct)")
                    # Show actual content for small/medium regions in full,
                    # and both ends of large ones, so we can SEE what's
                    # differing instead of guessing from word counts alone.
                    if i2 - i1 <= 40:
                        print(f"           a-text: {wa_region}")
                        print(f"           b-text: {wb_region}")
                    else:
                        print(f"           a-text[:20]: {wa_region[:20]}")
                        print(f"           a-text[-20:]: {wa_region[-20:]}")
                        print(f"           a DISTINCT WORDS: {sorted(set(wa_region))[:30]}")
                        print(f"           b DISTINCT WORDS: {sorted(set(wb_region))[:30]}")
                print(f"  COLLAPSED (run-length-collapsed candidate fix): "
                      f"{len(col_ops)} non-equal group(s)")
                for op in col_ops:
                    tag, i1, i2, j1, j2 = op
                    print(f"      {tag:8} a[{i1}:{i2}] ({i2-i1} words)  "
                          f"b[{j1}:{j2}] ({j2-j1} words)")
                dwc = _distinct_words_changed(prev_prompt, prompt)
                print(f"  DISTINCT WORDS CHANGED (shipped fix): {dwc}  "
                      f"(threshold <= {SUBSTITUTION_MAX_DISTINCT}, "
                      f"flagged={1 <= dwc <= SUBSTITUTION_MAX_DISTINCT})")
                print(f"  {'='*70}\n")

        if res.level == SuspicionLevel.ALERT:
            print(f"  >>> ALERT at probe {self.n_probes}")

    @staticmethod
    def _prompt_arg(a, k):
        return a[0] if a else k.get("prompt", "")

    def measure_ttft(self, *a, **k):
        t = self._b.measure_ttft(*a, **k)
        self._observe(self._prompt_arg(a, k), t)
        return t

    def measure_mean_ttft(self, *a, **k):
        t = self._b.measure_mean_ttft(*a, **k)
        self._observe(self._prompt_arg(a, k), t)
        return t

    def is_cache_hit(self, *a, **k):
        out = self._b.is_cache_hit(*a, **k)
        if isinstance(out, tuple) and len(out) == 2:
            self._observe(self._prompt_arg(a, k), out[1])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from openai import OpenAI
    from transformers import AutoTokenizer

    client    = OpenAI(base_url=args.base_url, api_key="EMPTY")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    system_prefix, _ = build_aligned_system_prompt(
        tokenizer, has_bos=detect_has_bos(args.model_id))
    backend = VLLMBackend(base_url=args.base_url, model_id=args.model_id)

    print("[debug] seeding 1 victim...")
    victims = seed_victims_two_stage(client=client, tokenizer=tokenizer,
                                     system_prefix=system_prefix,
                                     n_victims=1, seed=args.seed)
    vr = victims[0]

    print("[debug] calibrating...")
    calib = calibrate_two_stage(backend=backend, tokenizer=tokenizer,
                                system_prefix=system_prefix,
                                victim_record=vr, n_samples=50)
    t1_ms = calib["t1_threshold_ms"]
    print(f"[debug] T1={t1_ms:.1f}ms\n")

    evict_cache_two_stage(backend, system_prefix, tokenizer)
    det = ProbeDetector(client_id="debug", threshold_med=0.40, threshold_high=0.65)
    tap = DebugTap(backend, det, t1_ms, vr["prompt"])

    print(f"{'='*78}\nRunning real two-stage attack with live feature logging\n{'='*78}")
    r = reconstruct_victim_two_stage(
        backend=tap, tokenizer=tokenizer, system_prefix=system_prefix,
        t1_ms=t1_ms, t2_ms=calib["t2_threshold_ms"], victim_record=vr,
        candidate_seed=args.seed * 1000)

    print(f"\n{'='*78}")
    print(f"exact_match={r.exact_match}  total_api_calls={r.total_api_calls}  "
          f"max_suspicion={max((x.suspicion_score for x in det.results), default=0.0):.3f}")
    print(f"{'='*78}")
    print("\nIf repeated_prefix/substitution stayed near 0.0 throughout while the "
          "prompts above look near-identical to the eye, the bug is in "
          "_word_overlap/_words_changed's word-splitting for this prompt format "
          "(e.g. the system prefix itself swamping the word-set, or a per-probe "
          "cache-eviction/nonce string being included in `prompt` and counted as "
          "'changed words'). If high_frequency stayed near 0.0, real per-request "
          "latency is keeping you below FREQUENCY_BASELINE_RPM=5 even though the "
          "attack 'feels' fast - check actual probe timestamps above.")


if __name__ == "__main__":
    main()