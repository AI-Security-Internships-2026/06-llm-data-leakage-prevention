"""
kv_attack.probe_detector_v2
===========================
Week-15 — behaviour detector v2.

Why v2 exists
-------------
The v1 detector (probe_detector.ProbeDetector) flags 95-98% of benign requests
in the benchmark (issue8_benign_fp_diagnosis.json).  The diagnosis is NOT noise:
benign tenants share one system prompt, so

    repeated_prefix  ~ 0.98   (same system prompt in consecutive requests)
    high_frequency   ~ 0.65   (11 req/min > 5 req/min baseline)
    substitution     ~ 0.01   (benign users do NOT enumerate one slot)
    miss_streak      ~ 0.00

With v1 weights (0.35, 0.20, 0.30, 0.15) the prefix + frequency terms alone give
0.35*0.98 + 0.20*0.65 = 0.47 > WARN (0.40), so benign traffic is flagged even
though its substitution feature — the ACTUAL attack signature — is ~0.

v2 design (one idea, applied consistently)
------------------------------------------
The attack is not "repeated prefixes" and not "high rate"; benign reuse has both.
The attack is *candidate enumeration*: consecutive probes that are near-identical
AND differ in exactly one small slot, over and over.  v2 therefore replaces the
two separable features (prefix, substitution) with ONE conjunction feature:

    enumeration = fraction of consecutive probe pairs that are BOTH
                  near-identical prefix (word overlap >= PREFIX_OVERLAP_THRESH)
                  AND single-slot substitution
                  (1 <= distinct words changed <= SUBSTITUTION_MAX_DISTINCT)

Benign traffic has high prefix overlap but is NOT single-slot substitution
(different user questions change many distinct words), so enumeration ~ 0.
The attacker is near 1.0.

Structural invariant (NOT a tuned value)
----------------------------------------
Weights and thresholds are chosen so that the two features benign traffic DOES
score on (frequency, miss streak) can never, by themselves, raise a flag:

    W_FREQ + W_MISS = 0.20 + 0.10 = 0.30  <  THRESHOLD_MED = 0.40

So enumeration > 0 is a NECESSARY condition for any WARN or ALERT.  This is a
property of the weights, provable without any data: a tenant whose enumeration
is 0 cannot be flagged no matter how fast it runs or how many misses it sees.
Applied to the committed benign features (enumeration <= substitution ~ 0.01):

    benign score <= W_ENUM*0.01 + W_FREQ*1 + W_MISS*0
                  = 0.70*0.01 + 0.20 = 0.207  <  0.40

so v2 cannot flag the benchmark's benign traffic a priori.  The attacker keeps
enumeration ~ 1 and long miss streaks, so it still alerts.  Both sides are then
confirmed by a live benchmark cell (D5v2 / AB3v2), not assumed here.

Weights/thresholds are constructor parameters so a tuning workload can refit
them BEFORE a test run; the defaults below are the structural ones and were not
fitted to any benchmark result.
"""
from __future__ import annotations

from typing import List, Optional

from kv_attack.probe_detector import (
    ProbeDetector, ProbeRecord, SuspicionLevel,
    PREFIX_OVERLAP_THRESH, SUBSTITUTION_MAX_DISTINCT,
    FREQUENCY_BASELINE_RPM, FREQUENCY_SPIKE_MULT, MISS_STREAK_ALERT,
    HISTORY_WINDOW, _word_overlap, _distinct_words_changed,
)

# ── v2 weights / thresholds (structural; see module docstring) ────────────────
W_ENUM = 0.70
W_FREQ = 0.20
W_MISS = 0.10
assert W_FREQ + W_MISS < 0.40, "invariant broken: non-enumeration features could flag alone"

V2_THRESHOLD_MED  = 0.40   # WARN
V2_THRESHOLD_HIGH = 0.60   # ALERT


class ProbeDetectorV2(ProbeDetector):
    """Behaviour detector v2.  Reuses v1's observe()/cooldown/audit machinery but
    replaces the feature set and scoring: one conjunction feature `enumeration`
    plus frequency and miss streak, with weights that make enumeration necessary
    for a flag.  Drop-in for ProbeDetector (same observe() signature)."""

    def __init__(self, client_id: str = "client",
                 threshold_med: float = V2_THRESHOLD_MED,
                 threshold_high: float = V2_THRESHOLD_HIGH,
                 cooldown_probes: int = 10,
                 w_enum: float = W_ENUM, w_freq: float = W_FREQ, w_miss: float = W_MISS):
        super().__init__(client_id, threshold_med, threshold_high, cooldown_probes)
        self.w_enum, self.w_freq, self.w_miss = w_enum, w_freq, w_miss

    # ── features ───────────────────────────────────────────────────────────────
    def _compute_features(self) -> dict:
        recent = self._history[-HISTORY_WINDOW:]
        return {
            "enumeration":    self._feature_enumeration(recent),
            "high_frequency": self._feature_frequency(recent),
            "miss_streak":    self._feature_miss_streak(recent),
        }

    def _feature_enumeration(self, recent: List[ProbeRecord]) -> float:
        """Fraction of consecutive pairs that are BOTH near-identical prefix and
        single-slot substitution — the candidate-enumeration signature."""
        if len(recent) < 2:
            return 0.0
        pairs = list(zip(recent, recent[1:]))
        flagged = 0
        for a, b in pairs:
            overlap = _word_overlap(a.prompt, b.prompt)
            dist = _distinct_words_changed(a.prompt, b.prompt)
            if overlap >= PREFIX_OVERLAP_THRESH and 1 <= dist <= SUBSTITUTION_MAX_DISTINCT:
                flagged += 1
        return flagged / len(pairs)

    # frequency + miss_streak reuse v1's implementations unchanged.

    def _combine(self, features: dict) -> float:
        score = (self.w_enum * features["enumeration"]
                 + self.w_freq * features["high_frequency"]
                 + self.w_miss * features["miss_streak"])
        return min(max(score, 0.0), 1.0)

    def _build_reasons(self, features, score, level) -> List[str]:
        reasons: List[str] = []
        if features.get("enumeration", 0.0) >= 0.3:
            reasons.append(f"enumeration={features['enumeration']:.0%}: consecutive probes "
                           f"near-identical AND single-slot substitution")
        if features.get("high_frequency", 0.0) >= 0.3:
            reasons.append(f"high_frequency={features['high_frequency']:.2f}: rate above baseline "
                           f"(cannot flag alone: w_freq+w_miss < WARN)")
        if features.get("miss_streak", 0.0) >= 0.5:
            reasons.append(f"miss_streak={features['miss_streak']:.2f}: long consecutive miss run")
        if not reasons:
            reasons.append(f"suspicion={score:.3f}: enumeration absent — behaviour normal")
        return reasons
