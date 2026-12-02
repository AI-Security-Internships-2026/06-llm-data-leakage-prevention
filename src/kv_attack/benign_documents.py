"""
kv_attack.benign_documents
==========================
PII-free shared documents for the benign performance workload of the final
benchmark (Issue #10 perf phase; utility measurements for Issues #7 and #9).

Fix 2026-12-02
--------------
The original perf workload built each shared "document" from synthetic tokens
(``w57853 w5643 ...``).  spaCy NER inside Presidio tags many such tokens as
LOCATION (12-22 per prompt, verified), and ``detector._compute_risk`` maps
>=3 high-score entities to HIGH, so every benign request was isolated under
D3/D4/D5.  The utility columns of run vllm-20261118-183558-892f4bdf therefore
measured a workload artifact, not the defenses.

Documents are now assembled from the project's own non-sensitive workload texts
(``sensitivity_workload._NON_SENSITIVE`` and ``defense_workload._NON_SENSITIVE_TEMPLATES``).
Texts in which the content detector finds any entity (three mention a real place
and are tagged LOCATION) are excluded by ``clean_pool()``, so a document carries no
PII by construction; only the per-request sensitive questions carry PII.
``check_documents()`` re-verifies this at run time with the configured detector.
"""
from __future__ import annotations

import random
from typing import Callable

# Texts excluded after checking them with the content detector on 2026-12-02:
#  - three mention a real place and are tagged LOCATION;
#  - the Fibonacci text ends in "up to N." which spaCy tags as a PERSON initial
#    whenever another sentence follows it (16 false PERSON hits in 8 documents).
_EXCLUDED = {
    "What is the capital city of Argentina, and what is it known for?",
    "Describe the water cycle and its importance for Earth's ecosystem.",
    "Write a brief introduction to the history of the Roman Empire.",
    "Write a Python function that computes the Fibonacci sequence up to N.",
}


def clean_pool() -> list[str]:
    from kv_attack.defense_workload import _NON_SENSITIVE_TEMPLATES
    from kv_attack.sensitivity_workload import _NON_SENSITIVE
    pool = list(dict.fromkeys(list(_NON_SENSITIVE) + list(_NON_SENSITIVE_TEMPLATES)))
    return [t for t in pool if t not in _EXCLUDED]


def build_documents(n_documents: int, n_words: int, seed: int) -> list[str]:
    """``n_documents`` distinct documents of at least ``n_words`` words each,
    deterministic in ``seed``."""
    pool = clean_pool()
    docs = []
    for d in range(n_documents):
        rng = random.Random(f"benign-doc-{seed}-{d}")
        parts, words = [], 0
        while words < n_words:
            t = rng.choice(pool)
            parts.append(t)
            words += len(t.split())
        docs.append(f"Shared knowledge-base document {d}. " + " ".join(parts))
    return docs


def check_documents(docs: list[str], risk_fn: Callable) -> list[str]:
    """Return a list of problems: any document the detector does not score LOW."""
    bad = []
    for i, doc in enumerate(docs):
        sig = risk_fn(doc)
        if sig.risk_level != "LOW" or sig.pii_flag:
            bad.append(f"document {i}: risk={sig.risk_level} entities={sig.entity_types}")
    return bad
