"""
kv_attack.adaptive_attacker
===========================
Week-15 -- an attacker who knows how the behaviour detector works.

The A2 attack itself is unchanged.  Only the way its probes reach the server changes:

rotate  Send each probe from one of many tenant accounts, `probes_per_tenant` probes per
        account, then move to a fresh account.  The detector keeps its history per tenant
        and decides on request t from the state after request t-1, so it needs two similar
        requests from one tenant before it can restrict the third.  With 2 probes per
        account no account ever sends that third request.  The second probe still raises an
        alert, but on an account the attacker has already left: the attack is visible in the
        log (n_alerts), not stopped.  With 1 probe per account there would be no alert at all.

decoy   Stay in one tenant, but send `decoys_per_probe` ordinary questions before every
        probe.  Detector v2 compares CONSECUTIVE requests, so two probes are never compared
        with each other.  Decoys come from the PII-free question pool of the benign workload.

Both tactics use only what an ordinary tenant can do.  They do not touch content detection.
The victim's own traffic (VictimReseedPrompt) is routed as the victim, as in every other run.
"""
from __future__ import annotations

import random

from kv_attack.defended_serving import DefendedServer, TenantClient, VictimReseedPrompt

TACTICS = ("rotate", "decoy")


class AdaptiveAttackerClient(TenantClient):
    def __init__(self, server: DefendedServer, tenant: str, tactic: dict,
                 system_prefix: str = "", seed: int = 0):
        super().__init__(server, tenant, "attacker")
        self.kind = tactic["name"]
        if self.kind not in TACTICS:
            raise ValueError(f"unknown tactic {self.kind}")
        self.per_tenant = int(tactic.get("probes_per_tenant", 2))
        self.n_decoys = int(tactic.get("decoys_per_probe", 1))
        if self.per_tenant < 1 or self.n_decoys < 1:
            raise ValueError("probes_per_tenant and decoys_per_probe must be >= 1")
        self.base_tenant, self.system_prefix = tenant, system_prefix
        self._rng = random.Random(seed)
        self._pool = None
        self.probes_sent = self.decoys_sent = 0
        self.tenants_used: set[str] = set()

    def _decoy(self) -> str:
        if self._pool is None:
            from kv_attack.benign_documents import clean_pool
            self._pool = clean_pool()
        return f"{self.system_prefix} {self._rng.choice(self._pool)}"

    def _send_prompt(self, prompt: str) -> float:
        if isinstance(prompt, VictimReseedPrompt):
            return super()._send_prompt(prompt)
        if self.kind == "rotate":
            self.tenant = f"{self.base_tenant}-{self.probes_sent // self.per_tenant}"
        else:
            for _ in range(self.n_decoys):
                self.server.handle(self.tenant, self.role, self._decoy())
                self.decoys_sent += 1
        self.tenants_used.add(self.tenant)
        self.probes_sent += 1
        return super()._send_prompt(prompt)


def tactic_label(tactic: dict | None) -> str:
    """Short id used in trial keys and cell ids ('' = the ordinary attacker)."""
    if not tactic:
        return ""
    if tactic["name"] == "rotate":
        return f"rotate{int(tactic.get('probes_per_tenant', 2))}"
    return f"{tactic['name']}{int(tactic.get('decoys_per_probe', 1))}"
