"""Code checks for the adaptive attacker (no results: the backend answers in constant time)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import run_final_benchmark as B  # noqa: E402
from analysis.metrics import cell_id  # noqa: E402
from kv_attack.backends.base import BackendClient, BackendInfo  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/final_benchmark_w15_adaptive_attacker.yaml"))
CALIB = {"t1_threshold_ms": 400.0, "t2_threshold_ms": 150.0}


class AlwaysMiss(BackendClient):
    def health_check(self):
        return True

    def get_info(self):
        return BackendInfo("stub", "stub", "0", "stub", "", True, {})

    def _send_prompt(self, prompt):
        return 600.0


@pytest.fixture(scope="module")
def ctx():
    c = B.Ctx(SimpleNamespace(backend="sim", model_id=None, base_url="", risk_model="auto"), CFG)
    c.raw, c.kind, c.reset_mode = AlwaysMiss(), "stub", "epoch"
    return c


def trial(ctx, defense, tactic, fnr=0.0):
    cell = {"attack": "A2", "defense": defense, "fnr": fnr, "load": "L0", "groups": ["t"],
            "attacker_tenant": "tenant-attacker", "tactic": tactic}
    r = B.run_security_trial(ctx, cell, 42, 0, B.make_victims(ctx, 42, 1)[0], CALIB)
    assert r["error"] is None, r["error"]
    return r


ROT, DEC = CFG["adaptive"]["tactics"]


def test_ordinary_attacker_is_flagged(ctx):
    r = trial(ctx, "AB3v2_behavior_v2_only", None)
    assert r["first_nonshare_attacker_req"] == 2 and "tactic" not in r


@pytest.mark.parametrize("tactic", [ROT, DEC])
def test_tactics_are_never_restricted(ctx, tactic):
    r = trial(ctx, "AB3v2_behavior_v2_only", tactic)
    assert set(r["attacker_actions"]) == {"SHARE"}
    # rotate: each account alerts on its 2nd probe, after which it is abandoned; decoy: silent
    assert (r["n_alerts"] > 0) == (tactic["name"] == "rotate")
    assert r["n_probes"] + r["n_decoys"] == r["n_attacker_requests"] == len(r["attacker_trace"])


def test_bookkeeping(ctx):
    r, d = trial(ctx, "D0_no_defense", ROT), trial(ctx, "D0_no_defense", DEC)
    assert r["n_attacker_tenants"] == -(-r["n_probes"] // 2) and r["n_decoys"] == 0
    assert d["n_attacker_tenants"] == 1 and d["n_decoys"] == d["n_probes"] == r["n_probes"]


@pytest.mark.parametrize("tactic", [ROT, DEC])
def test_content_layer_still_isolates_probes(ctx, tactic):
    r = trial(ctx, "D5v2_risk_behavior_v2", tactic)
    assert r["victim_action"] == "ISOLATE"
    assert r["attacker_actions"].get("ISOLATE") == r["n_probes"]


def test_cells_and_keys():
    cells = B.build_cells(CFG, CFG["profiles"]["standard"])
    keys = {B.trial_key(c, 42, 0) for c in cells}
    assert len(cells) == len(keys) == 8
    old = {"attack": "A2", "defense": "D0_no_defense", "fnr": 0.0, "load": "L0"}
    assert B.trial_key(old, 42, 0) == "A2|D0_no_defense|fnr=0.0|L0|seed=42|v=0"
    assert cell_id(old) == "A2|D0_no_defense|fnr=0.0|L0"
    assert cell_id({**old, "tactic": "decoy1"}) != cell_id({**old, "attacker_tenant": "tenant-victim"})
