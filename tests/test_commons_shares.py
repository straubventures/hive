"""Commons computers are split by vote share, with a cap once there are several models."""
import sys, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
from hive_core.recipes import commons_shares, COMMONS_MAX_SHARE


def test_single_model_gets_everything():
    assert commons_shares({"a": 0}) == {"a": 1.0}
    assert commons_shares({"a": 7}) == {"a": 1.0}


def test_proportional_below_threshold():
    s = commons_shares({"a": 3, "b": 1})
    assert abs(s["a"] - 0.75) < 1e-9 and abs(s["b"] - 0.25) < 1e-9


def test_no_votes_splits_evenly():
    s = commons_shares({k: 0 for k in "abcde"})
    assert all(abs(v - 0.2) < 1e-9 for v in s.values())


def test_cap_with_many_models():
    votes = {"big": 20} | {f"m{i}": (2 if i % 2 else 3) for i in range(29)}
    s = commons_shares(votes)
    assert abs(sum(s.values()) - 1) < 1e-9
    assert s["big"] <= COMMONS_MAX_SHARE + 1e-9
    assert s["big"] > 5 * s["m0"]  # still gets its fair, larger slice


def test_cap_redistributes_by_votes():
    s = commons_shares({"a": 100, "b": 4, "c": 2, "d": 1, "e": 1})
    assert abs(s["a"] - COMMONS_MAX_SHARE) < 1e-9
    assert abs(sum(s.values()) - 1) < 1e-9
    assert s["b"] == COMMONS_MAX_SHARE and s["c"] > s["d"] == s["e"]


def test_pick_job_hands_out_computers_by_share():
    from app.coordinator import Coordinator
    recipe = {"arch": "mlp", "config": {"d_in": 4, "hidden": 4, "d_out": 2, "depth": 1},
              "train": {"updates_per_round": 10_000, "batch_size": 8, "local_steps": 1}}
    votes = {"big": 20} | {f"m{i}": (2 if i % 2 else 3) for i in range(29)}
    jobs = {k: {"id": k, "status": "running", "kind": "commons", "round": 0, "votes": v, "recipe": recipe}
            for k, v in votes.items()}

    class S:
        def all(self, col): return list(jobs.values()) if col == "jobs" else []
        def get(self, col, k): return jobs.get(k)

    co = Coordinator.__new__(Coordinator)
    co.s = S()
    states = {k: types.SimpleNamespace(leases={}, count=0) for k in jobs}
    co.st = lambda jid: states[jid]
    import hive_core.recipes as R
    R_mem = R.memory_mb; R.memory_mb = lambda r: 1
    try:
        for n in range(300):
            j = co.pick_job(10_000)
            states[j["id"]].leases[f"t{n}"] = {"round": 0, "expires": time.time() + 600}
    finally:
        R.memory_mb = R_mem
    shares = commons_shares(votes)
    for k in jobs:
        got = len(states[k].leases) / 300
        assert abs(got - shares[k]) < 0.01, (k, got, shares[k])
