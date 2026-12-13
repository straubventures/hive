"""Commons computers are split by vote share, with a cap once there are several models."""
import sys, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
from hive_core.recipes import commons_shares, soft_cap, COMMONS_SOFT_START, COMMONS_CEILING


def test_single_model_gets_everything():
    assert commons_shares({"a": 0}) == {"a": 1.0}
    assert commons_shares({"a": 7}) == {"a": 1.0}


def test_proportional_below_threshold():
    s = commons_shares({"a": 3, "b": 1})
    assert abs(s["a"] - 0.75) < 1e-9 and abs(s["b"] - 0.25) < 1e-9


def test_no_votes_splits_evenly():
    s = commons_shares({k: 0 for k in "abcde"})
    assert all(abs(v - 0.2) < 1e-9 for v in s.values())


def test_soft_cap_curve():
    assert soft_cap(0.2) == 0.2
    assert soft_cap(0.3) < 0.3 and soft_cap(0.3) > 0.29  # gentle just past the start
    vals = [soft_cap(p / 100) for p in range(25, 101)]
    assert all(b > a for a, b in zip(vals, vals[1:]))  # always rises with more votes
    assert vals[-1] < COMMONS_CEILING  # but never reaches the ceiling


def test_close_race_is_untouched():
    votes = {"big": 20} | {f"m{i}": (2 if i % 2 else 3) for i in range(29)}
    s = commons_shares(votes)
    assert abs(sum(s.values()) - 1) < 1e-9
    assert abs(s["big"] - 20 / sum(votes.values())) < 1e-9  # 22%: under the soft start


def test_runaway_leader_grows_but_slower():
    a = commons_shares({"a": 30, "b": 1, "c": 1, "d": 1})
    b = commons_shares({"a": 300, "b": 1, "c": 1, "d": 1})
    assert COMMONS_SOFT_START < a["a"] < b["a"] < COMMONS_CEILING
    assert abs(sum(b.values()) - 1) < 1e-9 and min(b.values()) > 0.1  # others keep a real part


def test_few_models_follow_votes_exactly():
    s = commons_shares({"a": 9, "b": 1})
    assert abs(s["a"] - 0.9) < 1e-9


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


def test_funded_projects_go_first_then_votes():
    import hive_core.recipes as R
    from app.coordinator import Coordinator
    recipe = {"arch": "mlp", "config": {}, "train": {"updates_per_round": 10_000}}
    jobs = {"paid": {"id": "paid", "status": "running", "kind": "member", "round": 0, "votes": 0, "escrow": 3, "recipe": recipe},
            "gift": {"id": "gift", "status": "running", "kind": "commons", "round": 0, "votes": 0, "funding": 1, "recipe": recipe},
            "loved": {"id": "loved", "status": "running", "kind": "member", "round": 0, "votes": 9, "recipe": recipe},
            "quiet": {"id": "quiet", "status": "running", "kind": "commons", "round": 0, "votes": 1, "recipe": recipe}}

    class S:
        def all(self, col): return list(jobs.values()) if col == "jobs" else []
        def get(self, col, k): return jobs.get(k)

    co = Coordinator.__new__(Coordinator); co.s = S()
    states = {k: types.SimpleNamespace(leases={}, count=0) for k in jobs}
    co.st = lambda jid: states[jid]
    mem = R.memory_mb; R.memory_mb = lambda r: 1
    try:
        got = []
        for n in range(8):
            j = co.pick_job(10_000); got.append(j["id"])
            states[j["id"]].leases[f"t{n}"] = {"round": 0, "expires": time.time() + 600}
        assert set(got) == {"paid", "gift"}  # while credits last, funded projects take every computer
        assert got.count("paid") == 6 and got.count("gift") == 2  # split by credits left (3:1)
        jobs["paid"]["escrow"] = 0; jobs["gift"]["funding"] = 0
        for st in states.values(): st.leases.clear()
        got = []
        for n in range(40):
            j = co.pick_job(10_000); got.append(j["id"])
            states[j["id"]].leases[f"u{n}"] = {"round": 0, "expires": time.time() + 600}
        # out of credits, all four share by votes (soft cap: 4 projects)
        assert got.count("loved") > got.count("quiet") > got.count("paid")
    finally:
        R.memory_mb = mem


def test_spend_uses_donations_first():
    from hive_core.recipes import spend, credits_left
    j = {"escrow": 5, "funding": 2}
    spend(j, 4)  # 4 credits of work cost 5 at 1.25 each
    assert j["funding"] == 0 and j["escrow"] == 2 and credits_left(j) == 2


def test_lone_computer_alternates_between_equal_projects():
    """One computer doing pieces one after another (never two live leases) must still
    reach every equal-share project, not only the first one in the list."""
    import hive_core.recipes as R
    from app.coordinator import Coordinator
    recipe = {"arch": "mlp", "config": {}, "train": {"updates_per_round": 2}}
    jobs = {k: {"id": k, "status": "running", "kind": "commons", "round": 0, "votes": 0, "recipe": recipe} for k in ("a", "b")}

    class S:
        def all(self, col): return list(jobs.values()) if col == "jobs" else []
        def get(self, col, k): return jobs.get(k)

    co = Coordinator.__new__(Coordinator); co.s = S()
    states = {k: types.SimpleNamespace(leases={}, count=0, last_lease=0.0) for k in jobs}
    co.st = lambda jid: states[jid]
    mem = R.memory_mb; R.memory_mb = lambda r: 1
    try:
        got = []
        for n in range(6):
            j = co.pick_job(10_000); got.append(j["id"])
            states[j["id"]].last_lease = n + 1.0  # leased, then finished before the next ask
    finally:
        R.memory_mb = mem
    assert got.count("a") == 3 and got.count("b") == 3
