"""Per-project locks in the coordinator: many threads leasing, submitting (some twice at once),
merging and ticking across several projects must keep the exactly-once rules: never more pieces
out than round_cap, every accepted piece paid once, a duplicate submit accepted at most once,
and no deadlock. Also: "every round is full" is answered without any project's lock."""
import os, random, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
from hive_core import recipes
from app import main, coordinator
from test_trust_fixes import member
from test_round_overlap import _job, _others, _delta


def test_threads_hammering_several_projects_keep_the_exactly_once_rules(monkeypatch):
    co = main.coord
    jobs = [_job(f"locks-{i}", upr=4) for i in range(3)]
    ids = [j["id"] for j in jobs]
    caps = {j["id"]: co.round_cap(j) for j in jobs}
    raw = _delta(jobs[0])  # same small-cnn shape for all three
    pubs = [member()[1] for _ in range(6)]
    credits_before = {p: (main.store.get("workers", p) or {}).get("work_credits", 0) for p in pubs}
    each = recipes.task_credits(jobs[0]["recipe"])

    def fast_check(job, st, rnd, base, delta, norms, steps=None):
        time.sleep(random.random() * 0.003)  # widen the window between claim and record
        return 0.01, 1.0, 0.99
    monkeypatch.setattr(co, "_check", fast_check)

    issued, results, errors, bad_cap = [], [], [], []
    rec = threading.Lock()
    real_lease = co.lease

    def lease(job, pub, **kw):
        t = real_lease(job, pub, **kw)
        if t:
            with rec:
                issued.append((t["job_id"], t["round"], t["task_id"]))
        return t
    monkeypatch.setattr(co, "lease", lease)
    stop = threading.Event()

    def worker(n):
        rnd = random.Random(n)
        pub = pubs[n % len(pubs)]
        try:
            for _ in range(60):
                r = main._hand_out(pub, 8192, set(_others(*ids)), None)
                if not r or not r.get("task"):
                    time.sleep(0.002)
                    continue
                import json
                t = json.loads(r["task"])
                assert t["job_id"] in ids
                if rnd.random() < 0.1:
                    continue  # this computer went away; its lease just stays out
                if rnd.random() < 0.3:  # the same upload sent twice at once (a retry racing the first)
                    out = [None, None]
                    ths = [threading.Thread(target=lambda k=k: out.__setitem__(k, co.submit(t["task_id"], pub, raw, {})))
                           for k in range(2)]
                    [x.start() for x in ths]; [x.join() for x in ths]
                    with rec:
                        results.extend((t["task_id"], pub, o) for o in out)
                else:
                    o = co.submit(t["task_id"], pub, raw, {})
                    with rec:
                        results.append((t["task_id"], pub, o))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(repr(e))

    def watcher():  # the cap holds at every moment, checked under each project's lock in turn
        while not stop.is_set():
            for j in jobs:
                with co.job_lock(j["id"]):
                    st = co.st(j["id"])
                    n = co.done_or_checking(st) + co.live_leases(st, j, time.time())
                    if n > caps[j["id"]]:
                        bad_cap.append((j["id"], j["round"], n))
            time.sleep(0.001)

    def ticker():
        while not stop.is_set():
            co.tick(); time.sleep(0.01)

    side = [threading.Thread(target=watcher), threading.Thread(target=ticker)]
    workers = [threading.Thread(target=worker, args=(n,)) for n in range(16)]
    [t.start() for t in side + workers]
    for t in workers:
        t.join(timeout=120)
    stop.set()
    for t in side:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in workers + side), "deadlock: threads still running"
    assert not errors, errors
    assert not bad_cap, bad_cap[:5]

    # Never more pieces of one round out than its cap (leases that went unused never come back).
    per_round = {}
    for jid, r, tid in issued:
        per_round[(jid, r)] = per_round.get((jid, r), 0) + 1
    assert per_round and max(per_round[(jid, r)] - caps[jid] for jid, r in per_round) <= 0, per_round
    assert len({tid for *_, tid in issued}) == len(issued)

    # Each task accepted at most once, even when two submits raced; every other answer is a no-penalty skip.
    accepted = [tid for tid, _, (ok, _, _) in results if ok]
    assert len(accepted) == len(set(accepted)) > 0
    for tid, _, (ok, why, c) in results:
        assert ok or (c == 0 and why in coordinator.SKIPS), why

    # Paid exactly once per accepted piece, nothing more (work credits: the welcome bonus is separate).
    paid = {p: round((main.store.get("workers", p) or {}).get("work_credits", 0) - credits_before[p], 3) for p in pubs}
    want = {p: 0 for p in pubs}
    for tid, pub, (ok, _, c) in results:
        if ok:
            want[pub] = round(want[pub] + each, 3)
    assert paid == want

    # Every merged round has exactly updates_per_round updates; the open round stays below it.
    total = 0
    for jid in ids:
        j = main.store.get("jobs", jid)
        merged = [h["updates"] for h in j["history"][1:]]
        assert all(n == 4 for n in merged), merged
        assert co.st(jid).count < 4
        total += sum(merged) + co.st(jid).count
    assert total == len(accepted)
    assert sum(len(j["history"]) - 1 for j in map(lambda i: main.store.get("jobs", i), ids)) >= 3  # rounds really closed


def test_every_round_full_is_answered_without_any_project_lock():
    co = main.coord
    j = _job("locks-full", upr=1)
    _, pub = member()
    others = set(_others(j["id"]))
    for _ in range(co.round_cap(j)):
        r = main._hand_out(pub, 8192, others, None)
        assert r and r.get("task")
    held, release = threading.Event(), threading.Event()

    def hold():  # e.g. a long merge on this project
        with co.job_lock(j["id"]):
            held.set(); release.wait(10)
    t = threading.Thread(target=hold); t.start()
    try:
        assert held.wait(5)
        t0 = time.perf_counter()
        r = main._hand_out(pub, 8192, others, None)
        assert r == main.ROUND_FULL and time.perf_counter() - t0 < 1, r
        assert main._hand_out(pub, 1, others, None) is None  # nothing fits this computer: not "full"
    finally:
        release.set(); t.join()


def test_lease_rechecks_the_cap_under_the_lock():
    """pick_job reads without locks, so two requests can both see the last free slot; the second
    lease() must refuse instead of going past round_cap. A piece being checked keeps its slot."""
    co = main.coord
    j = _job("locks-recheck", upr=1)
    cap = co.round_cap(j)
    got = [co.lease(j, "p") for _ in range(cap)]
    assert all(got)
    assert co.lease(j, "p") is None
    with co.job_lock(j["id"]):  # one piece claimed and in its checks: lease gone, slot still held
        co.st(j["id"]).leases.pop(got[0]["task_id"]); co.st(j["id"]).checking += 1
    assert co.lease(j, "p") is None
    co._release_check(j, co.st(j["id"]))
    assert co.lease(j, "p") is not None
    j["status"] = "paused"
    assert co.lease(j, "p") is None
    j["status"] = "running"
    main.store.put("jobs", j["id"], j)
