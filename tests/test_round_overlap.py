"""Pieces that arrive after their round closed, leases that ran out, paused projects, and not
handing out more pieces than a round needs (tools/loadtest.py found honest computers getting the
6-hour cooldown when a round merged before their piece arrived)."""
import json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import numpy as np
import torch
from safetensors.numpy import save as st_save
from hive_core import signing, weights
from app import main, coordinator
from test_trust_fixes import c, member, post
from test_safety import REC


def _job(jid, upr=4):
    raw = st_save({"x": np.random.randint(0, 255, (64, 1, 28, 28), dtype=np.uint8), "y": np.random.randint(0, 10, 64).astype(np.int64)})
    main.blobs.put(f"datasets/ds-{jid}/val.bin", raw)
    main.blobs.put(f"datasets/ds-{jid}/s0.bin", raw)
    main.store.put("datasets", f"ds-{jid}", {
        "id": f"ds-{jid}", "kind": "image", "status": "approved", "name": jid, "license": "CC0",
        "shards": [{"blob": f"datasets/ds-{jid}/s0.bin", "sha256": signing.sha256(raw), "size": len(raw)}],
        "val_shard": {"blob": f"datasets/ds-{jid}/val.bin", "sha256": "x", "size": len(raw)}})
    j = {"id": jid, "title": jid, "status": "review", "kind": "commons", "round": 0, "history": [],
         "recipe": {**REC, "dataset": f"ds-{jid}", "train": {**REC["train"], "rounds": 50, "updates_per_round": upr}}}
    main.store.put("jobs", jid, j)
    main.coord.start_job(j)
    return main.store.get("jobs", jid)


def _others(*mine):
    return [j["id"] for j in main.store.all("jobs") if j.get("status") == "running" and j["id"] not in mine]


def _task(ident, *mine):
    r = post(ident, "/api/worker/task", {"ram_gb": 8, "skip_jobs": _others(*mine)}).json()
    return json.loads(r["task"]) if r.get("task") else r


def _submit(ident, tid, raw):
    path = f"/api/worker/submit/{tid}"
    ts = int(time.time())
    h = {"x-hive-key": ident.bundle, "x-hive-ts": str(ts), "x-hive-meta": "{}",
         "x-hive-sig": ident.sign(signing.auth_message("POST", path, ts, raw))}
    return c.post(path, content=raw, headers=h).json()


def _delta(job):
    base = main.coord.base_model(job)
    return weights.dump({k: torch.zeros_like(v) for k, v in base.state_dict().items()})


def _close_round(job):
    co = main.coord
    with co.job_lock(job["id"]):
        st = co.st(job["id"])
        base = co.base_model(job)
        st.sum = {k: torch.zeros_like(v) for k, v in base.state_dict().items()}; st.count = 1
        co.merge(main.store.get("jobs", job["id"]))


def _worker(pub):
    return main.store.get("workers", pub) or {}


def test_piece_after_the_round_merged_is_a_quiet_no_penalty_skip():
    j = _job("late-pieces", upr=8)
    ident, pub = member()
    tasks = [_task(ident, j["id"]) for _ in range(6)]
    assert all(t["job_id"] == j["id"] and t["round"] == 0 for t in tasks)
    raw = _delta(j)
    _close_round(j)
    assert not main.coord.st(j["id"]).leases  # merge dropped the lease records
    before = _worker(pub)
    for t in tasks:
        r = _submit(ident, t["task_id"], raw)
        assert r["skipped"] and not r["accepted"] and r["credits"] == 0, r
        assert r["reason"] == coordinator.SKIP_ROUND
    w = _worker(pub)
    assert not w.get("cooldown_until") and w.get("rejected", 0) == before.get("rejected", 0)
    assert w.get("recent", []) == before.get("recent", []) and w.get("credits") == before.get("credits")
    assert not main.blobs.list(f"jobs/{j['id']}/upd")
    assert _task(ident, j["id"])["job_id"] == j["id"]  # still gets work


def test_expired_lease_is_no_penalty_with_or_without_its_record():
    j = _job("expired-pieces")
    ident, pub = member()
    a, b = _task(ident, j["id"]), _task(ident, j["id"])
    st = main.coord.st(j["id"])
    st.leases[a["task_id"]]["expires"] = time.time() - 3600     # record still there
    st.leases[b["task_id"]]["expires"] = time.time() - 3600
    main.coord.tick()                                             # b's record cleaned up ... and a's too
    st.leases.setdefault(a["task_id"], {"id": a["task_id"], "job": j["id"], "pub": pub, "round": 0,
                                        "expires": time.time() - 3600, "shard": "x"})
    raw = _delta(j)
    for t in (a, b):
        r = _submit(ident, t["task_id"], raw)
        assert r.get("skipped") and r["reason"] == coordinator.SKIP_EXPIRED, r
    assert not _worker(pub).get("rejected")


def test_forged_or_someone_elses_task_still_counts():
    j = _job("forged-pieces")
    ident, pub = member()
    other, opub = member()
    raw = _delta(j)
    t = _task(ident, j["id"])
    _close_round(j)
    r = _submit(other, t["task_id"], raw)  # really issued, but to another key
    assert not r.get("skipped") and "unknown" in r["reason"]
    fake = f"{'ab' * 8}-0-{'cd' * 12}"
    r = _submit(other, fake, raw)
    assert not r.get("skipped") and "unknown" in r["reason"]
    assert _worker(opub)["rejected"] == 2 and _worker(opub)["recent"].count(0) == 2
    # Garbage for a closed round is still the sender's fault.
    t2 = _task(ident, j["id"])
    _close_round(j)
    r = _submit(ident, t2["task_id"], b"not safetensors")
    assert not r.get("skipped") and "not valid safetensors" in r["reason"] and _worker(pub)["rejected"] == 1


def test_signed_task_ids_check_out():
    co = main.coord
    tid = co.new_tid("x-job", 7, "pubA")
    assert co.issued(tid, "pubA") is None  # no such job in the store
    j = _job("tid-check")
    tid = co.new_tid(j["id"], 3, "pubA")
    got = co.issued(tid, "pubA")
    assert got and got[0]["id"] == j["id"] and got[1] == 3
    assert co.issued(tid, "pubB") is None and co.issued(tid.replace("-3-", "-4-"), "pubA") is None
    assert co.issued("../../etc", "pubA") is None


def test_paused_project_says_paused_not_round_closed():
    j = _job("paused-pieces")
    ident, pub = member()
    t = _task(ident, j["id"])
    jj = main.store.get("jobs", j["id"]); jj["status"] = "paused"; main.store.put("jobs", j["id"], jj)
    try:
        r = _submit(ident, t["task_id"], _delta(j))
        assert r.get("skipped") and r["reason"] == coordinator.SKIP_PAUSED and "paused" in r["reason"]
        assert "round" not in r["reason"]
        assert not _worker(pub).get("rejected")
    finally:
        jj["status"] = "running"; main.store.put("jobs", j["id"], jj)


def test_full_round_stops_handing_out_pieces():
    j = _job("full-round", upr=4)
    cap = main.coord.round_cap(j)
    assert cap == 5  # 4 + 25%
    idents = [member()[0] for _ in range(cap + 2)]
    got = [_task(i, j["id"]) for i in idents]
    assert all(g.get("job_id") == j["id"] for g in got[:cap])
    for g in got[cap:]:  # the round is covered: wait for the next one instead
        assert g.get("task") is None and g["retry_in"] <= 30 and "next one" in g["reason"], g
    # Another project with room gets the extra computers.
    j2 = _job("full-round-2", upr=4)
    assert _task(idents[-1], j["id"], j2["id"])["job_id"] == j2["id"]
    # Once the round merges, pieces flow again.
    _close_round(j)
    assert _task(idents[-1], j["id"])["job_id"] == j["id"]


def test_workers_treat_a_skip_as_normal():
    runner = (ROOT / "worker/hive_worker/runner.py").read_text()
    js = (ROOT / "server/app/static/js/contribute.js").read_text()
    assert 'r.get("skipped")' in runner and "res.skipped" in js
