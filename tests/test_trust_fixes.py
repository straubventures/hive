"""Fixes from the adversarial review: flags, refunds, starting bonus, dataset notice, package licence."""
import json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
os.environ["OTEL_SDK_DISABLED"] = "true"
from fastapi.testclient import TestClient
from hive_core import signing
from app import main

c = TestClient(main.app)
OWNER = {"Authorization": "Bearer dev-admin"}


def post(ident, path, body):
    raw = json.dumps(body).encode(); ts = int(time.time())
    h = {"x-hive-key": ident.bundle, "x-hive-ts": str(ts), "content-type": "application/json",
         "x-hive-sig": ident.sign(signing.auth_message("POST", path, ts, raw))}
    return c.post(path, content=raw, headers=h)


def member(work=0.0):
    i = signing.Identity.generate(); post(i, "/api/worker/hello", {})
    pub = signing.key_id(i.bundle)
    if work:
        main.ledger(pub, work, "work", "j", dedup=f"work:seed-{pub}")
    return i, pub


def job(jid, **kw):
    j = {"id": jid, "title": jid, "status": "running", "kind": "member", "recipe": {"arch": "small-cnn", "dataset": "x", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8},
                    "train": {"lr": 0.001, "batch_size": 16, "local_steps": 10, "rounds": 2, "updates_per_round": 1, "outer_lr": 0.7, "outer_momentum": 0.9}},
         "round": 0, "history": [], **kw}
    main.store.put("jobs", jid, j)
    return j


def test_flags_need_real_work_to_pause():
    job("flag-me")
    for _ in range(5):  # anonymous reports are kept but can't pause anything
        assert c.post("/api/flag", json={"target": "flag-me", "reason": "x"}).status_code == 200
    a, _ = member(600)
    for _ in range(3):  # one member flagging three times counts once
        post(a, "/api/flag", {"target": "flag-me", "reason": "x"})
    assert main.store.get("jobs", "flag-me")["status"] == "running"
    b, _ = member(600); d, _ = member(600)
    post(b, "/api/flag", {"target": "flag-me", "reason": "x"})
    assert main.store.get("jobs", "flag-me")["status"] == "running"
    post(d, "/api/flag", {"target": "flag-me", "reason": "x"})
    assert main.store.get("jobs", "flag-me")["status"] == "flagged"


def test_rejected_project_refunds_donors_and_proposer():
    p, ppub = member(10)
    job("give-back", proposer_pub=ppub, escrow=5.0, funding=0)
    a, apub = member(200); b, bpub = member(200)
    assert post(a, "/api/donate", {"target": "give-back", "amount": 30}).status_code == 200
    assert post(b, "/api/donate", {"target": "give-back", "amount": 10}).status_code == 200
    j = main.store.get("jobs", "give-back")
    from hive_core import recipes
    recipes.spend(j, 16)  # 20 credits of funding used (x1.25), 20 of 40 left
    main.store.put("jobs", "give-back", j)
    before = {k: main.store.get("workers", k)["credits"] for k in (apub, bpub, ppub)}
    r = c.post("/api/admin/review", json={"kind": "job", "id": "give-back", "decision": "reject"}, headers=OWNER)
    assert r.status_code == 200
    after = {k: main.store.get("workers", k)["credits"] for k in (apub, bpub, ppub)}
    assert round(after[apub] - before[apub], 3) == 15.0 and round(after[bpub] - before[bpub], 3) == 5.0
    assert round(after[ppub] - before[ppub], 3) == 5.0
    j = main.store.get("jobs", "give-back")
    assert j["funding"] == 0 and j["escrow"] == 0


def test_starting_bonus_stays_locked_except_what_is_spent():
    i, pub = member(1)  # first accepted work gives the 50-credit bonus, locked
    w = main.store.get("workers", pub)
    assert w["bonus_locked"] == main.FIRST_WORK_BONUS
    main.store.put("datasets", "tiny", {"id": "tiny", "kind": "image", "status": "approved", "name": "Tiny", "license": "CC0"})
    rec = {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8}, "dataset": "tiny",
           "train": {"lr": 0.001, "batch_size": 16, "local_steps": 10, "rounds": 2, "updates_per_round": 1, "outer_lr": 0.7, "outer_momentum": 0.9}}
    r = post(i, "/api/propose/model", {"title": "Cheap test model", "purpose": "A tiny test model to check the starting bonus rules.", "recipe": rec})
    assert r.status_code == 200, r.text
    cost = r.json()["cost"]
    w = main.store.get("workers", pub)
    assert round(w["bonus_locked"], 3) == round(main.FIRST_WORK_BONUS - min(cost, main.FIRST_WORK_BONUS), 3)
    other = job("someone-else")
    big = w["credits"] - w["bonus_locked"] + 1
    assert post(i, "/api/donate", {"target": "someone-else", "amount": big}).status_code == 400


HAS_DATA = {"shards": [{"blob": "x", "sha256": "x", "size": 1}], "val_shard": {"blob": "v", "sha256": "v", "size": 1}}


def test_dataset_notice_has_a_floor_for_admins():
    x = c.post("/api/admin/admins", json={"name": "Nia"}, headers=OWNER).json()
    X = {"Authorization": "Bearer " + x["token"]}
    main.store.put("datasets", "ds-n", {"id": "ds-n", "kind": "text", "status": "review", "name": "N", "license": "CC0",
                                         "screen": [{"ok": True}], **HAS_DATA})
    r = c.post("/api/admin/review", json={"kind": "dataset", "id": "ds-n", "decision": "approve", "notice_days": -5}, headers=X)
    assert r.status_code == 200, r.text
    if True:
        d = main.store.get("datasets", "ds-n")
        assert d["status"] == "notice" and d["notice_until"] >= time.time() + 7 * 86400 - 60
    main.store.put("datasets", "ds-o", {"id": "ds-o", "kind": "text", "status": "review", "name": "O", "license": "CC0", **HAS_DATA})
    c.post("/api/admin/review", json={"kind": "dataset", "id": "ds-o", "decision": "approve", "notice_days": -5}, headers=OWNER)
    assert main.store.get("datasets", "ds-o")["status"] == "approved"  # owner may skip, but never negative
    assert main.store.get("datasets", "ds-o")["notice_until"] is None


def test_old_server_copy_stops_writing_when_replaced():
    import pytest
    try:
        assert not main.claim_leader()  # nobody else was writing: no standby
        assert main.still_leader() and not main.store.readonly
        main.store.b.save("meta", "leader", {"id": "newer-copy", "t": 0})  # a newer copy took over
        assert not main.still_leader() and main.store.readonly
        with pytest.raises(RuntimeError):
            main.store.put("jobs", "x", {"id": "x"})
    finally:
        main.store.readonly, main.store.instance, main.store.standby = False, None, False
        main.store.b.save("meta", "leader", {"id": main.INSTANCE, "t": 0})


def test_seed_cannot_wipe_a_project():
    job("keep-me", round=17, accepted=40)
    r = c.post("/api/admin/job", json={"id": "keep-me", "title": "Keep", "purpose": "p" * 50,
                                       "recipe": main.store.get("jobs", "keep-me")["recipe"]}, headers=OWNER)
    assert r.status_code == 409 and main.store.get("jobs", "keep-me")["round"] == 17


def test_totals_only_go_up():
    before = main.store.b.get("meta", "totals") or {}
    main.count_work({"id": "j"}, 2.0, 5e12)
    after = main.store.b.get("meta", "totals")
    assert after["updates"] == before.get("updates", 0) + 1 and after["flops"] == before.get("flops", 0) + 5e12
    main._tot_cache[0] = 0
    assert c.get("/api/stats").json()["updates"] >= after["updates"]
    n = c.get("/api/admin/network", headers=OWNER).json()
    assert n["now"]["updates_1h"] >= 1 and "cores" in n["now"]
