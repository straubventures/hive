"""Two copies of the server during a Cloud Run rollout, sharing one backend (13 Dec data loss:
both wrote full documents for a minute, so the new copy merged on a stale round / overwrote r{N}).
The old copy must stop writing almost at once, the new one must not write until the old one has
stopped, and nothing either of them accepted may be lost."""
import os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import numpy as np
import pytest
import torch
from safetensors.numpy import save as st_save
from hive_core import signing, weights, recipes
from app import store as store_mod, main
from app.store import Store, LocalBlobs, Replaced
from app.coordinator import Coordinator
from test_store_write_behind import Batched
from test_safety import REC
from test_trust_fixes import c, OWNER

HANDOVER_DOCS = ("leader",)  # meta/leader and meta/hb-* are the handover itself, not data


def _is_handover(col, id):
    return col == "meta" and (id in HANDOVER_DOCS or id.startswith("hb-"))


class Tagged:
    """One copy's view of the shared backend; records every write with who made it and when."""
    def __init__(self, b, tag, log):
        self.b, self.tag, self.log = b, tag, log

    def load(self, col):
        return self.b.load(col)

    def get(self, col, id):
        return self.b.get(col, id)

    def commit(self, ops):
        t0 = time.time()
        self.b.commit(ops)
        data = [(col, id) for _, col, id, _ in ops if not _is_handover(col, id)]
        if data:
            self.log.append((self.tag, t0, time.time(), data))


class TaggedBlobs:
    def __init__(self, blobs, tag, log):
        self.bl, self.tag, self.log = blobs, tag, log

    def put(self, name, data):
        t0 = time.time()
        self.bl.put(name, data)
        self.log.append((self.tag, t0, time.time(), [("blob", name)]))

    def get(self, name):
        return self.bl.get(name)

    def list(self, prefix):
        return self.bl.list(prefix)

    def delete(self, name):
        self.bl.delete(name)


@pytest.fixture
def fast(monkeypatch):
    for k, v in {"LEADER_TTL_S": 0.3, "WATCH_S": 0.03, "HEARTBEAT_S": 0.15, "STALE_S": 3.0, "DRAIN_S": 1.0,
                 "LEGACY_WAIT_S": 1.5, "LINGER_S": 0.02}.items():
        monkeypatch.setattr(store_mod, k, v)


def _ledger_for(s):
    """main.ledger in miniature: credits + one ledger line, exactly once, whole or not at all."""
    def ledger(pub, amount, reason, ref=None, dedup=None):
        with s.leading():
            if s.get("ledger", dedup):
                return False
            w = dict(s.get("workers", pub) or {"id": pub, "credits": 0})
            w["credits"] = round(w["credits"] + amount, 6)
            s.put("workers", pub, w)
            s.put("ledger", dedup, {"id": dedup, "who": pub, "amount": amount, "t": time.time()})
            return True
    return ledger


def _copy(tag, backend, blobs, log):
    s = Store(Tagged(backend, tag, log))
    co = Coordinator(s, TaggedBlobs(blobs, tag, log), _ledger_for(s))
    co.lease_secret = co.val_secret = b"same server key" * 2
    co._check = lambda job, st, rnd, base, delta, norms, steps=None: (0.01, 1.0, 0.99)  # every piece passes
    return s, co


def _setup_job(s, co, blobs, jid="hand", upr=3):
    raw = st_save({"x": np.random.randint(0, 255, (64, 1, 28, 28), dtype=np.uint8), "y": np.random.randint(0, 10, 64).astype(np.int64)})
    blobs.put(f"datasets/ds-{jid}/s0.bin", raw); blobs.put(f"datasets/ds-{jid}/val.bin", raw)
    s.put("datasets", f"ds-{jid}", {"id": f"ds-{jid}", "kind": "image", "status": "approved", "name": jid,
                                    "shards": [{"blob": f"datasets/ds-{jid}/s0.bin", "sha256": signing.sha256(raw), "size": len(raw)}],
                                    "val_shard": {"blob": f"datasets/ds-{jid}/val.bin", "sha256": "v", "size": len(raw)}})
    j = {"id": jid, "title": jid, "status": "review", "kind": "commons", "round": 0, "history": [],
         "recipe": {**REC, "dataset": f"ds-{jid}", "train": {**REC["train"], "rounds": 500, "updates_per_round": upr}}}
    s.put("jobs", jid, j)
    co.start_job(j)
    return s.get("jobs", jid)


def _zero_delta(co, job):
    base = co.base_model(job)
    return weights.dump({k: torch.zeros_like(v) for k, v in base.state_dict().items()})


def test_rollout_handover_has_one_writer_at_a_time_and_loses_no_accepted_work(fast, tmp_path):
    backend, blobs, log = Batched(delay=0.003), LocalBlobs(tmp_path / "blobs"), []
    s_old, co_old = _copy("old", backend, blobs, log)
    assert not s_old.claim_leader("old")  # first copy: nothing to wait for
    s_old.watch_leader()
    job = _setup_job(s_old, co_old, blobs)
    raw = _zero_delta(co_old, job)
    each = recipes.task_credits(job["recipe"])
    accepted, retry, errors = [], [], []
    rec = threading.Lock()
    stop = threading.Event()
    state = {}

    def work(tag, s, co, n):
        pub = f"{tag}-member-{n:02d}"
        while not stop.is_set():
            try:
                pending = None
                with rec:
                    if tag == "new" and retry:
                        pending = retry.pop(0)  # an upload the old copy answered 503: the client retries here
                if pending:
                    tid, pub_r = pending
                    try:
                        ok, why, cr = co.submit(tid, pub_r, raw, {})
                    except Replaced:
                        with rec:
                            retry.append(pending)
                        time.sleep(0.01)
                        continue
                    if ok:
                        with rec:
                            accepted.append((tag, tid, pub_r))
                    continue
                t = co.lease(s.get("jobs", "hand"), pub)
                if not t:
                    time.sleep(0.003)
                    continue
                try:
                    ok, why, cr = co.submit(t["task_id"], pub, raw, {})
                except Replaced:
                    with rec:
                        retry.append((t["task_id"], pub))
                    continue
                if ok:
                    with rec:
                        accepted.append((tag, t["task_id"], pub))
            except Replaced:  # mid-handover: this copy answers 503
                time.sleep(0.01)
            except Exception as e:  # pragma: no cover - reported below
                errors.append(repr(e))
                time.sleep(0.01)

    old_threads = [threading.Thread(target=work, args=("old", s_old, co_old, i)) for i in range(4)]
    [t.start() for t in old_threads]
    while len(accepted) < 8:  # a couple of rounds merged on the old copy, one partly done
        time.sleep(0.005)

    # the deploy: a new copy starts while the old one keeps getting traffic
    s_new, co_new = _copy("new", backend, blobs, log)

    def forget_rounds():
        co_new.state.clear()
        state["reloaded"] = time.time()
    s_new.on_reloaded = forget_rounds
    claim_t = time.time()
    assert s_new.claim_leader("new")  # the old copy is alive: stand by
    s_new.watch_leader()
    new_threads = [threading.Thread(target=work, args=("new", s_new, co_new, i)) for i in range(4)]
    [t.start() for t in new_threads]
    end = time.time() + 20
    while time.time() < end and not (sum(a[0] == "new" for a in accepted) >= 10 and not s_new.standby):
        time.sleep(0.01)
    stop.set()
    [t.join(10) for t in old_threads + new_threads]
    assert s_new.flush(10)
    s_old.flush(5)

    assert not errors, errors[:3]
    assert s_old.readonly and not s_new.standby
    took_over = state["reloaded"] - claim_t
    assert took_over < store_mod.STALE_S - 0.5, took_over  # by the stepped-down note, not by waiting out the heartbeat
    assert backend.get("meta", "hb-old") is None  # cleaned up after the takeover
    assert s_old.dropped == 0  # it had time to finish what it had already accepted

    # 1) never two writers: everything the old copy wrote landed before the new copy's first write
    old_w = [e for e in log if e[0] == "old"]
    new_w = [e for e in log if e[0] == "new"]
    assert old_w and new_w
    last_old, first_new = max(e[2] for e in old_w), min(e[1] for e in new_w)
    assert last_old <= first_new, (last_old - first_new)
    assert first_new >= claim_t

    # 2) nothing accepted was lost: every credited piece is in the backend (credits, ledger, job count)
    assert sum(a[0] == "old" for a in accepted) >= 8 and sum(a[0] == "new" for a in accepted) >= 10
    tids = [a[1] for a in accepted]
    assert len(set(tids)) == len(tids)  # never accepted twice (old then new)
    for tid in tids:
        assert backend.get("ledger", f"work:{tid}"), tid
    per = {}
    for _, _, pub in accepted:
        per[pub] = per.get(pub, 0) + 1
    for pub, n in per.items():
        assert abs(backend.get("workers", pub)["credits"] - n * each) < 1e-6, pub
    j = backend.get("jobs", "hand")
    assert j["accepted"] == len(accepted)
    # every accepted piece went into exactly one merge or is waiting in the current round
    merged = sum(h["updates"] for h in j["history"][1:])
    waiting = len((j.get("partial") or {}).get("updates", [])) if (j.get("partial") or {}).get("round") == j["round"] else 0
    assert merged + waiting == len(accepted), (merged, waiting, len(accepted))

    # 3) rounds: each r{N} written once, by one copy, in order, and the job points at the last one
    rounds = [(e[0], name) for e in log for col, name in e[3] if col == "blob" and "/r" in name and "/upd/" not in name]
    names = [n for _, n in rounds]
    assert len(names) == len(set(names)), "a round file was written twice"
    assert [h["round"] for h in j["history"]] == list(range(j["round"] + 1))
    assert j["weights_blob"] == f"jobs/hand/r{j['round']}.safetensors"
    assert any(t == "old" for t, _ in rounds[1:]) and any(t == "new" for t, _ in rounds)


def test_standby_copy_answers_no_piece_from_its_stale_view(fast, tmp_path):
    """The flake behind this test file's rollout test was real: a copy in standby (memory loaded at
    startup) answered submits for pieces the old copy leased after that with "round finished" (no
    write, so no 503), the member dropped good work and its lease blocked the round for 20 min."""
    backend, blobs, log = Batched(), LocalBlobs(tmp_path / "blobs"), []
    s_old, co_old = _copy("old", backend, blobs, log)
    s_old.claim_leader("old"); s_old.watch_leader()
    job = _setup_job(s_old, co_old, blobs, upr=2)
    raw = _zero_delta(co_old, job)
    for i in range(2):  # round 0 merges; the new copy will still think it is round 0
        t = co_old.lease(s_old.get("jobs", "hand"), f"m{i}")
        assert co_old.submit(t["task_id"], f"m{i}", raw, {})[0]
    assert s_old.flush(5)
    s_new, co_new = _copy("new", backend, blobs, log)
    s_new.on_reloaded = co_new.state.clear
    t = co_old.lease(s_old.get("jobs", "hand"), "late")  # leased by the old copy after the new one loaded
    assert t["round"] == 1 and s_old.flush(5)
    assert s_new.claim_leader("new")
    with pytest.raises(Replaced):  # not SKIP_ROUND from its stale round 0
        co_new.submit(t["task_id"], "late", raw, {})
    with pytest.raises(Replaced):
        co_new.lease(s_new.get("jobs", "hand"), "other")
    s_new.watch_leader()
    deadline = time.time() + 5
    while s_new.standby and time.time() < deadline:
        time.sleep(0.02)
    assert not s_new.standby and s_old.readonly
    with pytest.raises(Replaced):  # the replaced copy doesn't answer from its view either
        co_old.submit(t["task_id"], "late", raw, {})
    ok, why, _ = co_new.submit(t["task_id"], "late", raw, {})
    assert ok, why


def test_new_copy_writes_nothing_until_the_old_one_has_stopped(fast):
    b = Batched()
    old = Store(b); old.claim_leader("old"); old.put("jobs", "j", {"v": 1}); old.flush(2)
    new = Store(b)
    assert new.claim_leader("new") and new.standby
    for call in (lambda: new.put("jobs", "j", {"v": 2}), lambda: new.incr("meta", "totals", {"n": 1}),
                 lambda: new.delete("jobs", "j"), new.ensure_leader):
        with pytest.raises(Replaced):
            call()
    assert b.get("jobs", "j") == {"v": 1} and new.pending() == 0
    # the old copy notices on its next write (its leader read is at most LEADER_TTL_S old)
    time.sleep(store_mod.LEADER_TTL_S + 0.05)
    with pytest.raises(Replaced):
        old.put("jobs", "j", {"v": 3})
    assert old.readonly and b.get("jobs", "j") == {"v": 1}


def test_queued_writes_drain_then_the_rest_is_dropped_and_logged(fast, capsys):
    """A replaced copy finishes sending what it already queued (work it said was accepted), within
    DRAIN_S; whatever can't go out by then is dropped with a log line, never sent later."""
    class Slow(Batched):
        def __init__(self):
            super().__init__(); self.hold = threading.Event()

        def commit(self, ops):
            if any(c == "jobs" for _, c, _, _ in ops):
                self.hold.wait(5)
            super().commit(ops)
    b = Slow()
    old = Store(b); old.claim_leader("old")
    old.put("workers", "w", {"credits": 5}); old.flush(2)
    old.put("jobs", "stuck", {"v": 1})  # its batch hangs in the backend
    time.sleep(0.1)
    old.put("workers", "w", {"credits": 6})  # queued behind it
    b.docs[("meta", "leader")] = {"id": "new"}  # a newer copy claims
    assert not old.leader_ok(0) and old.readonly
    old.watch_leader()
    time.sleep(store_mod.DRAIN_S + 0.2)
    b.hold.set()  # the hung batch lands (it was already on its way); the queued one is past its time
    deadline = time.time() + 3
    while not (b.get("meta", "hb-old") or {}).get("stepped_down") and time.time() < deadline:
        time.sleep(0.02)
    note = b.get("meta", "hb-old")
    assert note["stepped_down"] and note["for"] == "new" and note["dropped"] == 1
    assert b.get("workers", "w") == {"credits": 5}  # dropped, not written after the drain time
    assert old.pending() == 0 and "DROPPED 1 queued writes" in capsys.readouterr().out


def test_takeover_falls_back_to_a_stale_heartbeat_or_a_copy_without_one(fast):
    b = Batched()
    b.docs[("meta", "leader")] = {"id": "crashed"}
    b.docs[("meta", "hb-crashed")] = {"id": "hb-crashed", "hb": time.time() - 60}
    s = Store(b)
    assert not s.claim_leader("a")  # its heartbeat is long stale: write at once
    s.put("jobs", "x", {"v": 1})
    # a copy from before heartbeats (checks every 30 s): wait LEGACY_WAIT_S, then reload and go
    b.docs[("jobs", "from-old")] = {"v": 9}
    s2 = Store(b)
    b.docs[("meta", "leader")] = {"id": "legacy"}
    assert s2.claim_leader("b")
    s2.watch_leader()
    time.sleep(store_mod.LEGACY_WAIT_S / 2)
    assert s2.standby
    deadline = time.time() + 3
    while s2.standby and time.time() < deadline:
        time.sleep(0.02)
    assert not s2.standby and s2.get("jobs", "from-old") == {"v": 9}
    s2.put("jobs", "y", {"v": 2}); assert s2.flush(2)


def test_api_answers_503_while_this_copy_may_not_write():
    try:
        main.store.standby = True
        r = c.post("/api/admin/job", json={"id": "handover-503", "title": "Handover", "purpose": "p" * 60, "recipe": REC},
                   headers=OWNER)
        assert r.status_code == 503 and r.headers.get("retry-after") == "5", r.text
        assert main.store.get("jobs", "handover-503") is None
    finally:
        main.store.standby = False
