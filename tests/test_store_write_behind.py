"""Write-behind store (backends with batched commits, i.e. Firestore): memory changes at once,
the backend gets each document's latest value in batches, increments stay atomic."""
import sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
from app.store import Store


class Batched:
    def __init__(self, fail=0, delay=0.0):
        self.docs, self.commits, self.fail, self.delay = {}, [], fail, delay
        self.lock = threading.Lock()

    def load(self, col):
        return {i: d for (c, i), d in self.docs.items() if c == col}

    def get(self, col, id):
        return self.docs.get((col, id))

    def commit(self, ops):
        time.sleep(self.delay)
        with self.lock:
            if self.fail:
                self.fail -= 1
                raise RuntimeError("backend down")
            self.commits.append(ops)
            for op, col, id, val in ops:
                if op == "put":
                    self.docs[(col, id)] = val
                elif op == "delete":
                    self.docs.pop((col, id), None)
                else:
                    d = self.docs.setdefault((col, id), {})
                    for k, v in val.items():
                        d[k] = d.get(k, 0) + v


def test_writes_are_batched_and_coalesced():
    b = Batched(delay=0.05)
    s = Store(b)
    assert s.write_behind
    job = {"n": 0}
    for i in range(50):
        job["n"] = i
        s.put("jobs", "j", job)
        s.put("workers", f"w{i}", {"i": i})
    assert s.get("jobs", "j")["n"] == 49  # memory is current at once
    assert s.flush(5)
    assert b.docs[("jobs", "j")] == {"n": 49}
    assert all(b.docs[("workers", f"w{i}")] == {"i": i} for i in range(50))
    assert len(b.commits) <= 3, len(b.commits)  # not one RPC per write
    assert sum(len(c) for c in b.commits) <= 51 + 2


def test_delete_and_increments():
    b = Batched()
    s = Store(b)
    s.put("leases", "t", {"x": 1}); s.delete("leases", "t")
    s.incr("meta", "totals", {"updates": 1}); s.incr("meta", "totals", {"updates": 2, "flops": 5})
    s.flush(5)
    assert ("leases", "t") not in b.docs
    assert b.docs[("meta", "totals")] == {"updates": 3, "flops": 5}
    # another copy of the server adds to the counter: increments never overwrite it
    b.docs[("meta", "totals")]["updates"] += 100
    s.incr("meta", "totals", {"updates": 1}); s.flush(5)
    assert b.docs[("meta", "totals")]["updates"] == 104
    assert any(op == "incr" for c in b.commits for op, *_ in c)


def test_fresh_and_reload_see_queued_writes():
    b = Batched(delay=0.02)
    s = Store(b)
    s.put("meta", "leader", {"id": "me"})
    assert s.fresh("meta", "leader") == {"id": "me"}  # flushes first, so a copy never mistakes itself for replaced
    s.put("jobs", "a", {"v": 1})
    s.reload()
    assert s.get("jobs", "a") == {"v": 1}


def test_failed_batch_is_retried_and_newer_values_win():
    b = Batched(fail=1)
    s = Store(b)
    s.put("jobs", "a", {"v": 1}); s.incr("meta", "totals", {"n": 1})
    time.sleep(0.4)  # first commit fails
    s.put("jobs", "a", {"v": 2}); s.incr("meta", "totals", {"n": 1})
    assert s.flush(10)
    assert b.docs[("jobs", "a")] == {"v": 2}
    assert b.docs[("meta", "totals")] == {"n": 2}


def test_readonly_copy_does_not_queue():
    s = Store(Batched())
    s.readonly = True
    try:
        s.put("jobs", "a", {})
        assert False
    except RuntimeError:
        pass
    assert s.pending() == 0


def test_one_bad_document_does_not_hold_up_the_rest():
    class Picky(Batched):
        def commit(self, ops):
            if any(id == "huge" for _, _, id, _ in ops):
                raise ValueError("document too large")
            super().commit(ops)
    b = Picky()
    s = Store(b)
    s.put("jobs", "huge", {"x": 1})
    for i in range(5):
        s.put("workers", f"w{i}", {"i": i})
    assert s.flush(15)
    assert all(("workers", f"w{i}") in b.docs for i in range(5))
    assert ("jobs", "huge") not in b.docs and s.pending() == 0  # dropped after a few tries, loudly


def test_nothing_is_dropped_while_the_backend_is_down():
    b = Batched(fail=6)  # every write fails for a while (two rounds of batch + one by one)
    s = Store(b)
    s.put("jobs", "a", {"v": 1}); s.put("jobs", "b", {"v": 2})
    assert s.flush(15)
    assert b.docs[("jobs", "a")] == {"v": 1} and b.docs[("jobs", "b")] == {"v": 2}


def test_write_landing_during_reload_is_not_lost():
    """reload() flushed, then swapped in the backend's copy. A put from another request in between
    was still queued: the writer then wrote the backend's (older) copy, or deleted a new document."""
    b = Batched()
    s = Store(b)
    real_flush = s.flush
    state = {}

    def flush(timeout=30.0):
        ok = real_flush(timeout)
        if not state:
            state["t"] = threading.Thread(target=lambda: s.put("workers", "new", {"credits": 5}))
            state["t"].start(); state["t"].join(0.3)  # a request handled right after the flush
        return ok
    s.flush = flush
    s.reload()
    state["t"].join(5)
    assert real_flush(5)
    assert s.get("workers", "new") == {"credits": 5}
    assert b.docs.get(("workers", "new")) == {"credits": 5}
