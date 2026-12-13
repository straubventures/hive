"""Scaling limits: signature checks off the event loop, bounded in-memory ledger/events with older
lines paged from the backend, and contributors in sharded docs instead of the job doc."""
import json, os, sys, tempfile, threading
import pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests"), str(ROOT / "tools")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
from hive_core import signing
from app import main, ledger_chain, store as S, coordinator as C
from test_trust_fixes import c, member, job
from test_store_write_behind import Batched
import verify_ledger


def _fetch(url):
    r = c.get(url)
    return r.json(), dict(r.headers)


class Indexed(Batched):
    """A batched backend that can also answer ordered queries, like Firestore."""
    def latest(self, col, field, n):
        docs = [d for (cc, _), d in self.docs.items() if cc == col and isinstance(d.get(field), (int, float))]
        docs.sort(key=lambda d: d[field], reverse=True)
        return {d["id"]: d for d in docs[:n]}

    def ids(self, col):
        return [i for (cc, i) in self.docs if cc == col]

    def query(self, col, field, gt, lt, asc, limit, match, any_of):
        self.queries = getattr(self, "queries", 0) + 1
        return S._filter_sort([d for (cc, _), d in self.docs.items() if cc == col], field, gt, lt, asc, limit, match)


def _small_windows(monkeypatch, ledger=30, events=30):
    monkeypatch.setattr(S, "WINDOWS", {"ledger": ("t", "seq", ledger, None), "events": ("t", "t", events, 7 * 86400)})
    monkeypatch.setattr(S, "TRIM_SLACK", 5)


@pytest.fixture(autouse=True)
def _whole_ledger_in_memory_afterwards():
    """Other test files look at main.store's ledger directly; give them back every line."""
    yield
    for col in ("ledger", "events"):
        main.store.data[col] = main.store.b.load(col)
    main.store._trim_at.clear()
    ledger_chain.backfill(main.store)


# ---------- signatures ----------
def test_verify_cached_matches_verify_and_caches():
    i = signing.Identity.generate()
    sig = i.sign(b"hello")
    assert signing.verify_cached(i.bundle, b"hello", sig) and signing.verify_cached(i.bundle, b"hello", sig)
    assert not signing.verify_cached(i.bundle, b"hellO", sig)
    assert not signing.verify_cached(i.bundle, b"hello", sig[:-2] + "AA")
    assert not signing.verify_cached("hv1.junk", b"hello", sig)
    assert len(signing._vcache) <= signing.VCACHE_MAX


def test_bad_signature_is_not_remembered_as_a_replay_but_a_good_one_is():
    i, _ = member()
    body = b"{}"
    h = signing.auth_headers(i, "POST", "/api/worker/hello", body)
    bad = h | {"X-Hive-Sig": h["X-Hive-Sig"][:-3] + "AAA"}
    for _ in range(2):
        r = c.post("/api/worker/hello", content=body, headers=bad)
        assert r.status_code == 401 and "bad signature" in r.text
    assert c.post("/api/worker/hello", content=body, headers=h).status_code == 200
    r = c.post("/api/worker/hello", content=body, headers=h)
    assert r.status_code == 401 and "replayed" in r.text


def test_concurrent_copies_of_one_request_count_once():
    i, _ = member()
    body = b"{}"
    h = signing.auth_headers(i, "POST", "/api/worker/hello", body)
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(c.post("/api/worker/hello", content=body, headers=h).status_code))
          for _ in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(codes) == [200] + [401] * 5


# ---------- bounded ledger / events ----------
def test_ledger_window_pages_older_lines_from_the_store_and_verifies(monkeypatch):
    _small_windows(monkeypatch)
    _, pub = member()
    for k in range(80):
        main.ledger(pub, 1.0, "work", f"win-{k}", dedup=f"win:{pub}:{k}")
    main.store.trim("ledger", force=True)
    total = ledger_chain.head()["seq"] + 1
    assert total > 80 and len(main.store.data["ledger"]) <= 30
    ok, msg = verify_ledger.verify("http://testserver", fetch=_fetch, out=lambda *_: None)  # walks asc from line 0
    assert ok, msg
    walked, cur = [], None
    while True:  # desc walk, crossing from memory into the store
        r = c.get("/api/ledger?limit=13" + (f"&cursor={cur}" if cur is not None else ""))
        walked += [e["seq"] for e in r.json()]
        cur = r.headers.get("x-next-cursor")
        if cur is None:
            break
    assert walked == list(range(total - 1, -1, -1))
    mine = c.get("/api/ledger", params={"who": signing.fingerprint(pub), "limit": 500}).json()
    assert len(mine) == 81 and all(e["who"] == signing.fingerprint(pub) for e in mine)  # 80 + welcome bonus
    assert [e["seq"] for e in mine] == sorted((e["seq"] for e in mine), reverse=True)
    assert len(c.get(f"/api/whoami/{pub}").json()["ledger"]) == 81
    assert main.store.get("workers", pub)["credits"] == sum(e["amount"] for e in mine) == 130.0  # running balance stays right


def test_old_events_still_dedupe_after_leaving_memory(monkeypatch):
    _small_windows(monkeypatch)
    _, pub = member()
    assert main.ledger(pub, 2.0, "refund", "j-old", dedup="refund:j-old-test")
    eid = "ev-" + signing.sha256(b"credits:refund:j-old-test")[:32]
    main.store.put("events", eid, main.store.get("events", eid) | {"t": main.now() - 60})  # older than the rest
    for k in range(60):
        main.outbox.emit("noise", "k", {}, f"noise-{pub}-{k}")
    main.store.trim("events", force=True)
    assert eid not in main.store.data["events"] and len(main.store.data["events"]) <= 30
    before = main.store.get("workers", pub)["credits"]
    assert not main.ledger(pub, 2.0, "refund", "j-old", dedup="refund:j-old-test")
    assert main.store.get("workers", pub)["credits"] == before
    assert main.ledger(pub, 2.0, "refund", "j-new", dedup="refund:j-new-test")


def test_store_restart_loads_only_the_window_and_chain_continues(monkeypatch):
    _small_windows(monkeypatch, ledger=20, events=20)
    b = Indexed()
    s = S.Store(b)
    ledger_chain.backfill(s)
    for k in range(100):
        ledger_chain.append(s, {"id": f"{k:012d}-x", "t": 1000 + k, "who": "hx-a", "amount": 1, "reason": "work", "ref": None})
        s.put("events", f"ev-{k}", {"id": f"ev-{k}", "t": 4_000_000_000 - 1000 + k})
    assert s.flush()
    s.trim("ledger", force=True); s.trim("events", force=True)  # the server's tick does this every 30 s
    assert len(s.data["ledger"]) == 20 and len(s.data["events"]) == 20
    s2 = S.Store(b)  # a restart
    assert len(s2.data["ledger"]) == 20 and len(s2.data["events"]) == 20
    assert all(s2.exists("events", f"ev-{k}") for k in range(100)) and not s2.exists("events", "ev-never")
    ledger_chain.backfill(s2)
    assert ledger_chain.head()["seq"] == 99
    e = ledger_chain.append(s2, {"id": "000000000100-x", "t": 2000, "who": "hx-a", "amount": 1, "reason": "work", "ref": None})
    assert e["seq"] == 100 and e["prev_hash"] == b.docs[("ledger", "000000000099-x")]["hash"]
    asc, nxt = ledger_chain.page(s2, 50, -1, "asc")
    assert [x["seq"] for x in asc] == list(range(50)) and nxt == 49 and b.queries >= 1
    asc, nxt = ledger_chain.page(s2, 500, 49, "asc")
    assert [x["seq"] for x in asc] == list(range(50, 101)) and nxt is None


def test_pending_writes_are_never_dropped_from_memory(monkeypatch):
    _small_windows(monkeypatch, ledger=5, events=5)
    b = Batched(delay=0.3)
    s = S.Store(b)
    for k in range(40):
        s.put("events", f"ev-{k}", {"id": f"ev-{k}", "t": 4_000_000_000 + k})
    assert len(s.data["events"]) > 5  # still waiting for the backend, so kept
    assert s.flush()
    s.trim("events", force=True)
    assert len(s.data["events"]) == 5 and len(b.load("events")) == 40


# ---------- contributors ----------
def test_contributors_migrate_to_shards_idempotently():
    many = {f"m{k:07d}": (k % 7) + 1 for k in range(25_000)}  # past where one doc would hit 1 MiB
    j = job("contrib-mig", contributors=dict(many))
    assert main.coord.migrate_contributors() >= 1
    j = main.store.get("jobs", "contrib-mig")
    assert "contributors" not in j and j["contributor_count"] == 25_000
    assert C.contributor_count(j) == 25_000 and c.get("/api/jobs/contrib-mig").json()["contributors"] == 25_000
    assert [n for _, n in j["top_contributors"]] == [7] * C.TOP_CONTRIBUTORS
    shards = [main.store.get("contrib", f"contrib-mig--{i:02x}") for i in range(C.CONTRIB_SHARDS)]
    assert sum(len(x) for x in shards) == 25_000 and max(len(json.dumps(x)) for x in shards) < 100_000
    j["contributors"] = dict(many)  # an interrupted migration runs again: nothing doubles
    main.coord.migrate_contributors()
    j = main.store.get("jobs", "contrib-mig")
    assert j["contributor_count"] == 25_000 and sum(len(main.store.get("contrib", f"contrib-mig--{i:02x}")) for i in range(64)) == 25_000
    with main.coord.job_lock(j["id"]):
        main.coord.count_contribution(j, "m0000000")  # had 1
        main.coord.count_contribution(j, "brand-new")
        for _ in range(9):
            main.coord.count_contribution(j, "busy-one")
    assert j["contributor_count"] == 25_002 and j["top_contributors"][0] == ["busy-one", 9]
    assert main.store.get("contrib", C.contrib_shard("contrib-mig", "m0000000"))["m0000000"] == 2


def test_old_style_job_still_counts_and_migrates_on_first_accept():
    j = {"id": "contrib-lazy", "contributors": {"a": 1, "b": 3}}
    assert C.contributor_count(j) == 2
    with main.coord.job_lock(j["id"]):
        main.coord.count_contribution(j, "a")
    assert "contributors" not in j and j["contributor_count"] == 2 and j["top_contributors"] == [["b", 3], ["a", 2]]
