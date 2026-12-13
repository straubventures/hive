"""Open trust items: hidden rotating validation, ledger hash chain, 64-bit fingerprints, install.ps1 --share."""
import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests"), str(ROOT / "tools")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import torch
from hive_core import signing
from app import main, ledger_chain, coordinator
from test_trust_fixes import c, member
from test_safety import REC, image_dataset
import verify_ledger


# ---------- 1. hidden rotating validation ----------
def _running_job(jid, lr=0.001):
    image_dataset(f"ds-{jid}")
    j = {"id": jid, "title": jid, "status": "review", "kind": "commons", "round": 0, "history": [],
         "recipe": {**REC, "dataset": f"ds-{jid}", "train": {**REC["train"], "lr": lr, "rounds": 5}}}
    main.store.put("jobs", jid, j)
    main.coord.start_job(j)
    return main.store.get("jobs", jid)


def _lease(job, pub):
    tid = f"t-{job['id']}-{job['round']}-{pub[:6]}"
    main.coord.st(job["id"]).leases[tid] = {"id": tid, "job": job["id"], "pub": pub, "round": job["round"],
                                            "expires": 4e9, "shard": "x"}
    return tid


def _signed_step(job, sign):
    """A delta along the gradient of the loss on this round's hidden sample, with length `sign`
    (positive: uphill, makes it worse; negative: a small honest downhill step)."""
    co = main.coord
    base = co.base_model(job)
    from hive_core import models, weights
    t = models.build(job["recipe"]["arch"], job["recipe"]["config"])
    t.load_state_dict(weights.state(base))
    t.train()
    loss = t.loss(co.secret_val_batch(job, job["round"]))
    loss.backward()
    gs = {k: p.grad for k, p in t.named_parameters() if p.grad is not None}
    norm = torch.sqrt(sum((g ** 2).sum() for g in gs.values()))
    return {k: (sign * g / norm).contiguous() for k, g in gs.items()}


def test_hidden_seed_rotates_and_stays_secret_until_round_closes():
    co = main.coord
    assert co.val_seed("a", 0) != co.val_seed("a", 1) != co.val_seed("b", 1)
    assert co.val_seed("a", 3) == co.val_seed("a", 3)  # stable, so restarts agree
    j = _running_job("hidden-seed")
    seed0 = co.val_seed(j["id"], 0)
    v = c.get(f"/api/jobs/{j['id']}/validation").json()
    assert v["open"]["round"] == 0 and v["closed"] == [] and str(seed0) not in str(v)
    assert v["open"]["commit"] == co.val_commit(j["id"], 0, seed0)
    st = co.st(j["id"]); base = co.base_model(j)
    st.sum = {k: torch.zeros_like(x) for k, x in base.state_dict().items()}; st.count = 1
    co.merge(j)
    v = c.get(f"/api/jobs/{j['id']}/validation").json()
    assert v["open"]["round"] == 1 and str(co.val_seed(j["id"], 1)) not in str(v)
    assert v["closed"] == [{"round": 0, "seed": seed0, "commit": v["closed"][0]["commit"]}]
    assert v["closed"][0]["commit"] == co.val_commit(j["id"], 0, seed0)  # matches what was shown while open


def test_update_tuned_to_public_check_is_rejected_by_hidden_sample(monkeypatch):
    j = _running_job("overfit-public", lr=0.01)
    _, pub = member()
    monkeypatch.setattr(main.coord, "val_loss", lambda m, job: 1.0)  # passes the public check whatever it does
    from hive_core import weights
    raw = weights.dump(_signed_step(j, 20.0))  # makes the hidden sample worse
    ok, why, credits = main.coord.submit(_lease(j, pub), pub, raw, {})
    assert not ok and credits == 0
    # the same plain words as a failed public check: neither which check failed nor any losses
    assert why == coordinator.REJECT_WORSE == "the model didn't improve on test data it never trained on"
    assert "hidden" not in why and "→" not in why


def test_real_improvement_passes_hidden_sample(monkeypatch):
    j = _running_job("honest-step", lr=0.01)
    _, pub = member()
    monkeypatch.setattr(main.coord, "val_loss", lambda m, job: 1.0)
    from hive_core import weights
    ok, why, credits = main.coord.submit(_lease(j, pub), pub, weights.dump(_signed_step(j, -0.05)), {})
    assert ok and credits > 0, why


# ---------- 2. ledger hash chain ----------
def _fetch(url):
    r = c.get(url)
    return r.json(), dict(r.headers)


def test_ledger_chain_links_and_signed_head_verifies():
    for _ in range(3):
        member(5)
    es = sorted(main.store.all("ledger"), key=lambda e: e["seq"])
    assert [e["seq"] for e in es] == list(range(len(es)))
    assert es[0]["prev_hash"] == ledger_chain.GENESIS
    for a, b in zip(es, es[1:]):
        assert b["prev_hash"] == a["hash"] and ledger_chain.entry_hash(b) == b["hash"]
    h = c.get("/api/ledger/head").json()
    assert h["seq"] == es[-1]["seq"] and h["hash"] == es[-1]["hash"]
    assert signing.verify(main.SERVER_PUB, h["message"].encode(), h["sig"])
    ok, msg = verify_ledger.verify("http://testserver", fetch=_fetch, out=lambda *_: None)
    assert ok, msg
    ok, msg = verify_ledger.verify("http://testserver", key=signing.Identity.generate().bundle, fetch=_fetch)
    assert not ok


def test_verifier_catches_an_edited_line():
    member(5)
    e = sorted(main.store.all("ledger"), key=lambda e: e["seq"])[-1]
    orig = dict(e)
    main.store.put("ledger", e["id"], {**e, "amount": e["amount"] + 1000})
    try:
        ok, msg = verify_ledger.verify("http://testserver", fetch=_fetch)
        assert not ok and "changed" in msg
    finally:
        main.store.put("ledger", e["id"], orig)


def test_backfill_chains_old_lines_once():
    old = [{"id": f"000000000001-old{i}", "t": 1 + i, "who": "hx-0000-000" + str(i), "amount": 1.5, "reason": "work", "ref": None}
           for i in range(3)]
    for e in old:
        main.store.put("ledger", e["id"], dict(e))
    assert ledger_chain.backfill(main.store) == 3
    after = {e["id"]: e for e in main.store.all("ledger")}
    assert all(after[e["id"]].get("hash") for e in old)
    assert set(after[old[0]["id"]]) == set(old[0]) | {"seq", "prev_hash", "hash"}  # nothing identifying added
    assert ledger_chain.backfill(main.store) == 0  # idempotent
    assert {k: v["hash"] for k, v in after.items()} == {e["id"]: e["hash"] for e in main.store.all("ledger")}
    ok, msg = verify_ledger.verify("http://testserver", fetch=_fetch, out=lambda *_: None)
    assert ok, msg


def test_ledger_pagination():
    for _ in range(4):
        member(1)
    total = len(main.store.all("ledger"))
    r = c.get("/api/ledger?order=asc&limit=2")
    page = r.json()
    assert [e["seq"] for e in page] == [0, 1] and r.headers["x-next-cursor"] == "1"
    page2 = c.get("/api/ledger?order=asc&limit=2&cursor=1").json()
    assert [e["seq"] for e in page2] == [2, 3]
    newest = c.get("/api/ledger?limit=3").json()
    assert newest[0]["seq"] == total - 1 and [e["seq"] for e in newest] == sorted((e["seq"] for e in newest), reverse=True)
    assert len(c.get("/api/ledger?limit=100000").json()) == min(total, 500)
    walked, cur = [], None
    while True:
        r = c.get("/api/ledger?limit=7" + (f"&cursor={cur}" if cur is not None else ""))
        walked += r.json()
        cur = r.headers.get("x-next-cursor")
        if cur is None:
            break
    assert len(walked) == total


# ---------- 3. 64-bit fingerprints ----------
def test_fingerprints_are_64_bit_and_old_ones_still_match():
    _, pub = member(3)
    fp = signing.fingerprint(pub)
    assert len(fp) == 22 and len(fp.replace("hx-", "").replace("-", "")) == 16  # 64 bits of hex
    legacy = signing.fingerprint_legacy(pub)
    assert signing.same_fp(fp, legacy) and signing.same_fp(legacy, fp) and not signing.same_fp(fp, "hx-0000-0000")
    main.store.put("ledger", "000000000002-legacyfp", {"id": "000000000002-legacyfp", "t": 2, "who": legacy, "amount": 1.0,
                                                       "reason": "work", "ref": None})
    ledger_chain.backfill(main.store)
    by_new = c.get("/api/ledger", params={"who": fp}).json()
    by_old = c.get("/api/ledger", params={"who": legacy}).json()
    assert {e["who"] for e in by_new} == {fp, legacy} and len(by_new) == len(by_old) >= 2
    assert c.get(f"/api/whoami/{pub}").json()["ledger"]


# ---------- 4. install.ps1 --share ----------
def test_install_ps1_honours_share():
    t = c.get("/install.ps1").text
    assert "__SERVER__" not in t
    assert '"--share"' in t and '--share=*' in t and "setup --share $Share" in t
    assert '"gentle", "recommended", "max"' in t and "start --background" in t
    assert "HIVE_SHARE" in t  # works with `irm | iex`, which can't pass arguments


# ---------- checks run outside the coordinator lock ----------
def test_round_closing_during_a_check_is_no_penalty_and_leases_are_not_blocked():
    """submit() validates without holding the project's lock (so leases don't wait behind it); if the round
    is merged meanwhile, the update gets the stale answer, no credits, and its blob is removed."""
    import threading
    from hive_core import weights
    j = _running_job("check-race")
    _, pub = member()
    tid = _lease(j, pub)
    raw = weights.dump(_signed_step(j, -0.05))
    co, real = main.coord, main.coord._check
    seen = {}

    def slow_check(*a, **kw):
        st = co.st(j["id"]); base = co.base_model(j)
        st.sum = {k: torch.zeros_like(x) for k, x in base.state_dict().items()}; st.count = 1

        def other():  # another request: it must get the lock while this check runs
            lk = co.job_lock(j["id"])
            seen["unlocked"] = lk.acquire(timeout=5)
            if seen["unlocked"]:
                co.merge(main.store.get("jobs", j["id"])); lk.release()
        t = threading.Thread(target=other); t.start(); t.join()
        return real(*a)
    co._check = slow_check
    try:
        before = (main.store.get("workers", pub) or {}).get("credits", 0)
        ok, why, credits = co.submit(tid, pub, raw, {})
    finally:
        co._check = real
    assert seen["unlocked"]
    assert (ok, credits) == (False, 0) and "No penalty" in why, why
    assert (main.store.get("workers", pub) or {}).get("credits", 0) == before
    assert not main.coord.b.list(f"jobs/{j['id']}/upd")


# ---------- review fixes ----------
def _huge_sparse_q8(name, n):
    """A tiny q8 upload whose mask claims an n-value tensor (nothing kept): decoding it allocates n floats."""
    import json as _json
    from safetensors.torch import save as st_save
    from hive_core import delta_codec
    t = {name + "#q": torch.zeros(0, dtype=torch.int8), name + "#s": torch.ones(1),
         name + "#m": torch.zeros((n + 7) // 8, dtype=torch.uint8)}
    return st_save(t, metadata={"hive_codec": delta_codec.CODEC, "block": "256", "shapes": _json.dumps({name: [n]})})


def test_upload_is_never_decoded_past_the_models_size(monkeypatch):
    """A small crafted q8 upload can declare a tensor of ~200M values (an 800 MB allocation, times the
    check slots): decode must be capped at the project's model size, and skipped for unknown tasks."""
    from hive_core import delta_codec, recipes
    j = _running_job("decode-cap")
    _, pub = member()
    calls, real = [], delta_codec.decode
    monkeypatch.setattr(delta_codec, "decode", lambda raw, **kw: calls.append(kw.get("max_elems")) or real(raw, **kw))
    raw = _huge_sparse_q8("w", 4_000_000)
    ok, why, _ = main.coord.submit("0123456789abcdef-0-" + "0" * 24, pub, raw, {})
    assert not ok and "unknown" in why and calls == []  # not ours: not even decoded
    ok, why, _ = main.coord.submit(_lease(j, pub), pub, raw, {})
    assert not ok and "not valid" in why
    assert calls and calls[-1] < 4_000_000 and calls[-1] >= recipes.param_count(j["recipe"])


def test_ledger_fork_from_two_server_copies_is_repaired():
    """During a deploy the old copy keeps writing for up to ~30 s after the new one starts; both
    append to the chain from the same head, giving two lines per seq. The new copy's backfill
    (run after its reload) must re-link those lines into one chain."""
    member(1)
    head = ledger_chain.head()
    mine = ledger_chain.append(main.store, {"id": "999999999990-forkA", "t": 4e9, "who": "hx-a", "amount": 1, "reason": "work", "ref": None})
    # the other copy, starting from the same head
    saved = ledger_chain._head
    ledger_chain._head = dict(head)
    theirs = ledger_chain.append(main.store, {"id": "999999999991-forkB", "t": 4e9 + 1, "who": "hx-b", "amount": 2, "reason": "work", "ref": None})
    ledger_chain.append(main.store, {"id": "999999999992-forkB", "t": 4e9 + 2, "who": "hx-b", "amount": 3, "reason": "work", "ref": None})
    ledger_chain._head = saved
    assert mine["seq"] == theirs["seq"]  # forked
    ledger_chain.backfill(main.store)
    es = sorted(main.store.all("ledger"), key=lambda e: e["seq"])
    assert [e["seq"] for e in es] == list(range(len(es)))
    for a, b in zip(es, es[1:]):
        assert b["prev_hash"] == a["hash"] and ledger_chain.entry_hash(b) == b["hash"]
    assert ledger_chain.head()["hash"] == es[-1]["hash"]
    ok, msg = verify_ledger.verify("http://testserver", fetch=_fetch, out=lambda *_: None)
    assert ok, msg
