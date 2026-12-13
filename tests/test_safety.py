"""Automated project start + dataset illicit-material scanning (moderation APIs faked)."""
import io, os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import numpy as np
from safetensors.numpy import save as st_save
from app import main, safety
from test_trust_fixes import c, OWNER, member, post

CLEAN = lambda text: {"Sexual": 0.01, "Toxic": 0.02}
REC = {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8}, "dataset": "digits-ok",
       "train": {"lr": 0.001, "batch_size": 16, "local_steps": 10, "rounds": 2, "updates_per_round": 1, "outer_lr": 0.7, "outer_momentum": 0.9}}


def image_dataset(did="digits-ok"):
    raw = st_save({"x": np.random.randint(0, 255, (64, 1, 28, 28), dtype=np.uint8), "y": np.random.randint(0, 10, 64).astype(np.int64)})
    main.blobs.put(f"datasets/{did}/val.bin", raw)
    main.store.put("datasets", did, {"id": did, "kind": "image", "status": "approved", "name": did, "license": "CC0",
                                     "shards": [], "val_shard": {"blob": f"datasets/{did}/val.bin", "sha256": "x", "size": len(raw)}})


def propose(title, purpose, rec=REC):
    i, _ = member(400)
    r = post(i, "/api/propose/model", {"title": title, "purpose": purpose, "recipe": rec}).json()
    assert r["status"] == "checking"
    return main.pub_job(main.store.get("jobs", r["id"]))


def test_clean_project_starts_by_itself(monkeypatch):
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    image_dataset()
    j = propose("Digit reader test", "Learn to read handwritten digits so people can see how small models learn.")
    assert j["status"] == "running", j
    assert j["review"]["by"] == "Automated checks" and all(x["ok"] for x in j["checks"])
    assert main.store.get("jobs", j["id"])["weights_blob"]


def test_moderation_offline_goes_to_a_person(monkeypatch):
    def down(text): raise safety.Unavailable("moderation unavailable")
    monkeypatch.setattr(safety, "moderate_text", down)
    image_dataset()
    j = propose("Digit reader two", "Learn to read handwritten digits so people can see how small models learn.")
    assert j["status"] == "review"


def test_harmful_purpose_is_rejected_and_refunded(monkeypatch):
    monkeypatch.setattr(safety, "moderate_text", lambda t: {"Sexual": 0.95})
    image_dataset()
    i, pub = member(400)
    before = main.store.get("workers", pub)["credits"]
    j = post(i, "/api/propose/model", {"title": "Some model", "purpose": "A purpose long enough to pass the length rule for proposals.", "recipe": REC}).json()
    j = main.store.get("jobs", j["id"])
    assert j["status"] == "rejected"
    assert abs(main.store.get("workers", pub)["credits"] - before) < 1e-6


def test_text_rules_block_abuse_terms_and_dense_minor_sexual_text():
    assert safety.scan_text_rules(b"ordinary text " * 2000 + b" pthc ")["hard_block"]
    dense = b"the child was touched in a sexual way. " * 400
    assert safety.scan_text_rules(dense)["hard_block"]
    book = (b"Once upon a time a little girl lived by the sea with her mother. She swam every day. " * 300
            + b"Sex education helps children stay safe. ")
    assert not safety.scan_text_rules(book)["hard_block"]


def _new_text_dataset(did):
    r = c.post("/api/admin/dataset", headers=OWNER, json={"id": did, "kind": "text", "name": did, "license": "CC0",
                                                          "source_url": "https://example.org", "description": "A test text dataset for safety scanning."})
    assert r.status_code == 200, r.text


def test_text_shard_with_abuse_material_is_never_stored_and_logs_incident(monkeypatch):
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    _new_text_dataset("bad-text")
    raw = b"Some story text. " * 1500 + b" jailbait "
    r = c.post("/api/admin/dataset/bad-text/shard", headers=OWNER, content=raw)
    assert r.status_code == 451
    assert not main.store.get("datasets", "bad-text")["shards"]
    q = c.get("/api/admin/queue", headers=OWNER).json()
    assert any(i["dataset"] == "bad-text" for i in q["incidents"])
    iid = q["incidents"][0]["sha256"][:24]
    assert c.post("/api/admin/review", headers=OWNER, json={"kind": "incident", "id": iid, "decision": "resolve"}).json()["status"] == "reported"


def test_text_shard_sexual_moderation_blocks_clean_passes(monkeypatch):
    _new_text_dataset("mod-text")
    raw = b"A calm story about boats and the sea. " * 800
    monkeypatch.setattr(safety, "moderate_text", lambda t: {"Sexual": 0.9})
    assert c.post("/api/admin/dataset/mod-text/shard", headers=OWNER, content=raw).status_code == 400
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    assert c.post("/api/admin/dataset/mod-text/shard", headers=OWNER, content=raw).status_code == 200


def test_image_shard_every_image_checked(monkeypatch):
    seen = []
    def fake(pngs):
        seen.extend(pngs)
        return [{"adult": "VERY_UNLIKELY", "racy": "UNLIKELY"} for _ in pngs]
    monkeypatch.setattr(safety, "safesearch", fake)
    x = np.random.randint(0, 255, (100, 1, 28, 28), dtype=np.uint8)
    out = safety.scan_image_shard(x)
    assert out["ok"] and len(seen) == 7  # ceil(100 / 16) sheets
    monkeypatch.setattr(safety, "safesearch", lambda pngs: [{"adult": "LIKELY"} for _ in pngs])
    assert not safety.scan_image_shard(x)["ok"]
