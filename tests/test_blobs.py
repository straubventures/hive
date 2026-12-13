"""Content-addressed downloads: /blobs/<sha256>, optional signed URLs, worker verify + cache + fallback."""
import json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "worker"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import pytest
from hive_core.signing import sha256
from app import main
from test_trust_fixes import c, member, post


def put_blob(name, data):
    main.blobs.put(name, data)
    return sha256(data)


def fake_task(wname, wsha, sname, ssha):
    return {"task_id": "t", "weights": {"sha256": wsha, "url": f"/api/blob/{wname}"},
            "shard": {"sha256": ssha, "url": f"/api/blob/{sname}", "size": 3}}


# ---------------- server ----------------
def test_task_names_blobs_by_hash_and_blobs_endpoint_serves_them_immutable():
    w = put_blob("jobs/cas-a/round-0.safetensors", b"weights-a" * 100)
    s = put_blob("datasets/cas-d/0.bin", b"shard-a" * 100)
    t = main.add_blob_src(fake_task("jobs/cas-a/round-0.safetensors", w, "datasets/cas-d/0.bin", s))
    assert t["weights"]["src"] == f"/blobs/{w}" and t["shard"]["src"] == f"/blobs/{s}"
    assert t["weights"]["url"] == "/api/blob/jobs/cas-a/round-0.safetensors"  # old apps keep using this
    r = c.get(f"/blobs/{w}")
    assert r.status_code == 200 and r.content == b"weights-a" * 100
    assert "immutable" in r.headers["cache-control"] and "public" in r.headers["cache-control"]
    assert c.get("/blobs/" + "0" * 64).status_code == 404
    assert c.get("/blobs/not-a-hash").status_code == 404


def test_blobs_endpoint_finds_hashes_from_the_store_after_a_restart():
    s = put_blob("datasets/cas-idx/0.bin", b"indexed shard" * 50)
    main.store.put("datasets", "cas-idx", {"id": "cas-idx", "kind": "text", "status": "approved",
                                           "shards": [{"blob": "datasets/cas-idx/0.bin", "sha256": s, "size": 650}]})
    main._blob_names.clear()
    assert c.get(f"/blobs/{s}").content == b"indexed shard" * 50


def test_blobs_endpoint_never_serves_bytes_that_do_not_match_the_hash():
    w = put_blob("jobs/cas-b/weights.safetensors", b"old weights")
    main.add_blob_src(fake_task("jobs/cas-b/weights.safetensors", w, "jobs/cas-b/weights.safetensors", w))
    main.blobs.put("jobs/cas-b/weights.safetensors", b"new weights")  # name reused for a later round
    r = c.get(f"/blobs/{w}")
    assert r.status_code == 404 and "immutable" not in r.headers.get("cache-control", "")


def test_signed_urls_only_when_switched_on_and_fall_back_when_signing_fails(monkeypatch):
    w = put_blob("jobs/cas-c/round-0.safetensors", b"w" * 64)
    task = lambda: fake_task("jobs/cas-c/round-0.safetensors", w, "jobs/cas-c/round-0.safetensors", w)
    calls = []
    monkeypatch.setattr(main.blobs, "signed_url", lambda name, ttl: calls.append(name) or f"https://storage.googleapis.com/b/{name}?X-Goog-Signature=x", raising=False)
    assert main.add_blob_src(task())["weights"]["src"].startswith("/blobs/")  # default off
    monkeypatch.setattr(main, "SIGNED_URLS", True)
    main._signed.clear()
    t = main.add_blob_src(task())
    assert t["weights"]["src"].startswith("https://storage.googleapis.com/") and t["weights"]["url"].startswith("/api/blob/")
    main.add_blob_src(task())
    assert len(calls) == 1  # reused while fresh
    def broken(name, ttl): raise PermissionError("iam.serviceAccounts.signBlob denied")
    monkeypatch.setattr(main.blobs, "signed_url", broken, raising=False)
    main._signed.clear()
    assert main.add_blob_src(task())["weights"]["src"] == f"/blobs/{w}"


def test_task_endpoint_signs_the_src_links(monkeypatch):
    w = put_blob("jobs/cas-e/round-0.safetensors", b"e" * 99)
    monkeypatch.setattr(main.coord, "pick_job", lambda *a, **k: {"id": "cas-e"})
    monkeypatch.setattr(main.coord, "lease", lambda j, pub: fake_task("jobs/cas-e/round-0.safetensors", w, "jobs/cas-e/round-0.safetensors", w))
    i, _ = member()
    r = post(i, "/api/worker/task", {"ram_gb": 2}).json()
    t = json.loads(r["task"])
    assert t["weights"]["src"] == f"/blobs/{w}"
    from hive_core import signing
    assert signing.verify(main.SERVER_PUB, r["task"].encode(), r["sig"])


# ---------------- Python worker ----------------
@pytest.fixture
def worker(tmp_path, monkeypatch):
    from hive_worker import config, runner
    home = tmp_path / "hive"
    for k, v in {"HOME": home, "CACHE": home / "cache", "KEYFILE": home / "identity.key",
                 "SETTINGS": home / "settings.json", "STATE": home / "state.json"}.items():
        monkeypatch.setattr(config, k, v)
    w = runner.Worker()
    w.served, w.calls = {}, []

    def download(url):
        w.calls.append(url)
        v = w.served.get(url)
        if isinstance(v, Exception) or v is None:
            raise v or RuntimeError("404")
        return v
    w.download = download
    return w


def test_worker_refuses_a_blob_whose_hash_does_not_match(worker, tmp_path):
    good = b"real weights"
    worker.served = {"https://fast/x": b"tampered", "/api/blob/jobs/x/w": b"also tampered"}
    with pytest.raises(RuntimeError, match="did not match"):
        worker.fetch("/api/blob/jobs/x/w", sha256(good), tmp_path / "out", "https://fast/x")
    assert not (tmp_path / "out").exists()
    assert not (worker.cache_dir() / sha256(good)).exists()


def test_worker_falls_back_to_the_server_when_the_fast_link_fails(worker, tmp_path):
    data = b"shard bytes" * 10
    worker.served = {"https://fast/expired": RuntimeError("403 expired"), "/api/blob/datasets/d/0.bin": data}
    assert worker.fetch("/api/blob/datasets/d/0.bin", sha256(data), tmp_path / "a", "https://fast/expired") == "server"
    assert (tmp_path / "a").read_bytes() == data
    # a fast link that serves the wrong bytes also falls back
    data2 = b"other shard"
    worker.served = {"/blobs/" + sha256(data2): b"wrong", "/api/blob/datasets/d/1.bin": data2}
    assert worker.fetch("/api/blob/datasets/d/1.bin", sha256(data2), tmp_path / "b", "/blobs/" + sha256(data2)) == "server"
    # and a working fast link is used first
    data3 = b"third"
    worker.served = {"https://fast/ok": data3}
    assert worker.fetch("/api/blob/never", sha256(data3), tmp_path / "c", "https://fast/ok") == "fast"
    assert worker.calls[-1] == "https://fast/ok"


def test_worker_cache_hit_avoids_a_second_download(worker, tmp_path):
    data = b"weights" * 100
    worker.served = {"/blobs/h": data}
    assert worker.fetch("/api/blob/x", sha256(data), tmp_path / "1", "/blobs/h") == "fast"
    n = len(worker.calls)
    assert worker.fetch("/api/blob/x", sha256(data), tmp_path / "2", "/blobs/h") == "cache"
    assert len(worker.calls) == n and (tmp_path / "2").read_bytes() == data
    # a corrupted cache file is thrown away and downloaded again
    (worker.cache_dir() / sha256(data)).write_bytes(b"bit rot")
    assert worker.fetch("/api/blob/x", sha256(data), tmp_path / "3", "/blobs/h") == "fast"


def test_worker_cache_evicts_least_recently_used(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("HIVE_CACHE_GB", str(2500 / 1e9))  # room for two 1000-byte blobs
    blobs = {n: bytes([n]) * 1000 for n in range(3)}
    worker.served = {f"/b/{n}": v for n, v in blobs.items()}
    for n in (0, 1):
        worker.fetch(f"/b/{n}", sha256(blobs[n]), tmp_path / "o")
    old = time.time() - 100
    os.utime(worker.cache_dir() / sha256(blobs[1]), (old, old))  # 1 is now the least recently used
    worker.fetch("/b/0", sha256(blobs[0]), tmp_path / "o")  # cache hit refreshes 0
    worker.fetch("/b/2", sha256(blobs[2]), tmp_path / "o")
    left = {p.name for p in worker.cache_dir().iterdir()}
    assert left == {sha256(blobs[0]), sha256(blobs[2])}
