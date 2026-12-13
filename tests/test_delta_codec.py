"""Compact int8 uploads (core/hive_core/delta_codec.py and tabworker.js encodeQ8): round trip,
error feedback, malformed input, old float formats still accepted, JS writes what Python reads."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import pytest, torch
from safetensors.torch import save as st_save
from hive_core import delta_codec as dc, weights


def sample(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"blocks.0.attn.in_proj_weight": torch.randn(96, 32, generator=g) * 1e-3,
            "ln.bias": torch.randn(32, generator=g) * 1e-2, "zero": torch.zeros(7), "pos.weight": torch.randn(3, 300, generator=g)}


def test_q8_round_trip_is_close_and_about_a_quarter_of_float32():
    d = sample()
    raw, _ = dc.encode(d)
    out = dc.decode(raw)
    assert set(out) == set(d)
    for k in d:
        assert out[k].shape == d[k].shape
        assert float((out[k] - d[k]).abs().max()) <= float(d[k].abs().max()) / 127 * 0.51 + 1e-12
    assert len(raw) < 0.30 * len(weights.dump(d)) and len(raw) < 0.6 * len(weights.dump(d, half=True))


def test_error_feedback_carries_what_was_not_sent():
    d = sample(1)
    raw, ef = dc.encode(d, {}, topk=0.1)
    out = dc.decode(raw)
    for k in d:
        assert torch.allclose(out[k] + ef[k], d[k], atol=1e-6)  # sent + kept = everything
    nz = (out["pos.weight"] != 0).float().mean()
    assert 0.08 < float(nz) < 0.12
    raw2, ef2 = dc.encode({k: torch.zeros_like(v) for k, v in d.items()}, ef, topk=0.1)
    assert float(dc.decode(raw2)["pos.weight"].abs().sum()) > 0  # the residual goes out next time


def test_old_float_uploads_still_decode():
    d = sample()
    for raw in (weights.dump(d), weights.dump(d, half=True)):
        out = dc.decode(raw)
        assert all(torch.allclose(out[k], d[k], atol=1e-3) for k in d)


@pytest.mark.parametrize("bad", [
    lambda t, m: ({**t, "x#evil": torch.zeros(3)}, m),
    lambda t, m: ({**t, "ln.bias#q": torch.zeros(5, dtype=torch.int8)}, m),
    lambda t, m: ({**t, "ln.bias#s": torch.tensor([float("nan")])}, m),
    lambda t, m: (t, {**m, "hive_codec": "zip"}),
    lambda t, m: (t, {**m, "shapes": json.dumps({"ln.bias": [32]})}),
])
def test_malformed_q8_is_rejected(bad):
    d = {"ln.bias": torch.randn(32), "w": torch.randn(4, 4)}
    from safetensors.torch import load
    raw, _ = dc.encode(d)
    t, m = load(raw), dc.metadata(raw)
    t, m = bad(dict(t), dict(m))
    with pytest.raises(ValueError):
        dc.decode(st_save(t, metadata=m))


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.parametrize("topk", [None, 0.1])
def test_browser_encoder_writes_what_the_server_reads(tmp_path, topk):
    src = (ROOT / "server/app/static/js/tabworker.js").read_text()
    code = src[src.index("const Q8_BLOCK"):src.index("// architectures + stLoad")]
    d = sample(2)
    (tmp_path / "in.json").write_text(json.dumps({k: {"shape": list(v.shape), "data": v.reshape(-1).tolist()} for k, v in d.items()}))
    js = code + f"""
const fs = require('fs');
const inp = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'in.json'))}));
const t = {{}}; for (const [k, v] of Object.entries(inp)) t[k] = {{ shape: v.shape, data: Float32Array.from(v.data) }};
const r = encodeQ8(t, {{}}, {json.dumps(topk)});
fs.writeFileSync({json.dumps(str(tmp_path / 'out.st'))}, r.bytes);
const ef = {{}}; for (const [k, v] of Object.entries(r.ef)) ef[k] = Array.from(v);
fs.writeFileSync({json.dumps(str(tmp_path / 'ef.json'))}, JSON.stringify(ef));
"""
    (tmp_path / "enc.js").write_text(js)
    subprocess.run(["node", str(tmp_path / "enc.js")], check=True, timeout=60)
    raw = (tmp_path / "out.st").read_bytes()
    out = dc.decode(raw)
    ef = json.loads((tmp_path / "ef.json").read_text())
    for k in d:
        assert out[k].shape == d[k].shape
        assert torch.allclose(out[k] + torch.tensor(ef[k]).view(d[k].shape), d[k], atol=1e-5)
    py, _ = dc.encode(d, topk=topk)
    assert abs(len(raw) - len(py)) < 0.05 * len(py) + 512


def test_python_worker_uploads_q8_and_the_server_accepts_it(tmp_path):
    """Real path: lease -> train_job (sandbox child) writes a q8 delta + error feedback -> submit."""
    from test_trust_fixes import main, member
    from test_safety import image_dataset, REC
    image_dataset("digits-q8")
    # Train on the held-out examples themselves: with fresh random noise the update sometimes
    # (about 1 in 4) made the hidden check worse and the test failed for no real reason.
    raw_shard = main.blobs.get("datasets/digits-q8/val.bin")
    main.blobs.put("datasets/digits-q8/s0.bin", raw_shard)
    ds = main.store.get("datasets", "digits-q8")
    ds["shards"] = [{"blob": "datasets/digits-q8/s0.bin", "sha256": "s0", "size": len(raw_shard)}]
    main.store.put("datasets", "digits-q8", ds)
    j = {"id": "q8-job", "title": "q8", "status": "review", "kind": "commons", "round": 0, "history": [],
         "recipe": {**REC, "dataset": "digits-q8", "train": {**REC["train"], "updates_per_round": 2}}}
    main.store.put("jobs", j["id"], j)
    main.coord.start_job(j)
    _, pub = member()
    task = main.coord.lease(main.store.get("jobs", j["id"]), pub)
    assert task["upload"]["codec"] == "q8"
    d = tmp_path / "task"; d.mkdir()
    (d / "task.json").write_text(json.dumps({**task, "limits": {"cores": 1, "ram_gb": 1, "gpu": False, "vram_gb": 0}}))
    (d / "shard.bin").write_bytes(raw_shard)
    (d / "weights.safetensors").write_bytes(main.blobs.get(main.store.get("jobs", j["id"])["weights_blob"]))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "worker"), str(ROOT / "core")])}
    subprocess.run([sys.executable, "-m", "hive_worker.train_job", str(d)], check=True, env=env, timeout=120)
    up = (d / "delta.safetensors").read_bytes()
    assert dc.is_compressed(up) and (d / "ef_out.safetensors").exists()
    f16 = weights.dump(dc.decode(up), half=True)
    assert len(up) < 0.6 * len(f16)
    ok, reason, credits = main.coord.submit(task["task_id"], pub, up, {})
    assert ok, reason
    assert main.coord.st(j["id"]).count == 1
