"""Byzantine-robust merge and the outer optimiser (core/hive_core/merge.py), plus the
coordinator keeping each update and lowering trust for keys that keep getting clipped."""
import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
os.environ["OTEL_SDK_DISABLED"] = "true"
import torch
from hive_core import merge, delta_codec, weights


def ups(vals, pub="p"):
    return [{"delta": {"w": torch.tensor(v, dtype=torch.float32)}, "pub": f"{pub}{i}"} for i, v in enumerate(vals)]


def test_few_updates_fall_back_to_plain_mean():
    avg, info = merge.aggregate(ups([[1.0, 2.0], [3.0, 4.0]]))
    assert info["method"] == "mean" and torch.allclose(avg["w"], torch.tensor([2.0, 3.0]))


def test_huge_update_is_clipped_to_a_multiple_of_the_median():
    avg, info = merge.aggregate(ups([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1000.0, 0.0]]))
    assert info["method"] == "clipped-mean"
    assert info["clip"][:3] == [1.0, 1.0, 1.0] and info["clip"][3] < 0.01
    med = info["median"]
    assert abs(1000.0 * info["clip"][3] - merge.CLIP_MULT * med) < 0.06
    assert float(avg["w"].abs().max()) < 2.0  # the attacker no longer dominates


def test_trimmed_mean_drops_the_extremes_per_coordinate():
    vals = [[1.0, -1.0], [1.1, -1.1], [0.9, -0.9], [1.0, -1.0], [-50.0, 50.0]]
    avg, info = merge.aggregate(ups(vals), clip_mult=1e9)  # no clipping: test trimming alone
    assert info["method"] == "trimmed-mean"
    assert torch.allclose(avg["w"], torch.tensor([1.0, -1.0]), atol=0.05)
    plain, _ = merge.aggregate(ups(vals), robust=False)
    assert float(plain["w"][0]) < -8  # the plain mean is wrecked by one bad update


def test_merge_is_deterministic_and_order_of_keys_is_stable():
    torch.manual_seed(0)
    u = [{"delta": {"a": torch.randn(50), "b": torch.randn(3, 4)}, "pub": str(i)} for i in range(7)]
    a1, i1 = merge.aggregate(u)
    a2, i2 = merge.aggregate(u)
    assert i1 == i2 and all(torch.equal(a1[k], a2[k]) for k in a1)


def test_legacy_running_sum_is_a_weighted_plain_mean():
    u = ups([[2.0], [4.0]]) + [{"delta": {"w": torch.tensor([30.0])}, "pub": None, "weight": 10}]
    avg, info = merge.aggregate(u)
    assert info["method"] == "mean" and torch.allclose(avg["w"], torch.tensor([36.0 / 12]))


def test_outer_step_fixed_matches_classic_nesterov():
    sd, d = {"w": torch.zeros(2)}, {"w": torch.tensor([1.0, -1.0])}
    new, mom, _ = merge.outer_step(sd, d, {}, {"mode": "fixed", "lr": 0.7, "momentum": 0.9})
    assert torch.allclose(new["w"], torch.tensor([1.33, -1.33])) and torch.allclose(mom["w"], torch.tensor([-1.0, 1.0]))


def test_adaptive_outer_step_never_loses_to_the_plain_average():
    target = torch.tensor([1.0, 1.0])
    score = lambda s: float(((s["w"] - target) ** 2).sum())
    sd = {"w": torch.tensor([0.5, 0.5])}
    stale_mom = {"w": torch.tensor([5.0, 5.0])}  # momentum pointing away from the target
    new, mom, info = merge.outer_step(sd, {"w": torch.tensor([0.5, 0.5])}, stale_mom, score=score)
    assert info["chose"] == "average" and mom == {} and score(new) < 1e-9
    # when momentum points the right way it is used
    new, mom, info = merge.outer_step({"w": torch.zeros(2)}, {"w": torch.tensor([0.3, 0.3])}, {"w": torch.tensor([-0.3, -0.3])}, score=score)
    assert info["chose"].startswith("nesterov") and score(new) < score({"w": torch.tensor([0.3, 0.3])})


# ---------- coordinator integration ----------
from test_trust_fixes import main, member
from test_safety import image_dataset, REC


def _job(jid, upr):
    image_dataset("digits-" + jid)
    j = {"id": jid, "title": jid, "status": "review", "kind": "commons",
         "recipe": {**REC, "dataset": "digits-" + jid, "train": {**REC["train"], "rounds": 50, "updates_per_round": upr}},
         "round": 0, "history": []}
    main.store.put("jobs", jid, j)
    main.coord.start_job(j)
    return main.store.get("jobs", jid)


def _honest(base, scale=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(v.shape, generator=g) * scale for k, v in weights.state(base).items() if v.is_floating_point()}


def test_coordinator_merges_kept_updates_robustly_and_flags_repeat_clipping():
    j = _job("robust-merge", 5)
    _, bad = member()
    for rnd in range(3):
        j = main.store.get("jobs", j["id"])
        st = main.coord.st(j["id"])
        base = main.coord.base_model(j)
        for i in range(5):
            pub = bad if i == 4 else f"honest{i}"
            d = _honest(base, seed=rnd * 10 + i)
            if i == 4:
                d = {k: v * 50 for k, v in d.items()}
            blob = f"jobs/{j['id']}/upd/r{j['round']}-t{i}.safetensors"
            main.coord.b.put(blob, delta_codec.encode(d)[0] if i % 2 else weights.dump(d, half=True))  # both formats
            st.updates.append({"blob": blob, "pub": pub, "norm": 0})
            st.count += 1
        main.coord.merge(j)
        j = main.store.get("jobs", j["id"])
        assert j["history"][-1]["merge"] == "trimmed-mean" and j["history"][-1]["updates"] == 5
        assert not main.coord.b.list(f"jobs/{j['id']}/upd"), "update blobs are cleaned up after the merge"
    w = main.store.get("workers", bad)
    assert w.get("heavy_clips") == 1 and 0 in w.get("recent", []), w
    assert main.store.get("workers", "honest0") is None  # only existing keys get a record


def test_partial_round_survives_a_restart():
    j = _job("robust-restart", 4)
    st = main.coord.st(j["id"])
    base = main.coord.base_model(j)
    blob = f"jobs/{j['id']}/upd/r0-x.safetensors"
    main.coord.b.put(blob, delta_codec.encode(_honest(base))[0])
    st.updates.append({"blob": blob, "pub": "x", "norm": 0.1}); st.count = 1
    j["partial"] = {"round": 0, "count": 1, "updates": list(st.updates)}
    main.store.put("jobs", j["id"], j)
    del main.coord.state[j["id"]]
    st2 = main.coord.st(j["id"])
    assert st2.count == 1 and st2.updates[0]["blob"] == blob
