"""Pieces sized to each computer (DiLoCo-style): measured speed per key, steps within recipe
bounds, deadlines from the expected time, pay and merge weight by steps actually done, and
older apps that ignore the size still working."""
import json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
os.environ["OTEL_SDK_DISABLED"] = "true"
import pytest, torch
from hive_core import recipes, merge, weights
from app import main
from app.coordinator import Coordinator, LEASE_S, MIN_LEASE_S, PIECE_TARGET_S, TAB_TARGET_S
from test_trust_fixes import member, post
from test_trust_chain import _signed_step
import test_trust_chain


def _running_job(jid):
    """A running project whose dataset has one shard."""
    j = test_trust_chain._running_job(jid)
    ds = main.store.get("datasets", j["recipe"]["dataset"])
    ds["shards"] = [{"blob": ds["val_shard"]["blob"], "sha256": "s0", "size": ds["val_shard"]["size"]}]
    main.store.put("datasets", ds["id"], ds)
    return j

STORY = recipes.validate({"arch": "tiny-gpt", "config": {"n_layer": 4, "n_head": 4, "n_embd": 256, "block_size": 256},
                          "dataset": "x", "train": {"local_steps": 100}})


def job_of(recipe):
    return {"id": "sz", "recipe": recipe}


def worker(client="app", flops_s=None, overhead_s=5.0, gpu=False, cores=4):
    w = {"offer": {"cores": cores, "ram_gb": 8, "gpu": gpu, "vram_gb": 0, "disk_gb": 2, "client": client}}
    if flops_s:
        w["speed"] = {"flops_s": flops_s, "overhead_s": overhead_s, "n": 3}
    return w


# ---------- recipes ----------
def test_step_bounds_default_and_recipe_override():
    assert recipes.step_bounds(STORY) == (25, 400)
    r = recipes.validate({**STORY, "train": {**STORY["train"], "min_steps": 40, "max_steps": 150}})
    assert recipes.step_bounds(r) == (40, 150)
    with pytest.raises(recipes.RecipeError):
        recipes.validate({**STORY, "train": {**STORY["train"], "min_steps": 120}})  # above local_steps
    with pytest.raises(recipes.RecipeError):
        recipes.validate({**STORY, "train": {**STORY["train"], "max_steps": 900}})  # outside TRAIN_LIMITS
    assert "min_steps" not in recipes.validate(STORY)["train"]  # optional: old recipes unchanged


def test_credits_are_proportional_to_steps():
    per = recipes.task_credits(STORY, 400) / 400
    assert recipes.task_credits(STORY) == recipes.task_credits(STORY, 100)
    assert abs(recipes.task_credits(STORY, 100) / 100 - per) < 1e-4
    assert abs(recipes.task_credits(STORY, 25) / 25 - per) < 1e-4
    assert recipes.task_flops(STORY, 50) * 2 == recipes.task_flops(STORY, 100)


# ---------- sizing ----------
def test_fast_computer_gets_more_steps_slow_gets_fewer_both_near_the_target():
    co = main.coord
    per = recipes.step_flops(STORY)
    gpu = co.size_piece(job_of(STORY), worker(flops_s=per * 2.0))   # 2 steps/s
    lap = co.size_piece(job_of(STORY), worker(flops_s=per * 0.5))   # 0.5 steps/s
    assert gpu["steps"] > lap["steps"]
    assert abs(gpu["eta_s"] - PIECE_TARGET_S) <= 2 and abs(lap["eta_s"] - PIECE_TARGET_S) <= 2
    assert gpu["measured"] and MIN_LEASE_S <= lap["lease_s"] <= LEASE_S
    assert lap["lease_s"] >= 3 * lap["eta_s"] - 1  # slack for pauses


def test_steps_stay_inside_the_recipe_bounds_and_slow_pieces_get_more_time():
    co, per = main.coord, recipes.step_flops(STORY)
    huge = co.size_piece(job_of(STORY), worker(flops_s=per * 1000))
    tiny = co.size_piece(job_of(STORY), worker(client="tab", flops_s=per * 0.02))
    assert huge["steps"] == 400 and tiny["steps"] == 25
    assert tiny["eta_s"] > TAB_TARGET_S and tiny["lease_s"] == LEASE_S  # min steps on a very slow phone: capped at LEASE_S
    assert MIN_LEASE_S <= huge["lease_s"] <= MIN_LEASE_S + 10  # fast pieces: expected time + 5 min of slack


def test_tabs_get_a_shorter_target_than_apps():
    co, per = main.coord, recipes.step_flops(STORY)
    app = co.size_piece(job_of(STORY), worker("app", flops_s=per * 0.4))
    tab = co.size_piece(job_of(STORY), worker("tab", flops_s=per * 0.4))
    assert tab["steps"] < app["steps"] and abs(tab["eta_s"] - TAB_TARGET_S) <= 2


def test_unmeasured_key_uses_a_cautious_guess_and_the_old_deadline():
    co = main.coord
    s = co.size_piece(job_of(STORY), worker("tab"))
    assert not s["measured"] and s["lease_s"] == LEASE_S
    lo, hi = recipes.step_bounds(STORY)
    assert lo <= s["steps"] <= hi
    assert co.size_piece(job_of(STORY), worker("app", gpu=True))["steps"] > s["steps"]


def test_old_app_gets_the_recipe_steps_and_the_old_deadline():
    s = main.coord.size_piece(job_of(STORY), worker(flops_s=recipes.step_flops(STORY) * 3), sized=False)
    assert s["steps"] == 100 and s["lease_s"] == LEASE_S


# ---------- reported steps ----------
def test_done_steps_trusts_reports_only_up_to_the_lease():
    d = Coordinator.done_steps
    assert d({"steps": 60}, STORY, {"steps": 60}) == 60
    assert d({"steps": 60}, STORY, {"steps": 100}) == 60       # more than leased: bounded
    assert d({"steps": 60}, STORY, {"steps": 30}) == 30        # stopped early: pay what was done
    assert d({"steps": 60}, STORY, {}) == 60                   # nothing reported: what was leased
    assert d({}, STORY, {"steps": 100}) == 100                 # lease from before sizing: the recipe's
    assert d({"steps": 60}, STORY, {"steps": "lots"}) == 60
    assert d({"steps": 60}, STORY, {"steps": -5}) == 60


# ---------- end to end ----------
def _ask(ident, jid, **body):
    others = [j["id"] for j in main.store.all("jobs") if j["id"] != jid]  # only this test's project
    r = post(ident, "/api/worker/task", {"ram_gb": 4, "skip_jobs": others, **body}).json()
    return json.loads(r["task"]) if r.get("task") else None


def test_sized_piece_end_to_end_pays_by_steps_and_learns_the_speed():
    j = _running_job("sized-e2e")
    ident, pub = member()
    post(ident, "/api/worker/hello", {"offer": {"cores": 2, "ram_gb": 4, "client": "tab"}})
    first = _ask(ident, j["id"], sizing=1)
    assert first and first["job_id"] == j["id"] and not first["speed_measured"]
    assert first["credits"] == recipes.task_credits(j["recipe"], first["steps"])
    lease = main.coord.st(j["id"]).leases[first["task_id"]]
    assert lease["steps"] == first["steps"] and lease["issued"] <= time.time() + 0.01
    lease["issued"] -= 20  # it took 20 s, 15 of them training
    raw = weights.dump(_signed_step(j, -0.05))
    ok, why, credits = main.coord.submit(first["task_id"], pub, raw, {"steps": first["steps"], "seconds": 15})
    assert ok, why
    assert credits == recipes.task_credits(j["recipe"], first["steps"])
    sp = main.store.get("workers", pub)["speed"]
    assert sp["n"] == 1 and 4 < sp["overhead_s"] < 6
    want = first["steps"] * recipes.step_flops(j["recipe"]) / 15
    assert abs(sp["flops_s"] - want) <= 0.001 * want
    upd = main.coord.st(j["id"]).updates
    assert not upd or upd[-1]["steps"] == first["steps"]  # (the round may have merged already)
    j = main.store.get("jobs", j["id"])
    assert j["unit_norms"] and "norms" not in j


def test_time_held_paused_is_not_counted_as_slowness():
    """Local smoke test: a tab left in the background (paused) for 3 of its 5 minutes was measured
    7x too slow and its next piece came out a quarter of the right size. Clients now report the
    paused time (paused_s) and leave it out of "seconds"; the server leaves it out of the wall time."""
    ident, pub = member()
    post(ident, "/api/worker/hello", {"offer": {"cores": 2, "ram_gb": 4, "client": "tab"}})
    rec = _running_job("sized-paused")["recipe"]
    now = time.time()
    lease = {"issued": now - 300}
    main.coord.note_speed(pub, rec, 100, lease, {"seconds": 100, "paused_s": 190}, now=now)
    sp = main.store.get("workers", pub)["speed"]
    assert abs(sp["flops_s"] - 100 * recipes.step_flops(rec) / 100) <= 0.001 * sp["flops_s"]
    assert 9 < sp["overhead_s"] < 11  # 300 - 190 paused - 100 training
    ident2, pub2 = member()  # a bogus paused_s can't turn training time into nothing
    post(ident2, "/api/worker/hello", {"offer": {"cores": 2, "ram_gb": 4}})
    main.coord.note_speed(pub2, rec, 100, lease, {"seconds": 100, "paused_s": 1e9}, now=now)
    sp2 = main.store.get("workers", pub2)["speed"]
    assert sp2["overhead_s"] == 0 and abs(sp2["flops_s"] - sp["flops_s"]) <= 0.001 * sp["flops_s"]


def test_measured_speed_sizes_the_next_piece_and_its_deadline():
    j = _running_job("sized-next")
    ident, pub = member()
    post(ident, "/api/worker/hello", {"offer": {"cores": 2, "ram_gb": 4}})
    w = main.store.get("workers", pub)
    w["speed"] = {"flops_s": recipes.step_flops(j["recipe"]) * 0.1, "overhead_s": 10, "n": 4}  # 0.1 steps/s
    main.store.put("workers", pub, w)
    t = _ask(ident, j["id"], sizing=1)
    lo, hi = recipes.step_bounds(j["recipe"])
    assert t["speed_measured"] and t["steps"] == max(lo, min(hi, int((PIECE_TARGET_S - 10) * 0.1)))
    assert abs(t["eta_s"] - (10 + t["steps"] / 0.1)) <= 1
    assert t["expires"] - time.time() <= LEASE_S + 2


def test_old_app_ignoring_the_size_still_works_and_is_paid_what_it_was_leased():
    j = _running_job("sized-old")
    ident, pub = member()
    w = main.store.get("workers", pub)
    w["speed"] = {"flops_s": recipes.step_flops(j["recipe"]) * 50, "overhead_s": 1, "n": 4}  # fast: sized would be 40
    main.store.put("workers", pub, w)
    t = _ask(ident, j["id"])  # no "sizing": an app from before
    steps = j["recipe"]["train"]["local_steps"]
    assert t["steps"] == steps and t["credits"] == recipes.task_credits(j["recipe"])
    assert t["expires"] - time.time() > LEASE_S - 5
    raw = weights.dump(_signed_step(j, -0.05))
    ok, why, credits = main.coord.submit(t["task_id"], pub, raw, {"steps": steps * 3, "seconds": 2})  # claims more
    assert ok, why
    assert credits == recipes.task_credits(j["recipe"], steps)


# ---------- merge ----------
def _ups(vals, steps=None):
    return [{"delta": {"w": torch.tensor(v, dtype=torch.float32)}, "pub": f"p{i}",
             **({"steps": steps[i]} if steps else {})} for i, v in enumerate(vals)]


def test_merge_weights_pieces_by_steps():
    avg, info = merge.aggregate(_ups([[4.0], [1.0]], steps=[300, 100]))  # 2 pieces: plain weighted mean
    assert info["method"] == "mean" and torch.allclose(avg["w"], torch.tensor([3.25]))
    eq, _ = merge.aggregate(_ups([[4.0], [1.0]]))
    assert torch.allclose(eq["w"], torch.tensor([2.5]))  # no steps: every piece counts 1, as before


def test_one_piece_cannot_outweigh_the_round():
    _, info = merge.aggregate(_ups([[1.0], [1.0], [1.0], [1.0]], steps=[10, 10, 10, 400]))
    assert info["weights"] == [10, 10, 10, merge.WEIGHT_CAP * 10]


def test_long_honest_piece_is_not_clipped_but_a_huge_one_is():
    # sizes grow ~like sqrt(steps): a 400-step piece 4x the size of 25-step pieces is normal
    vals = [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [4.0, 0.0], [1000.0, 0.0]]
    avg, info = merge.aggregate(_ups(vals, steps=[25, 25, 25, 400, 25]))
    assert info["clip"][3] == 1.0 and info["clip"][4] < 0.01
    raw, rinfo = merge.aggregate(_ups(vals, steps=[25, 25, 25, 400, 25]), norm_exp=0.0)
    assert rinfo["clip"][3] < 1.0  # comparing raw sizes would have clipped the honest long piece
    assert float(avg["w"].abs().max()) < 3


def test_weighted_trimmed_mean_with_equal_steps_matches_the_plain_trimmed_mean():
    vals = [[1.0, -1.0], [1.1, -1.1], [0.9, -0.9], [1.0, -1.0], [-50.0, 50.0], [1.2, -0.8]]
    a, ia = merge.aggregate(_ups(vals), clip_mult=1e9)
    b, ib = merge.aggregate(_ups(vals, steps=[50] * 6), clip_mult=1e9)
    assert ia["method"] == ib["method"] == "trimmed-mean" and torch.allclose(a["w"], b["w"], atol=1e-6)


def test_weighted_trimmed_mean_still_drops_an_attacker_and_leans_to_long_pieces():
    vals = [[1.0], [1.0], [2.0], [2.0], [-50.0]]
    avg, info = merge.aggregate(_ups(vals, steps=[20, 20, 80, 80, 20]), clip_mult=1e9)
    assert info["method"] == "trimmed-mean"
    assert 1.5 < float(avg["w"]) <= 2.0  # the attacker is trimmed; long pieces count more than short
