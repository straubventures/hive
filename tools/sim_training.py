"""Small, deterministic local simulation of Hive's distributed training.

Several simulated workers train a tiny GPT on TinyStories-style text exactly like
worker/hive_worker/train_job.py does (fresh AdamW, warm-up, clipping), the deltas
optionally go through the upload codec (hive_core.delta_codec), and the server-side
merge (hive_core.merge) produces the next round. For every round it prints the
merged model's held-out loss next to the best single accepted update's, so you can
see whether merged rounds keep up with the best updates.

    .venv/bin/python tools/sim_training.py                 # compare outer optimisers
    .venv/bin/python tools/sim_training.py --codec         # compare upload formats
    .venv/bin/python tools/sim_training.py --byzantine     # one attacker among the workers
    .venv/bin/python tools/sim_training.py --fleet         # mixed fast/slow fleet: fixed vs sized pieces
    .venv/bin/python tools/sim_training.py --norms         # how a delta's size grows with local steps

Text: the first two tinystories shards in server/.data if present, else a built-in
synthetic story generator (so it runs anywhere). Everything is seeded; two runs give
the same numbers on the same machine."""
import argparse, math, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core")]
import torch
from hive_core import models, data, merge, delta_codec, weights

torch.set_num_threads(4)


def corpus():
    shards = sorted((ROOT / "server/.data/blobs/datasets/tinystories").glob("*.bin"))
    if len(shards) >= 2:
        return shards[0].read_bytes()[:600_000], shards[1].read_bytes()[:200_000]
    rnd = random.Random(0)
    names, things = ["Lily", "Tom", "Sam", "Mia", "Ben"], ["ball", "cat", "tree", "cake", "boat", "dog"]
    def story():
        n, t = rnd.choice(names), rnd.choice(things)
        return (f"Once upon a time, there was a little {rnd.choice(['girl', 'boy'])} named {n}. {n} loved the {t}. "
                f"One day, the {t} was {rnd.choice(['lost', 'sad', 'big', 'red'])}. {n} said, \"I will help!\" "
                f"They played all day and were very happy. The end.\n")
    txt = "".join(story() for _ in range(6000)).encode()
    return txt[:len(txt) * 3 // 4], txt[len(txt) * 3 // 4:]


RECIPE = {"arch": "tiny-gpt", "config": {"n_layer": 2, "n_head": 4, "n_embd": 96, "block_size": 64},
          "train": {"lr": 1e-3, "batch_size": 16, "local_steps": 40, "updates_per_round": 4}}


def local_train(base_sd, shard, seed, tr):
    """Mirror of train_job.main's loop."""
    m = models.build(RECIPE["arch"], RECIPE["config"])
    m.load_state_dict(base_sd, strict=False)
    m.train()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=tr["lr"], weight_decay=0.01, betas=(0.9, 0.95))
    n = tr["local_steps"]
    for step in range(n):
        for g in opt.param_groups:
            g["lr"] = tr["lr"] * min(1.0, (step + 1) / max(1, n // 10))
        loss = m.loss(shard.batch(tr["batch_size"], gen, "cpu"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    after = weights.state(m)
    return {k: after[k].float() - base_sd[k].float() for k in base_sd if after[k].is_floating_point()}


@torch.no_grad()
def vloss(sd, vb):
    m = models.build(RECIPE["arch"], RECIPE["config"])
    m.load_state_dict(sd, strict=False)
    m.eval()
    return sum(float(m.loss(b)) for b in vb) / len(vb)


def run(rounds, workers, outer, codec=None, byzantine=False, seed=0, quiet=False):
    train_txt, val_txt = corpus()
    T = RECIPE["config"]["block_size"]
    pieces = [data.TextShard(train_txt[i * 50_000:(i + 1) * 50_000], T) for i in range(12)]
    vs = data.TextShard(val_txt, T)
    g = torch.Generator().manual_seed(1234)
    vb = [vs.batch(32, g, "cpu") for _ in range(4)]  # 128 held-out windows, for reporting
    check = [vs.batch(16, torch.Generator().manual_seed(1), "cpu")]  # the server's 16-example check batch
    torch.manual_seed(seed)
    sd = {k: v.clone() for k, v in weights.state(models.build(RECIPE["arch"], RECIPE["config"])).items()}
    mom, ef = {}, [dict() for _ in range(workers)]
    tr = RECIPE["train"]
    hist, up_bytes, f16_bytes, cursor = [], 0, 0, 0
    for r in range(rounds):
        base_v = vloss(sd, vb)
        ups, best = [], math.inf
        for w in range(workers):
            d = local_train(sd, pieces[cursor % len(pieces)], seed * 1000 + r * 37 + w, tr)
            cursor += 1
            if byzantine and w == 0:
                d = {k: v.neg() * 8 for k, v in d.items()}  # sign-flipped and scaled
            f16_bytes += len(weights.dump(d, half=True))
            if codec is not None:
                raw, ef[w] = delta_codec.encode(d, ef[w] if codec.get("ef") else None, topk=codec.get("topk"))
                up_bytes += len(raw)
                d = delta_codec.decode(raw)
            else:
                up_bytes += len(weights.dump(d, half=True))
            v = vloss({k: sd[k] + d.get(k, 0) for k in sd}, vb)
            cb, cv = vloss(sd, check), vloss({k: sd[k] + d.get(k, 0) for k in sd}, check)
            if byzantine and w == 0 or cv <= cb * 1.03 + 0.12:  # attacker passes the check by luck
                ups.append({"delta": d, "pub": f"w{w}"})
                if not (byzantine and w == 0):
                    best = min(best, v)
        agg, info = merge.aggregate(ups, robust=outer.get("robust", True))
        stats_clip = info["clip"]
        sd, mom, stats = merge.outer_step(sd, agg, mom, outer, score=lambda s: vloss(s, check))
        mv = vloss(sd, vb)
        hist.append((r, base_v, best, mv))
        if not quiet:
            print(f"  r{r:02d} base {base_v:.3f}  best update {best:.3f}  merged {mv:.3f}  {stats}", flush=True)
    return hist, up_bytes, f16_bytes


def summary(name, hist):
    gap = sum(h[3] - h[2] for h in hist[1:]) / max(1, len(hist) - 1)
    return f"{name:34s} final merged {hist[-1][3]:.3f}  mean(merged - best update) {gap:+.3f}"


# ---------- mixed fleet: fixed-size pieces vs pieces sized to each computer ----------
# Event-driven, on simulated seconds, following the coordinator's rules: a computer asks when
# idle; it gets a piece while accepted + live pieces < round_cap (updates_per_round + 25%),
# else waits for the next round; the round merges at updates_per_round accepted pieces; pieces
# still out then are wasted (SKIP_ROUND). Speeds are steps/s on this model (true speed = what
# the server's exponential average converges to), with +-10% per-piece noise and a fixed
# per-piece overhead (download + upload).
FLEET = [("gpu desktop", 16.0), ("desktop", 8.0), ("laptop", 3.0), ("old laptop", 1.5), ("tab", 0.6), ("phone", 0.3)]
FLEET_UPR, FLEET_OVERHEAD = 6, 3.0
FLEET_TARGET = {"app": 30.0, "tab": 20.0}  # scaled down from the server's 180 s / 120 s (same shape, cheaper sim)
FLEET_BOUNDS = (10, 160)                  # recipes.step_bounds for local_steps 40: n/4 .. 4n


def fleet(budget_s, sized, merge_kw=None, seed=0, quiet=False):
    train_txt, val_txt = corpus()
    T = RECIPE["config"]["block_size"]
    pieces = [data.TextShard(train_txt[i * 50_000:(i + 1) * 50_000], T) for i in range(12)]
    vs = data.TextShard(val_txt, T)
    vb = [vs.batch(32, torch.Generator().manual_seed(1234), "cpu") for _ in range(4)]
    check = [vs.batch(16, torch.Generator().manual_seed(1), "cpu")]
    torch.manual_seed(seed)
    sd = {k: v.clone() for k, v in weights.state(models.build(RECIPE["arch"], RECIPE["config"])).items()}
    mom, tr, rng = {}, RECIPE["train"], random.Random(seed)
    cap = FLEET_UPR + max(1, math.ceil(FLEET_UPR * 0.25))
    rnd, now, cursor, ups, live = 0, 0.0, 0, [], {}   # live: worker -> (finish time, round, steps)
    idle_since = {w: 0.0 for w in range(len(FLEET))}
    stats = {"rounds": 0, "accepted": 0, "steps_used": 0, "steps_wasted": 0, "idle_s": 0.0}
    curve = [(0.0, vloss(sd, vb))]
    while now < budget_s:
        for w, (name, speed) in enumerate(FLEET):  # idle computers ask for a piece
            if w in live or sum(1 for f in live.values() if f[1] == rnd) + len(ups) >= cap:
                continue
            if sized:
                target = FLEET_TARGET["tab" if name in ("tab", "phone") else "app"]
                steps = int(max(FLEET_BOUNDS[0], min(FLEET_BOUNDS[1], (target - FLEET_OVERHEAD) * speed)))
            else:
                steps = tr["local_steps"]
            stats["idle_s"] += now - idle_since[w]
            live[w] = (now + FLEET_OVERHEAD + steps / (speed * rng.uniform(0.9, 1.1)), rnd, steps)
        w = min(live, key=lambda k: live[k][0])  # next piece to finish
        now, (_, prnd, steps) = live[w][0], live.pop(w)
        idle_since[w] = now
        if now > budget_s:
            break
        if prnd != rnd:
            stats["steps_wasted"] += steps
            continue
        d = local_train(sd, pieces[cursor % len(pieces)], seed * 1000 + cursor, {**tr, "local_steps": steps})
        cursor += 1
        if vloss({k: sd[k] + d.get(k, 0) for k in sd}, check) <= vloss(sd, check) * 1.03 + 0.12:
            ups.append({"delta": d, "pub": f"w{w}", **({"steps": steps} if sized else {})})
            stats["accepted"] += 1; stats["steps_used"] += steps
        else:
            stats["steps_wasted"] += steps
        if len(ups) >= FLEET_UPR:
            agg, _ = merge.aggregate(ups, **(merge_kw or {}))
            sd, mom, _ = merge.outer_step(sd, agg, mom, merge.DEFAULT_OUTER, score=lambda s_: vloss(s_, check))
            rnd += 1; ups = []; stats["rounds"] += 1
            curve.append((now, vloss(sd, vb)))
            if not quiet:
                print(f"  t={now:6.1f}s round {rnd:2d}  merged {curve[-1][1]:.3f}", flush=True)
    stats["final"] = curve[-1][1]
    return curve, stats


def loss_at(curve, t):
    return [l for (tt, l) in curve if tt <= t][-1]


def norms_table():
    """Size (L2 norm) of an honest delta vs local steps, from the same partly trained model."""
    train_txt, _ = corpus()
    sh = [data.TextShard(train_txt[i * 50_000:(i + 1) * 50_000], RECIPE["config"]["block_size"]) for i in range(4)]
    torch.manual_seed(0)
    sd = {k: v.clone() for k, v in weights.state(models.build(RECIPE["arch"], RECIPE["config"])).items()}
    d = local_train(sd, sh[0], 1, {**RECIPE["train"], "local_steps": 80})
    sd = {k: sd[k] + d.get(k, 0) for k in sd}
    for s in (10, 20, 40, 80, 160):
        n = sum(merge._norm(local_train(sd, sh[i % 4], 100 + i, {**RECIPE["train"], "local_steps": s})) for i in range(3)) / 3
        print(f"  {s:4d} steps  norm {n:6.3f}  norm/sqrt(steps) {n / math.sqrt(s):.3f}  norm/steps {n / s:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--codec", action="store_true")
    ap.add_argument("--byzantine", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--fleet", action="store_true")
    ap.add_argument("--norms", action="store_true")
    ap.add_argument("--budget", type=float, default=300.0, help="simulated seconds for --fleet")
    a = ap.parse_args()
    t0 = time.time()
    out = []
    if a.norms:
        norms_table()
    elif a.fleet:
        variants = [("fixed 40-step pieces (before)", False, {}),
                    ("sized, unweighted, raw-size clip", True, {"weighted": False, "norm_exp": 0.0}),
                    ("sized, step-weighted, raw-size clip", True, {"norm_exp": 0.0}),
                    ("sized, step-weighted, per-step clip", True, {"norm_exp": 1.0}),
                    ("sized, step-weighted, sqrt clip (new)", True, {})]
        for name, sized, kw in variants:
            print(name)
            c, st = fleet(a.budget, sized, kw, quiet=a.quiet)
            out.append(f"{name:40s} loss @{a.budget / 2:.0f}s {loss_at(c, a.budget / 2):.3f}  @{a.budget:.0f}s {st['final']:.3f}  "
                       f"rounds {st['rounds']:2d}  pieces {st['accepted']:3d}  steps merged {st['steps_used']:5d}  "
                       f"wasted {st['steps_wasted'] / max(1, st['steps_used'] + st['steps_wasted']):.0%}")
    elif a.codec:
        for name, codec in [("float16 (old)", None), ("int8 per-block", {}), ("int8 + top-10% + error feedback", {"topk": 0.1, "ef": True})]:
            print(name)
            h, b, f = run(a.rounds, a.workers, merge.DEFAULT_OUTER, codec=codec, quiet=a.quiet)
            out.append(summary(name, h) + f"  upload {b / 1e6:.2f} MB ({b / f:.0%} of float16, {b / (2 * f):.0%} of float32)")
    elif a.byzantine:
        for name, robust in [("plain mean", False), ("clipped trimmed mean", True)]:
            print(name)
            h, _, _ = run(a.rounds, max(5, a.workers), {**merge.DEFAULT_OUTER, "robust": robust}, byzantine=True, quiet=a.quiet)
            out.append(summary(name, h))
    else:
        for name, outer in [("old: nesterov lr0.7 mu0.9", {"mode": "fixed", "lr": 0.7, "momentum": 0.9}),
                            ("plain average (lr1 mu0)", {"mode": "fixed", "lr": 1.0, "momentum": 0.0}),
                            ("nesterov lr0.7 mu0.5", {"mode": "fixed", "lr": 0.7, "momentum": 0.5}),
                            ("adaptive (new default)", merge.DEFAULT_OUTER)]:
            print(name)
            h, _, _ = run(a.rounds, a.workers, outer, quiet=a.quiet)
            out.append(summary(name, h))
    print("\n".join(out))
    print(f"({time.time() - t0:.0f}s)")
