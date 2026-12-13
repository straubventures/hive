"""Recipe schema. A recipe is data: which approved architecture, which approved
dataset, and numeric settings inside hard limits. Anything else is rejected."""
import math
from dataclasses import dataclass

# Hard limits keep every job small enough for an ordinary home computer.
LIMITS = {
    "tiny-gpt": {
        "n_layer": (1, 12), "n_head": (1, 12), "n_embd": (32, 768), "block_size": (32, 512), "dropout": (0.0, 0.5),
    },
    "small-cnn": {"channels": (1, 3), "size": (28, 32), "classes": (2, 100), "width": (8, 128)},
}
DATA_KIND = {"tiny-gpt": "text", "small-cnn": "image"}
TRAIN_LIMITS = {
    "lr": (1e-5, 1e-2), "batch_size": (1, 64), "local_steps": (10, 500), "rounds": (1, 2000),
    "updates_per_round": (1, 32), "outer_lr": (0.1, 1.0), "outer_momentum": (0.0, 0.95),
}
MAX_PARAMS = 150_000_000
FLOPS_PER_CREDIT = 2e12  # ~one minute of one modern laptop core doing training
# Economics: contributors earn 1 credit per compute unit; members who spend pay
# 1.25 per unit. 10% covers verification and rejected work, 15% is the network's
# share, which (with all donated compute nobody spends) funds Hive Commons models
# that members vote for. The owner's own research gets no priority: they pay like
# any member.
VERIFY_OVERHEAD = 0.10
NETWORK_SHARE = 0.15
SPEND_MULTIPLIER = 1 + VERIFY_OVERHEAD + NETWORK_SHARE
OPS_SHARE_CAP = 0.10  # network operations (verification, evaluation, screening) may use up to 10%, only when there is such work
# Hive Commons computers are split by vote share. Once there are at least
# COMMONS_CAP_MIN_MODELS models, a soft cap applies: a share follows votes exactly up
# to COMMONS_SOFT_START, then bends smoothly toward COMMONS_CEILING and never reaches
# it. A model far ahead keeps getting more as its lead grows, just more slowly, and the
# others always keep a part. What a capped model gives up goes to the rest by votes.
COMMONS_SOFT_START = 0.25
COMMONS_CEILING = 0.60
COMMONS_CAP_MIN_MODELS = 4
# Votes cost real work, so one person can't wipe their browser and vote again:
# a key can vote after VOTE_AFTER_WORK credits of accepted work, and its votes
# count only while it has helped within VOTE_ACTIVE_DAYS.
VOTE_AFTER_WORK = 500.0
VOTE_ACTIVE_DAYS = 30


def credits_left(job: dict) -> float:
    """Credits a project still has: donations plus what its proposer put in. While it
    has any, it trains ahead of projects that share computers by votes."""
    return round(max(0.0, job.get("funding") or 0) + max(0.0, job.get("escrow") or 0), 3)


def spend(job: dict, credits: float):
    """One accepted piece of work worth `credits` to the worker costs the project
    credits * SPEND_MULTIPLIER (1.25), the same rate for everyone. Donations are used
    first, then the proposer's own credits."""
    credits = round(credits * SPEND_MULTIPLIER, 3)
    f = max(0.0, job.get("funding") or 0)
    use = min(f, credits)
    job["funding"] = round(f - use, 3)
    if credits - use > 0 and (job.get("escrow") or 0) > 0:
        job["escrow"] = round(max(0.0, job["escrow"] - (credits - use)), 3)
    job["spent"] = round((job.get("spent") or 0) + credits, 3)


def soft_cap(p: float, start=None, ceiling=None) -> float:
    """p below `start` is unchanged; above it, rises with slope 1 at `start` and
    approaches `ceiling` asymptotically."""
    start = COMMONS_SOFT_START if start is None else start
    ceiling = COMMONS_CEILING if ceiling is None else ceiling
    if p <= start:
        return p
    room = ceiling - start
    return start + room * (1 - math.exp(-(p - start) / room))


def commons_shares(votes: dict) -> dict:
    """{model id: votes} -> {model id: share of Commons computers}, summing to 1.
    Shares follow votes; with no votes anywhere, models split evenly. With enough
    models, shares above COMMONS_SOFT_START are softened (soft_cap) and the freed
    capacity is spread over the others by votes (evenly if none of them has votes)."""
    ids = list(votes)
    if not ids:
        return {}
    w = {i: max(0, votes[i] or 0) for i in ids}
    if len(ids) < COMMONS_CAP_MIN_MODELS:
        tot = sum(w.values())
        return {i: (w[i] / tot if tot else 1 / len(ids)) for i in ids}
    share, free, left = {}, set(ids), 1.0
    while free:
        tot = sum(w[i] for i in free)
        want = {i: left * (w[i] / tot if tot else 1 / len(free)) for i in free}
        over = {i for i in free if want[i] > COMMONS_SOFT_START + 1e-12}
        if not over:
            share.update(want)
            break
        for i in over:  # fix the softened share of the leaders, then re-split the rest
            share[i] = soft_cap(want[i])
            left -= share[i]
        free -= over
    if not free:  # everyone was over the start (can't happen with 4+ models, but stay exact)
        t = sum(share.values())
        share = {i: v / t for i, v in share.items()}
    return share


class RecipeError(ValueError):
    pass


def _num(v, lo, hi, name, integer):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RecipeError(f"{name} must be a number")
    if integer and int(v) != v:
        raise RecipeError(f"{name} must be a whole number")
    if not lo <= v <= hi:
        raise RecipeError(f"{name} must be between {lo} and {hi}")
    return int(v) if integer else float(v)


def validate(r: dict) -> dict:
    """Return a clean copy of the recipe or raise RecipeError."""
    if not isinstance(r, dict):
        raise RecipeError("recipe must be an object")
    extra = set(r) - {"arch", "config", "dataset", "train"}
    if extra:
        raise RecipeError(f"unknown fields: {sorted(extra)}")
    arch = r.get("arch")
    if arch not in LIMITS:
        raise RecipeError(f"arch must be one of {sorted(LIMITS)}")
    cfg_in, tr_in = r.get("config") or {}, r.get("train") or {}
    if set(cfg_in) - set(LIMITS[arch]):
        raise RecipeError(f"unknown config fields: {sorted(set(cfg_in) - set(LIMITS[arch]))}")
    if set(tr_in) - set(TRAIN_LIMITS) - set(STEP_FIELDS):
        raise RecipeError(f"unknown train fields: {sorted(set(tr_in) - set(TRAIN_LIMITS) - set(STEP_FIELDS))}")
    cfg = {k: _num(cfg_in[k], lo, hi, k, isinstance(lo, int) and k != "dropout")
           for k, (lo, hi) in LIMITS[arch].items() if k in cfg_in}
    defaults = {"lr": 3e-4, "batch_size": 16, "local_steps": 100, "rounds": 50,
                "updates_per_round": 4, "outer_lr": 0.7, "outer_momentum": 0.9}
    tr = {}
    for k, (lo, hi) in TRAIN_LIMITS.items():
        tr[k] = _num(tr_in.get(k, defaults[k]), lo, hi, k, isinstance(lo, int))
    for k in STEP_FIELDS:  # optional: per-piece step bounds for sized pieces (step_bounds)
        if k in tr_in:
            lo, hi = TRAIN_LIMITS["local_steps"]
            tr[k] = _num(tr_in[k], lo, hi, k, True)
    if tr.get("min_steps", 0) > tr["local_steps"] or tr.get("max_steps", 10**9) < tr["local_steps"]:
        raise RecipeError("min_steps <= local_steps <= max_steps")
    if arch == "tiny-gpt" and cfg.get("n_embd", 256) % cfg.get("n_head", 4):
        raise RecipeError("n_embd must be divisible by n_head")
    ds = r.get("dataset")
    if not isinstance(ds, str) or not ds.replace("-", "").isalnum() or len(ds) > 64:
        raise RecipeError("dataset must be an approved dataset id")
    out = {"arch": arch, "config": cfg, "dataset": ds, "train": tr}
    if param_count(out) > MAX_PARAMS:
        raise RecipeError(f"model too large (max {MAX_PARAMS:,} parameters)")
    return out


def param_count(r: dict) -> int:
    c = r["config"]
    if r["arch"] == "tiny-gpt":
        L, d, T = c.get("n_layer", 4), c.get("n_embd", 256), c.get("block_size", 256)
        return 256 * d + T * d + L * (12 * d * d + 13 * d) + 2 * d
    w, s, ch, k = c.get("width", 32), c.get("size", 28), c.get("channels", 1), c.get("classes", 10)
    return ch * w * 9 + w + 2 * w * w * 9 + 2 * w + 2 * w * (s // 4) ** 2 * 128 + 128 + 128 * k + k


# ---- piece sizing (DiLoCo-style: every computer gets a piece that fits it) ----
# A piece is `local_steps` steps by default; the server may size it anywhere within
# step_bounds() so it should take about PIECE_TARGET_S on the computer asking (measured speed).
STEP_FIELDS = ("min_steps", "max_steps")


def step_bounds(r: dict) -> tuple[int, int]:
    """(min, max) local steps per piece. Recipe fields min_steps/max_steps if set, else
    local_steps/4 .. local_steps*4, inside TRAIN_LIMITS["local_steps"]."""
    t = r["train"]
    lo_lim, hi_lim = TRAIN_LIMITS["local_steps"]
    n = int(t["local_steps"])
    lo = int(t.get("min_steps") or max(lo_lim, n // 4))
    hi = int(t.get("max_steps") or min(hi_lim, n * 4))
    lo, hi = max(lo_lim, min(lo, n)), min(hi_lim, max(hi, n))
    return lo, hi


def piece_steps(r: dict, steps=None) -> int:
    """The steps a piece is worth: `steps` (what was done, already bounded by the lease)
    or the recipe's local_steps."""
    return int(steps) if steps else int(r["train"]["local_steps"])


def step_flops(r: dict) -> float:
    """Server-computed work for one local step (never self-reported)."""
    return task_flops(r, 1)


def task_flops(r: dict, steps=None) -> float:
    """Server-computed work for one task (never self-reported): ~6 x MACs per example.
    `steps`: local steps of this piece (default: the recipe's local_steps)."""
    t, c = r["train"], r["config"]
    if r["arch"] == "tiny-gpt":
        macs = param_count(r) * c.get("block_size", 256)
    else:
        w, s, ch = c.get("width", 32), c.get("size", 28), c.get("channels", 1)
        macs = ch * w * 9 * s * s + 2 * w * w * 9 * (s // 2) ** 2 + param_count(r)
    return 6.0 * macs * t["batch_size"] * piece_steps(r, steps)


def task_credits(r: dict, steps=None) -> float:
    """Credits for one piece: proportional to its steps x tokens per batch, so the credits per
    unit of work are the same whatever size the piece was."""
    return round(max(task_flops(r, steps) / FLOPS_PER_CREDIT, 0.05), 3)


def job_cost(r: dict) -> float:
    t = r["train"]
    return round(task_credits(r) * t["rounds"] * t["updates_per_round"] * SPEND_MULTIPLIER, 1)


def memory_mb(r: dict) -> int:
    """Conservative RAM needed: weights + grads + 2 Adam moments + activations + headroom."""
    p = param_count(r)
    c, t = r["config"], r["train"]
    if r["arch"] == "tiny-gpt":
        act = t["batch_size"] * c.get("block_size", 256) * c.get("n_embd", 256) * c.get("n_layer", 4) * 4 * 24
        act += t["batch_size"] * c.get("block_size", 256) ** 2 * c.get("n_head", 4) * c.get("n_layer", 4) * 4 * 2
    else:
        act = t["batch_size"] * c.get("width", 32) * c.get("size", 28) ** 2 * 4 * 8
    return int((p * 16 + act) / 1e6 * 1.5) + 400


# Ready-made model sizes for proposals (the website's "Kind of model" list uses the same three).
PRESETS = {
    "story-small": {"label": "Story writer, small (3M parameters)", "kind": "text",
                    "recipe": {"arch": "tiny-gpt", "config": {"n_layer": 4, "n_head": 4, "n_embd": 256, "block_size": 256},
                               "train": {"lr": 1e-3, "batch_size": 16, "local_steps": 100, "rounds": 100, "updates_per_round": 4}}},
    "story-medium": {"label": "Story writer, medium (10M parameters)", "kind": "text",
                     "recipe": {"arch": "tiny-gpt", "config": {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256},
                                "train": {"lr": 6e-4, "batch_size": 16, "local_steps": 100, "rounds": 200, "updates_per_round": 6}}},
    "image-small": {"label": "Image classifier (0.4M parameters)", "kind": "image",
                    "recipe": {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 32},
                               "train": {"lr": 1e-3, "batch_size": 64, "local_steps": 60, "rounds": 40, "updates_per_round": 3}}},
}
