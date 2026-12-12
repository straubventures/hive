"""Recipe schema. A recipe is data: which approved architecture, which approved
dataset, and numeric settings inside hard limits. Anything else is rejected."""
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
# COMMONS_CAP_MIN_MODELS models, none gets more than COMMONS_MAX_SHARE; the rest
# goes to the others in proportion to their votes.
COMMONS_MAX_SHARE = 0.25
# Votes cost real work, so one person can't wipe their browser and vote again:
# a key can vote after VOTE_AFTER_WORK credits of accepted work, and its votes
# count only while it has helped within VOTE_ACTIVE_DAYS.
VOTE_AFTER_WORK = 60.0
VOTE_ACTIVE_DAYS = 30
COMMONS_CAP_MIN_MODELS = 4


def commons_shares(votes: dict) -> dict:
    """{model id: votes} -> {model id: share of Commons computers}, summing to 1.
    Shares follow votes; with no votes anywhere, models split evenly. Past the cap
    threshold no model passes COMMONS_MAX_SHARE and the excess is spread by votes
    (evenly among models with no votes, if only they are left)."""
    ids = list(votes)
    if not ids:
        return {}
    cap = COMMONS_MAX_SHARE if len(ids) >= COMMONS_CAP_MIN_MODELS else 1.0
    cap = max(cap, 1 / len(ids))
    share, free, left = {}, set(ids), 1.0
    while free:
        w = {i: max(0, votes[i] or 0) for i in free}
        tot = sum(w.values())
        want = {i: left * (w[i] / tot if tot else 1 / len(free)) for i in free}
        over = {i for i in free if want[i] > cap + 1e-12}
        if not over:
            share.update(want)
            break
        for i in over:
            share[i] = cap
            left -= cap
        free -= over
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
    if set(tr_in) - set(TRAIN_LIMITS):
        raise RecipeError(f"unknown train fields: {sorted(set(tr_in) - set(TRAIN_LIMITS))}")
    cfg = {k: _num(cfg_in[k], lo, hi, k, isinstance(lo, int) and k != "dropout")
           for k, (lo, hi) in LIMITS[arch].items() if k in cfg_in}
    defaults = {"lr": 3e-4, "batch_size": 16, "local_steps": 100, "rounds": 50,
                "updates_per_round": 4, "outer_lr": 0.7, "outer_momentum": 0.9}
    tr = {}
    for k, (lo, hi) in TRAIN_LIMITS.items():
        tr[k] = _num(tr_in.get(k, defaults[k]), lo, hi, k, isinstance(lo, int))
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


def task_flops(r: dict) -> float:
    """Server-computed work for one task (never self-reported): ~6 x MACs per example."""
    t, c = r["train"], r["config"]
    if r["arch"] == "tiny-gpt":
        macs = param_count(r) * c.get("block_size", 256)
    else:
        w, s, ch = c.get("width", 32), c.get("size", 28), c.get("channels", 1)
        macs = ch * w * 9 * s * s + 2 * w * w * 9 * (s // 2) ** 2 + param_count(r)
    return 6.0 * macs * t["batch_size"] * t["local_steps"]


def task_credits(r: dict) -> float:
    return round(max(task_flops(r) / FLOPS_PER_CREDIT, 0.05), 3)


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
