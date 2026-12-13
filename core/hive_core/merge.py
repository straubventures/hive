"""How a round's accepted updates become the next round's weights.

Two steps, both deterministic (no randomness, fixed order):

1. aggregate(): a Byzantine-robust average of the updates.
   - Each update's size (L2 norm) is clipped to CLIP_MULT x the median size of the round,
     so one huge update can't drag the model. Needs >= 3 updates (a median of 2 is just
     their mean); with fewer, nothing is clipped.
   - With >= TRIM_MIN updates, a coordinate-wise trimmed mean: for every single weight,
     the highest and lowest TRIM_FRAC of the values are dropped before averaging. With
     fewer updates it falls back to the plain mean.
   aggregate() also reports how much each update was clipped, so the server can lower
   trust in a key whose updates keep getting clipped hard.

2. outer_step(): the outer optimiser (DiLoCo-style Nesterov momentum on the averaged
   change, the "pseudo-gradient").

   Measured with tools/sim_training.py (tiny GPT, TinyStories, 4 workers x 40 local steps,
   12 rounds, fresh AdamW per piece as the real workers do): the old fixed outer step
   (lr 0.7, momentum 0.9) kept merged rounds well behind the best single update: the
   momentum buffer adds up to lr/(1-mu) = 7x the averaged change, and the local runs here
   are short and noisy (DiLoCo's 0.7/0.9 assumes hundreds of local steps), so it
   overshoots, bounces and drifts. That is what the end-to-end test saw (accepted updates
   at 2.37, merged rounds 2.496 -> 2.488).

   The default is now "adaptive": each round, three candidates are scored on the server's
   held-out batch: the plain average (lr 1, no momentum), the Nesterov step with the
   recipe's lr/momentum, and the Nesterov step with half of both. The best one wins. If the
   plain average wins, the momentum buffer is reset (it was pointing the wrong way);
   otherwise it is kept. So merged rounds are never worse than the plain average on the
   check data, and momentum helps when it helps. Costs two extra forward passes on 16
   examples per round. Without a scoring function it falls back to the plain average;
   mode "fixed" is the classic fixed Nesterov step.

   Measured (12 rounds, final merged held-out loss on 128 windows; mean of merged minus
   best single update over rounds 1-11):
       old fixed lr 0.7 / mu 0.9   1.892   -0.003  (behind the best update by up to 0.07 in rounds 1-4)
       plain average               1.791   -0.039
       fixed lr 0.7 / mu 0.5       1.742   -0.040
       adaptive (default)          1.687   -0.045
   With one sign-flipped x8 attacker among 5 workers (6 rounds): plain mean 15.41 (wrecked),
   clipped trimmed mean 2.20.

Sized pieces (tools/sim_training.py --fleet: 6 computers 16..0.3 steps/s, 300 simulated s):
fixed 40-step pieces 1.657; sized but unweighted 1.432; sized + weighted by steps 1.353 (clip
normalised by sqrt(steps); raw or per-step normalisation 1.353 / 1.354)."""
import math
import torch

CLIP_MULT = 2.0      # an update may be at most this many times the round's median size
HEAVY_CLIP = 0.5     # scaled to less than half its size = "heavily clipped"
TRIM_MIN = 5         # trimmed mean from this many updates up
TRIM_FRAC = 0.2      # drop this share at each end (at least one value), per coordinate
WEIGHT_CAP = 4.0     # one piece counts at most this many times the round's median piece (in steps)
DEFAULT_OUTER = {"mode": "adaptive", "lr": 0.7, "momentum": 0.9}


def _norm(d):
    return math.sqrt(sum(float((v.float() ** 2).sum()) for v in d.values()))


def _median(xs):
    s, n = sorted(xs), len(xs)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def step_weights(steps, cap=WEIGHT_CAP):
    """Merge weight per piece: its local steps (= tokens, the batch size being fixed per
    recipe), capped at `cap` x the round's median so no single long piece, honest or
    not, can outweigh the rest of the round."""
    med = _median(steps)
    return [min(float(s), cap * med) for s in steps]


@torch.no_grad()
def aggregate(updates, robust=True, clip_mult=CLIP_MULT, trim_min=TRIM_MIN, trim_frac=TRIM_FRAC, norm_exp=0.5, weighted=True):
    """updates: list of {"delta": {name: tensor}, "pub": str, "weight": int (default 1),
    "steps": local steps the piece trained (optional)}.

    A "weight" > 1 marks an already-averaged sum carried over from an older server version
    (it counts as that many updates in a plain mean; robust steps are skipped then).

    Pieces of different sizes (DiLoCo-style sizing: a GPU trains more local steps per piece
    than a phone): each piece counts by its steps (step_weights), and the clip compares sizes
    per sqrt(step): an honest delta grows roughly like steps**0.7 (tools/sim_training.py
    --norms: over 10..160 steps norm/sqrt(steps) moves 0.54..0.98 and norm/steps 0.17..0.08),
    so the sqrt-normalised median is a fair yardstick for every piece and a long honest piece
    is not clipped for being long. Without "steps" every piece counts 1 (the old behaviour).
    norm_exp / weighted exist for tools/sim_training.py --fleet (0 = raw sizes, 1 = per step).
    Returns (average delta, info) with info = {"clip": [scale per update], "norms": [...
    sqrt-step-normalised], "median": m, "weights": [...], "method": "mean" | "clipped-mean" |
    "trimmed-mean"}."""
    n = len(updates)
    if n == 0:
        raise ValueError("no updates to merge")
    ws = [u.get("weight", 1) for u in updates]
    legacy = any(w != 1 for w in ws)
    sized = not legacy and any(u.get("steps") for u in updates)
    steps = [max(1.0, float(u.get("steps") or 0)) for u in updates] if sized else [1.0] * n
    norms = [_norm(u["delta"]) / w / s ** norm_exp for u, w, s in zip(updates, ws, steps)]
    pw = step_weights(steps) if sized and weighted else [1.0] * n  # merge weight of each piece
    scales = [1.0] * n
    med = _median(norms)
    method = "mean"
    if robust and not legacy and n >= 3 and med > 0:
        cap = clip_mult * med
        scales = [min(1.0, cap / nm) if nm > 0 else 1.0 for nm in norms]
        method = "clipped-mean"
    keys = list(dict.fromkeys(k for u in updates for k in u["delta"]))
    out = {}
    if robust and not legacy and n >= trim_min:
        # Weighted coordinate-wise trimmed mean: drop the same share of the round's total weight
        # at each end (with equal weights: exactly the k highest and lowest values).
        k = max(1, int(n * trim_frac))
        method = "trimmed-mean"
        wt = torch.tensor(pw, dtype=torch.float32)
        cut = float(wt.sum()) * k / n
        hi_cut = float(wt.sum()) - cut
        for key in keys:
            ref = next(u["delta"][key] for u in updates if key in u["delta"])
            stack = torch.stack([(u["delta"][key].float() * s) if key in u["delta"] else torch.zeros_like(ref, dtype=torch.float32)
                                 for u, s in zip(updates, scales)])
            srt, idx = torch.sort(stack, dim=0, stable=True)
            if pw == [1.0] * n:
                out[key] = srt[k:n - k].mean(0)
                continue
            w = wt[idx]  # weight of each sorted value
            top = torch.cumsum(w, 0)
            keep = (torch.minimum(top, torch.tensor(hi_cut)) - torch.maximum(top - w, torch.tensor(cut))).clamp_min(0)
            out[key] = (srt * keep).sum(0) / keep.sum(0).clamp_min(1e-12)
    else:
        tot = sum(w * p for w, p in zip(ws, pw))
        for key in keys:
            acc = None
            for u, s, p in zip(updates, scales, pw):
                if key in u["delta"]:
                    v = u["delta"][key].float() * (s * p)
                    acc = v.clone() if acc is None else acc.add_(v)
            out[key] = acc / tot
    return out, {"clip": [round(s, 4) for s in scales], "norms": [round(x, 5) for x in norms],
                 "median": round(med, 5), "weights": [round(p, 3) for p in pw], "method": method}


@torch.no_grad()
def _nesterov(sd, g, mom, lr, mu):
    new_sd, new_mom = dict(sd), {}
    for k, gk in g.items():
        m = mu * mom.get(k, torch.zeros_like(gk)) + gk
        new_mom[k] = m
        new_sd[k] = sd[k] - lr * (gk + mu * m)
    return new_sd, new_mom


@torch.no_grad()
def outer_step(sd, avg_delta, mom, cfg=None, score=None):
    """sd: current weights; avg_delta: aggregate() output; mom: momentum buffer (dict, may be
    empty). cfg: {"mode": "adaptive"|"fixed", "lr", "momentum"}. score(sd) -> held-out loss
    (lower is better); needed for adaptive mode. Returns (new_sd, new_mom, info)."""
    cfg = {**DEFAULT_OUTER, **(cfg or {})}
    lr, mu = float(cfg["lr"]), float(cfg["momentum"])
    g = {k: -v for k, v in avg_delta.items()}  # pseudo-gradient
    if cfg["mode"] != "adaptive":
        new_sd, new_mom = _nesterov(sd, g, mom, lr, mu)
        return new_sd, new_mom, {"chose": f"fixed lr{lr:g} mu{mu:g}"}
    if score is None:  # the simulation passes its own scorer; this keeps a sane fallback
        new_sd, new_mom = _nesterov(sd, g, mom, 1.0, 0.0)
        return new_sd, {}, {"chose": "average"}
    cands = []
    plain_sd, _ = _nesterov(sd, g, {}, 1.0, 0.0)
    cands.append(("average", plain_sd, {}))
    for name, l, m in (("nesterov", lr, mu), ("nesterov-half", lr * 0.5 + 0.5, mu * 0.5)):
        nsd, nmom = _nesterov(sd, g, mom, l, m)
        cands.append((name, nsd, nmom))
    scored = [(score(c[1]), i, c) for i, c in enumerate(cands)]  # ties: earlier (plainer) wins
    best = min(scored, key=lambda t: (t[0], t[1]))
    name, nsd, nmom = best[2]
    if name == "average":
        nmom = {}  # momentum pointed the wrong way this round: start it again
    return nsd, nmom, {"chose": name, "scores": {c[0]: round(s, 4) for s, _, c in scored}}
