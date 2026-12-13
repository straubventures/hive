"""Compact upload format for weight changes ("q8"), still plain safetensors (no code).

Old workers upload float16/float32 safetensors; those keep working (decode() falls back
to weights.load). New workers (the app and the browser tab) send:

    __metadata__ = {"hive_codec": "q8", "block": "256", "shapes": "{name: [dims]}"}
    "<name>#q"  I8   quantised values (all of them, or only the kept ones when sparse)
    "<name>#s"  F32  one scale per block of BLOCK values of #q (value = q * scale)
    "<name>#m"  U8   optional: bitmask of kept positions (sparse / top-k), bit i of byte
                     i//8 (LSB first) set = position i kept; #q then holds the kept values
                     in order

int8 with per-block scales is ~1/4 of float32 (1/2 of the float16 the app sent before).
Top-k keeps only the largest fraction of the values (plus a 1-bit mask). What is not sent
this time (rounding error, dropped values) is kept on the worker as "error feedback" and
added to the next upload of the same project, so nothing is lost on average.

The browser tab (static/js/tabworker.js, encodeQ8) writes the same layout."""
import json, math
import numpy as np
import torch
from safetensors.torch import save as st_save, load as st_load

BLOCK = 256
CODEC = "q8"


def _quant(x: torch.Tensor, block=BLOCK):
    """x: 1-D float32. Returns (int8 q, float32 scales)."""
    n = x.numel()
    nb = max(1, math.ceil(n / block))
    pad = torch.zeros(nb * block, dtype=torch.float32)
    pad[:n] = x
    blk = pad.view(nb, block)
    amax = blk.abs().amax(1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.round(blk / scale[:, None]).clamp_(-127, 127).to(torch.int8).view(-1)[:n]
    return q.contiguous(), scale.to(torch.float32).contiguous()


def _dequant(q: torch.Tensor, scale: torch.Tensor, block=BLOCK):
    n = q.numel()
    nb = scale.numel()
    pad = torch.zeros(nb * block, dtype=torch.float32)
    pad[:n] = q.to(torch.float32)
    return (pad.view(nb, block) * scale[:, None].float()).view(-1)[:n]


def _pack(mask: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.packbits(mask.numpy().astype(np.uint8), bitorder="little"))


def _unpack(bits: torch.Tensor, n: int) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(bits.numpy(), bitorder="little")[:n].astype(bool))


@torch.no_grad()
def encode(delta: dict, ef: dict | None = None, topk: float | None = None, block=BLOCK):
    """delta: {name: float tensor}. ef: error-feedback residual from the last upload of the
    same project (or None to skip error feedback). topk: keep this fraction of values per
    tensor (e.g. 0.1), or None for dense int8. Returns (bytes, new_ef or None)."""
    out, shapes, new_ef = {}, {}, {}
    for k, v in delta.items():
        x = v.detach().float().reshape(-1).clone()
        if ef is not None and k in ef and ef[k].numel() == x.numel():
            x += ef[k].reshape(-1).float()
        shapes[k] = list(v.shape)
        sent = torch.zeros_like(x)
        if topk and 0 < topk < 1 and x.numel() >= 64:
            kk = max(1, int(round(x.numel() * topk)))
            idx = torch.topk(x.abs(), kk, sorted=False).indices
            mask = torch.zeros(x.numel(), dtype=torch.bool)
            mask[idx] = True
            vals = x[mask]
            q, s = _quant(vals, block)
            out[k + "#m"] = _pack(mask)
            sent[mask] = _dequant(q, s, block)
        else:
            q, s = _quant(x, block)
            sent = _dequant(q, s, block)
        out[k + "#q"], out[k + "#s"] = q, s
        if ef is not None:
            new_ef[k] = (x - sent).view(v.shape)
    meta = {"hive_codec": CODEC, "block": str(block), "shapes": json.dumps(shapes, separators=(",", ":"))}
    return st_save(out, metadata=meta), (new_ef if ef is not None else None)


def metadata(raw: bytes) -> dict:
    """The safetensors header's __metadata__ (strings only), or {}."""
    if len(raw) < 8:
        raise ValueError("too short")
    n = int.from_bytes(raw[:8], "little")
    if n <= 0 or n > min(len(raw) - 8, 100_000_000):
        raise ValueError("bad header")
    head = json.loads(raw[8:8 + n])
    return head.get("__metadata__") or {}


def is_compressed(raw: bytes) -> bool:
    try:
        return metadata(raw).get("hive_codec") == CODEC
    except Exception:
        return False


def decode(raw: bytes, max_elems: int = 200_000_000) -> dict:
    """Bytes -> {name: float32 tensor}. Accepts the old float16/float32 safetensors and q8.
    Raises ValueError on anything malformed."""
    meta = metadata(raw)
    if meta.get("hive_codec") is None:
        t = st_load(raw)
        if sum(v.numel() for v in t.values()) > max_elems:
            raise ValueError("update too large")
        return {k: v.float() if v.is_floating_point() else v for k, v in t.items()}
    if meta["hive_codec"] != CODEC:
        raise ValueError(f"unknown upload format {meta['hive_codec']!r}")
    block = int(meta.get("block", BLOCK))
    if not 16 <= block <= 65536:
        raise ValueError("bad block size")
    shapes = json.loads(meta.get("shapes", "{}"))
    t = st_load(raw)
    names = {k.rsplit("#", 1)[0] for k in t}
    if set(t) - {f"{n}#{s}" for n in names for s in "qsm"}:
        raise ValueError("unexpected tensors in update")
    if names != set(shapes):
        raise ValueError("update shapes do not match its tensors")
    out, total = {}, 0
    for name in names:
        shape = shapes[name]
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise ValueError("bad shape")
        n = int(np.prod(shape)) if shape else 1
        total += n
        if total > max_elems:
            raise ValueError("update too large")
        q, s = t.get(name + "#q"), t.get(name + "#s")
        if q is None or s is None or q.dtype != torch.int8 or s.dtype not in (torch.float32, torch.float16):
            raise ValueError("bad quantised tensor")
        q, s = q.reshape(-1), s.reshape(-1).float()
        if s.numel() != max(1, math.ceil(q.numel() / block)) or not torch.isfinite(s).all():
            raise ValueError("bad scales")
        vals = _dequant(q, s, block)
        m = t.get(name + "#m")
        if m is None:
            if q.numel() != n:
                raise ValueError("bad quantised length")
            full = vals
        else:
            if m.dtype != torch.uint8 or m.numel() != math.ceil(n / 8):
                raise ValueError("bad mask")
            mask = _unpack(m.reshape(-1), n)
            if int(mask.sum()) != q.numel():
                raise ValueError("mask does not match values")
            full = torch.zeros(n, dtype=torch.float32)
            full[mask] = vals
        out[name] = full.view(shape)
    return out
