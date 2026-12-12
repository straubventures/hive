"""Weights move only as safetensors: tensors and nothing else."""
import torch
from safetensors.torch import save as st_save, load as st_load


def state(model) -> dict:
    """State dict with tied (shared) tensors listed once."""
    out, seen = {}, set()
    for k, v in model.state_dict().items():
        if v.data_ptr() in seen:
            continue
        seen.add(v.data_ptr())
        out[k] = v
    return out


def dump(model_or_sd, half=False) -> bytes:
    sd = state(model_or_sd) if hasattr(model_or_sd, "state_dict") else model_or_sd
    out = {}
    for k, v in sd.items():
        v = v.detach().cpu().contiguous()
        out[k] = v.half() if half and v.is_floating_point() else v.float() if v.is_floating_point() else v
    return st_save(out)


def load(raw: bytes) -> dict:
    return {k: v.float() if v.is_floating_point() else v for k, v in st_load(raw).items()}


def apply(model, sd: dict):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in missing if not m.endswith("head.weight")]
    if real_missing or unexpected:
        raise ValueError(f"weights do not match architecture: {real_missing[:3]} {unexpected[:3]}")
