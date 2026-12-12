"""Turn a verified dataset shard (bytes) into training batches. Shards are plain
bytes (text) or safetensors tensors (images); neither format can carry code."""
import numpy as np
import torch
from safetensors.numpy import load as st_load


class TextShard:
    def __init__(self, raw: bytes, block_size: int):
        self.data = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).astype(np.int64))
        self.T = block_size
        if len(self.data) <= self.T + 1:
            raise ValueError("shard too small for block size")

    def batch(self, bs, gen, device):
        ix = torch.randint(len(self.data) - self.T - 1, (bs,), generator=gen)
        x = torch.stack([self.data[i:i + self.T] for i in ix])
        y = torch.stack([self.data[i + 1:i + self.T + 1] for i in ix])
        return x.to(device), y.to(device)


class ImageShard:
    def __init__(self, raw: bytes):
        t = st_load(raw)
        self.x = torch.from_numpy(t["x"].astype(np.float32) / 255.0)
        self.y = torch.from_numpy(t["y"].astype(np.int64))

    def batch(self, bs, gen, device):
        ix = torch.randint(len(self.y), (bs,), generator=gen)
        return self.x[ix].to(device), self.y[ix].to(device)


def open_shard(kind: str, raw: bytes, recipe: dict):
    if kind == "text":
        return TextShard(raw, recipe["config"].get("block_size", 256))
    return ImageShard(raw)
