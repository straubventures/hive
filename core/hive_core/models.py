"""The ONLY model architectures Hive will ever build. Adding one requires a new
worker release that volunteers choose to install."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """Byte-level GPT (vocab 256): reads and writes plain text."""

    def __init__(self, n_layer=4, n_head=4, n_embd=256, block_size=256, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(256, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, 256, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))

    def loss(self, batch):
        x, y = batch
        logits = self(x)
        return F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))

    @torch.no_grad()
    def generate(self, prompt: bytes, n=200, temperature=0.8):
        dev = next(self.parameters()).device
        idx = torch.tensor([list(prompt) or [10]], device=dev)
        for _ in range(n):
            logits = self(idx[:, -self.block_size:])[:, -1] / max(temperature, 1e-4)
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
        return bytes(idx[0].tolist()).decode("utf-8", "replace")


class SmallCNN(nn.Module):
    """Image classifier for small grayscale or colour images."""

    def __init__(self, channels=1, size=28, classes=10, width=32):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(channels, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(2 * w * (size // 4) ** 2, 128), nn.ReLU(), nn.Linear(128, classes))

    def forward(self, x):
        return self.net(x)

    def loss(self, batch):
        x, y = batch
        return F.cross_entropy(self(x), y)


ARCHS = {"tiny-gpt": TinyGPT, "small-cnn": SmallCNN}


def build(arch: str, config: dict) -> nn.Module:
    return ARCHS[arch](**config)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
