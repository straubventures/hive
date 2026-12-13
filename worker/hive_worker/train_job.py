"""Runs ONE training task inside a sandboxed child process.

Input (all in the task folder, already hash-verified by the parent):
  task.json  shard.bin  weights.safetensors
Output: delta.safetensors, result.json, progress.json

On macOS this process runs under sandbox-exec with networking denied and
writes allowed only inside its task folder."""
import json, os, sys, time
from pathlib import Path


def main(d: Path):
    t = json.loads((d / "task.json").read_text())
    torch_threads = int(t["limits"]["cores"])
    os.environ["OMP_NUM_THREADS"] = str(torch_threads)
    try:
        os.nice(15)
    except OSError:
        pass
    import torch
    from hive_core import models, weights, data
    torch.set_num_threads(torch_threads)
    dev = "cpu"
    if t["limits"].get("gpu"):
        if torch.cuda.is_available():
            dev = "cuda"
            vram = t["limits"].get("vram_gb") or 0
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            if vram:
                torch.cuda.set_per_process_memory_fraction(min(0.95, vram / total))
        elif torch.backends.mps.is_available():
            dev = "mps"
            torch.mps.set_per_process_memory_fraction(0.5)
    r = t["recipe"]
    tr = r["train"]
    m = models.build(r["arch"], r["config"])
    weights.apply(m, weights.load((d / "weights.safetensors").read_bytes()))
    base = {k: v.detach().clone() for k, v in weights.state(m).items()}
    m.to(dev).train()
    shard = data.open_shard(t["data_kind"], (d / "shard.bin").read_bytes(), r)
    gen = torch.Generator().manual_seed(int(t["seed"]))
    opt = torch.optim.AdamW(m.parameters(), lr=tr["lr"], weight_decay=0.01, betas=(0.9, 0.95))
    t0, losses, last_write = time.time(), [], 0.0
    n = int(t.get("steps") or tr["local_steps"])  # sized to this computer by the server; older servers: the recipe's
    for step in range(n):
        warm = min(1.0, (step + 1) / max(1, n // 10))
        for g in opt.param_groups:
            g["lr"] = tr["lr"] * warm
        loss = m.loss(shard.batch(tr["batch_size"], gen, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if time.time() - last_write > 0.5 or step == n - 1:  # cheap: the panel shows near-live progress
            last_write = time.time()
            (d / "progress.json").write_text(json.dumps({"step": step + 1, "of": n, "loss": round(losses[-1], 4),
                                                         "elapsed": round(time.time() - t0, 1), "device": dev}))
    m.cpu()
    after = weights.state(m)
    delta = {k: (after[k].float() - base[k].float()) for k in base if after[k].is_floating_point()}
    up = t.get("upload") or {}
    if up.get("codec") == "q8":  # compact int8 upload (hive_core.delta_codec); older servers get float16
        from hive_core import delta_codec
        ef = None
        if up.get("error_feedback"):  # what earlier uploads of this project couldn't send (the parent copies it in and out)
            try:
                ef = weights.load((d / "ef.safetensors").read_bytes())
                if set(ef) != set(delta) or any(ef[k].shape != delta[k].shape for k in delta):
                    ef = {}
            except Exception:
                ef = {}
        raw, new_ef = delta_codec.encode(delta, ef, topk=up.get("topk"))
        (d / "delta.safetensors").write_bytes(raw)
        if new_ef is not None:
            (d / "ef_out.safetensors").write_bytes(weights.dump(new_ef, half=True))
    else:
        (d / "delta.safetensors").write_bytes(weights.dump(delta, half=True))
    k = max(1, n // 10)
    (d / "result.json").write_text(json.dumps({"loss_start": sum(losses[:k]) / k, "loss_end": sum(losses[-k:]) / k,
                                               "steps": n, "seconds": round(time.time() - t0, 1), "device": dev}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
