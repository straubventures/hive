"""Look at this computer and suggest a conservative offer. Nothing detected here
is sent anywhere except the rounded numbers you choose to offer."""
import os, platform, shutil
import psutil


def detect():
    cores = os.cpu_count() or 2
    vm = psutil.virtual_memory()
    total_gb, avail_gb = vm.total / 2**30, vm.available / 2**30
    gpu = {"kind": None, "name": None, "vram_gb": 0}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gpu = {"kind": "cuda", "name": p.name, "vram_gb": round(p.total_memory / 2**30, 1)}
        elif torch.backends.mps.is_available():
            gpu = {"kind": "mps", "name": "Apple GPU (shares system memory)", "vram_gb": 0}
    except Exception:
        pass
    disk_free = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    found = {"os": platform.system(), "arch": platform.machine(), "cores": cores,
             "ram_total_gb": round(total_gb, 1), "ram_free_gb": round(avail_gb, 1), "gpu": gpu,
             "disk_free_gb": round(disk_free, 1), "has_battery": bat is not None}
    rec_ram = max(1.0, min(total_gb * 0.25, avail_gb * 0.5))
    recommend = {
        "cores": max(1, min(cores // 2, cores - 2)),
        "ram_gb": round(int(rec_ram * 2) / 2, 1),
        "gpu": gpu["kind"] is not None,
        "vram_gb": int(gpu["vram_gb"] * 0.5) if gpu["kind"] == "cuda" else 0,
        "disk_gb": int(max(1, min(5, disk_free * 0.1))),
        "bandwidth_gb": 2, "schedule": "idle", "pause_on_battery": True, "pause_when_hot": True,
    }
    # What we actually start at: gentler than the recommendation. People can move up.
    start = {**recommend, "gpu": False, "cores": max(1, recommend["cores"] // 2), "ram_gb": max(0.5, round(int(recommend["ram_gb"]) / 2 * 2) / 2 or 0.5),
             "vram_gb": recommend["vram_gb"] // 2, "disk_gb": min(2, recommend["disk_gb"]), "bandwidth_gb": 1}
    limits = {"cores": [1, max(1, cores - 1)], "ram_gb": [0.5, round(max(1, total_gb * 0.6), 1)],
              "vram_gb": [0, int(gpu["vram_gb"] * 0.9)], "disk_gb": [1, max(1, int(disk_free * 0.5))],
              "bandwidth_gb": [0.5, 50]}
    return {"found": found, "recommend": recommend, "start": start, "limits": limits}
