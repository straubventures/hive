"""In-app updates. The server publishes the newest worker source's fingerprint, signed with
its key; the app checks the signature against the key pinned at install, downloads the
source, checks the fingerprint, installs it into its own environment and restarts."""
import hashlib, io, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
from hive_core import signing
from . import config

MARK = config.HOME / "installed_sha"


def installed() -> str:
    try:
        return MARK.read_text().strip()
    except OSError:
        return ""


def check(http, server_pub) -> dict:
    r = http.get(config.SERVER + "/api/worker/version", timeout=20)
    r.raise_for_status()
    v = r.json()
    if not server_pub or not signing.verify(server_pub, f"hive-worker-src:{v['sha']}".encode(), v["sig"]):
        raise RuntimeError("update notice wasn't signed by the Hive server; ignoring it")
    mine = installed()
    return {"latest": v["sha"], "installed": mine, "available": bool(mine) and v["sha"] != mine}


def apply(http, server_pub):
    info = check(http, server_pub)
    if not info["available"]:
        return info
    raw = http.get(config.SERVER + "/dl/hive-src.tar.gz", timeout=120).content
    if hashlib.sha256(raw).hexdigest() != info["latest"]:
        raise RuntimeError("the download didn't match its signed fingerprint; nothing was changed")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            try:
                tar.extractall(tmp, filter="data")
            except TypeError:  # Python without extraction filters: names are checked instead
                for m in tar.getmembers():
                    if m.name.startswith(("/", "..")) or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                        raise RuntimeError("unexpected file in update")
                tar.extractall(tmp)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
                        str(Path(tmp) / "core"), str(Path(tmp) / "worker")], check=True)
    MARK.write_text(info["latest"])
    return {**info, "applied": True}


def restart():
    os.execv(sys.executable, [sys.executable, "-m", "hive_worker", "--no-open"])
