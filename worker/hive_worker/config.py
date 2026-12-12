"""Local settings and identity. Everything lives in ~/.hive and nowhere else."""
import json, os, sys
from pathlib import Path
from hive_core import signing

HOME = Path(os.environ.get("HIVE_HOME", Path.home() / ".hive"))
CACHE = HOME / "cache"
KEYFILE = HOME / "identity.key"
SETTINGS = HOME / "settings.json"
STATE = HOME / "state.json"
_pinned = Path(__file__).with_name("pinned.json")
PINNED = json.loads(_pinned.read_text()) if _pinned.exists() else {}
SERVER = os.environ.get("HIVE_SERVER", PINNED.get("server", "http://127.0.0.1:8080")).rstrip("/")
SERVER_PUB = os.environ.get("HIVE_SERVER_PUB", PINNED.get("server_pub", ""))
PANEL_PORT = int(os.environ.get("HIVE_PANEL_PORT", 7777))

DEFAULTS = {"cores": 1, "ram_gb": 1.0, "gpu": False, "vram_gb": 0, "disk_gb": 2, "bandwidth_gb": 1,
            "schedule": "idle", "hours": [22, 7], "pause_on_battery": True, "pause_when_hot": True,
            "idle_minutes": 2, "enabled": False, "configured": False}


def ensure():
    HOME.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    os.chmod(HOME, 0o700)


def key() -> signing.Identity:
    ensure()
    if not KEYFILE.exists() or KEYFILE.stat().st_size != 64:
        KEYFILE.write_bytes(signing.Identity.generate().raw)
        os.chmod(KEYFILE, 0o600)
    return signing.Identity(KEYFILE.read_bytes())


def load(path, default):
    try:
        return {**default, **json.loads(path.read_text())}
    except (OSError, ValueError):
        return dict(default)


def settings():
    return load(SETTINGS, DEFAULTS)


def save_settings(s):
    ensure()
    SETTINGS.write_text(json.dumps(s, indent=2))


def state():
    return load(STATE, {"bytes_today": 0, "day": "", "tasks_done": 0, "credits_earned": 0.0})


def save_state(s):
    ensure()
    STATE.write_text(json.dumps(s))
