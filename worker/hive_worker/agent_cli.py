"""Commands that work without a browser, for people and for AI agents.

Every command prints plain text, or JSON with --json, and never asks a question.
"""
import json, os, signal, subprocess, sys, time
from pathlib import Path
from . import config

PIDFILE = config.HOME / "hive.pid"
LOGFILE = config.HOME / "hive.log"
LABEL = "net.thehivenet.worker"
SHARES = ("gentle", "recommended", "max")


def _out(obj, as_json, text=None):
    print(json.dumps(obj, indent=2) if as_json or text is None else text)


def _flag(args, name, default=None):
    if name in args and args.index(name) + 1 < len(args):
        return args[args.index(name) + 1]
    for a in args:
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _hive_cmd():
    exe = config.HOME / "venv" / "bin" / "hive"
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "hive_worker"]


def _panel(path="/api/state", timeout=2):
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{config.PANEL_PORT}{path}", headers={"Host": f"127.0.0.1:{config.PANEL_PORT}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def running():
    try:
        _panel(timeout=1)
        return True
    except Exception:
        return False


# ---------- setup ----------
def setup(args):
    """hive setup --share gentle|recommended|max [--schedule always|idle|hours] [--hours 22-7] [--gpu]"""
    from .detect import detect
    share = _flag(args, "--share", "gentle")
    if share not in SHARES:
        sys.exit(f"--share must be one of {', '.join(SHARES)}")
    d = detect()
    base = {"gentle": d["start"], "recommended": d["recommend"],
            "max": {k: hi for k, (lo, hi) in d["limits"].items()}}[share]
    s = config.settings()
    for k, (lo, hi) in d["limits"].items():
        if k in base:
            s[k] = max(lo, min(hi, float(base[k])))
    s["cores"] = int(s["cores"])
    note = ""
    try:  # make sure at least the smallest project in training fits, if this computer allows it
        from .runner import Client
        need = min(j["memory_mb"] for j in Client().get("/api/jobs") if j.get("status") == "running" and j.get("kind") != "ops")
        lo, hi = d["limits"]["ram_gb"]
        if s["ram_gb"] * 1024 < need:
            want = -(-need // 512) / 2  # round up to the next half GB
            if want <= hi:
                note = f" Memory raised to {want} GB so it fits today's smallest project."
                s["ram_gb"] = want
            else:
                note = f" Note: today's projects need {need / 1024:.1f} GB, more than this computer can offer, so it will wait for smaller ones."
    except Exception:
        pass
    s["gpu"] = "--gpu" in args or (share != "gentle" and bool(d["recommend"].get("gpu")))
    sched = _flag(args, "--schedule", "always" if share == "max" else s.get("schedule", "idle"))
    if sched not in ("always", "idle", "hours"):
        sys.exit("--schedule must be always, idle or hours")
    s["schedule"] = sched
    hrs = _flag(args, "--hours")
    if hrs:
        a, b = hrs.split("-")
        s["hours"] = [int(a) % 24, int(b) % 24]
    s.update(enabled=True, configured=True)
    config.save_settings(s)
    out = {"ok": True, "share": share, "settings": {k: s[k] for k in ["cores", "ram_gb", "gpu", "vram_gb", "disk_gb", "bandwidth_gb", "schedule", "hours"]},
           "computer": d["found"], "running": running(), "note": note.strip()}
    _out(out, "--json" in args, f"Hive set to share '{share}': {s['cores']} cores, {s['ram_gb']} GB memory"
         f"{', graphics chip' if s['gpu'] else ''}, schedule {sched}.{note} "
         + ("It applies from the next piece of work." if out["running"] else "Start it with: hive start --background"))


# ---------- start / stop ----------
def start(args):
    if running():
        _out({"ok": True, "already_running": True}, "--json" in args, "Hive is already running.")
        return True
    if "--background" not in args:
        return None  # caller runs it in the foreground
    config.ensure()
    log = open(LOGFILE, "ab")
    p = subprocess.Popen(_hive_cmd() + ["--no-open"], stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    PIDFILE.write_text(str(p.pid))
    for _ in range(40):
        if running():
            break
        time.sleep(0.5)
    ok = running()
    _out({"ok": ok, "pid": p.pid, "log": str(LOGFILE), "panel": f"http://127.0.0.1:{config.PANEL_PORT}/"}, "--json" in args,
         f"Hive is running in the background (pid {p.pid}). Panel: http://127.0.0.1:{config.PANEL_PORT}/ · log: {LOGFILE}" if ok
         else f"Hive didn't start; see {LOGFILE}")
    return True


def stop(args):
    pid = int(PIDFILE.read_text()) if PIDFILE.exists() else None
    stopped = False
    if pid:
        try:
            os.kill(pid, signal.SIGTERM); stopped = True
        except ProcessLookupError:
            pass
        PIDFILE.unlink(missing_ok=True)
    msg = "Stopped." if stopped else ("Hive is running but not as a background job: stop it where it runs, or with 'hive service remove'." if running() else "Hive wasn't running.")
    _out({"ok": True, "stopped": stopped}, "--json" in args, msg)


def pause(args, on):
    s = config.settings(); s["enabled"] = not on; config.save_settings(s)
    _out({"ok": True, "enabled": s["enabled"]}, "--json" in args, "Paused: no new work will start." if on else "Resumed.")


# ---------- status ----------
def status(args):
    s = config.settings()
    out = {"installed": True, "running": running(), "server": config.SERVER, "settings": s, "local": config.state()}
    if out["running"]:
        st = _panel()
        out.update(state=st["status"]["state"], detail=st["status"]["detail"], task=st["status"].get("task"),
                   credits=st["status"].get("balance"), member=st["status"].get("fp"), usage=st.get("usage"))
    if "--json" in args:
        return _out(out, True)
    if not out["running"]:
        return print(f"Hive is installed but not running. Start it with: hive start --background\nSharing: {s['cores']} cores, {s['ram_gb']} GB, enabled={s['enabled']}")
    t = out.get("task") or {}
    print(f"Hive is {out['state']}{': ' + out['detail'] if out['detail'] else ''}\n"
          f"Credits: {out.get('credits')} · member {out.get('member')}\n"
          + (f"Training: {t.get('title')} (round {t.get('round')})\n" if t else "")
          + f"Sharing: {s['cores']} cores, {s['ram_gb']} GB, schedule {s['schedule']}, enabled={s['enabled']}")


# ---------- server-side actions (signed with this computer's key) ----------
def _client():
    from .runner import Client
    return Client()


def _record(c) -> dict:
    """This member's stored record, or an empty one if the server hasn't seen this key yet."""
    try:
        return c.get(f"/api/whoami/{c.pub}").get("stored_record") or {}
    except Exception as e:
        if "404" in str(e) or "Not Found" in str(e):
            return {}
        raise


def projects(args):
    c = _client()
    jobs = [j for j in c.get("/api/jobs") if j.get("kind") != "ops" and j["status"] in ("checking", "running", "review", "paused", "done")]
    out = [{k: j.get(k) for k in ["id", "title", "status", "votes", "credits_left", "share", "params", "val_loss"]}
           | {"page": f"{config.SERVER}/model.html?id={j['id']}",
              "download": f"{config.SERVER}/api/jobs/{j['id']}/package.zip" if j.get("round") else None} for j in jobs]
    if "--json" in args:
        return _out(out, True)
    for j in out:
        how = f"{j['credits_left']} credits left (trains first)" if (j.get("credits_left") or 0) > 0 else f"{j.get('votes') or 0} votes"
        print(f"{j['id']:<22} {j['status']:<8} {how:<32} {j['title']}")


def balance(args):
    c = _client()
    rec = _record(c)
    from hive_core.signing import fingerprint
    out = {"member": fingerprint(c.pub), "credits": rec.get("credits", 0),
           "work_credits": rec.get("work_credits", 0), "can_vote": rec.get("work_credits", 0) >= 500}
    _out(out, "--json" in args, f"{out['credits']} credits ({out['work_credits']} earned by work). "
         + ("You can vote." if out["can_vote"] else f"Voting opens at 500 credits of work."))


def datasets(args):
    import requests
    ds = [{k: d.get(k) for k in ["id", "name", "kind", "license", "source_url", "description"]}
          for d in requests.get(config.SERVER + "/api/datasets", timeout=30).json() if d.get("status") == "approved"]
    if "--json" in args:
        return _out(ds, True)
    for d in ds:
        print(f"{d['id']:<24} {d['kind']:<6} {d['name']} ({d['license']})")


def propose(args):
    """hive propose --title T --purpose P --dataset ID [--size story-small|story-medium|image-small] [--dry-run]"""
    import requests
    title, purpose, ds = _flag(args, "--title"), _flag(args, "--purpose"), _flag(args, "--dataset")
    size = _flag(args, "--size")
    if not (title and purpose and ds):
        sys.exit("usage: hive propose --title T --purpose P --dataset ID [--size story-small|story-medium|image-small] [--dry-run]")
    presets = requests.get(config.SERVER + "/api/presets", timeout=30).json()
    dsets = {d["id"]: d for d in requests.get(config.SERVER + "/api/datasets", timeout=30).json() if d.get("status") == "approved"}
    if ds not in dsets:
        sys.exit(f"{ds} isn't an approved dataset; see: hive datasets")
    kind = dsets[ds]["kind"]
    size = size or ("story-small" if kind == "text" else "image-small")
    if size not in presets or presets[size]["kind"] != kind:
        sys.exit(f"--size must be one of: {', '.join(k for k, p in presets.items() if p['kind'] == kind)} for a {kind} dataset")
    recipe = {**presets[size]["recipe"], "dataset": ds}
    est = requests.post(config.SERVER + "/api/estimate", json=recipe, timeout=30).json()
    c = _client()
    have = _record(c).get("credits", 0)
    plan = {"title": title, "purpose": purpose, "dataset": ds, "size": size, "params": est["params"], "cost": est["cost"], "your_credits": have}
    if "--dry-run" in args or have < est["cost"]:
        plan["ok"] = have >= est["cost"]
        if have < est["cost"]:
            plan["note"] = f"needs {est['cost']} credits; this member has {have}. Earn more by helping, or ask others to donate after it's approved."
        _out(plan, "--json" in args, "\n".join(f"{k}: {v}" for k, v in plan.items()))
        if not plan["ok"]:
            sys.exit(1)
        return
    r = c.post("/api/propose/model", {"title": title, "purpose": purpose, "recipe": recipe})
    out = {**plan, "ok": True, "id": r["id"], "status": r["status"], "page": f"{config.SERVER}/model.html?id={r['id']}"}
    _out(out, "--json" in args, f"Proposed: {title} ({r['id']}). It's being checked automatically and will start on its own if the checks pass "
         f"(otherwise a person looks at it). {est['cost']} credits reserved; refunded if it doesn't go ahead. Check on it: hive projects. Page: {out['page']}")


def suggest_dataset(args):
    """hive suggest-dataset --name N --url https://... --license L --kind text|image --description D"""
    o = {"name": _flag(args, "--name"), "source_url": _flag(args, "--url"), "license": _flag(args, "--license"),
         "kind": _flag(args, "--kind"), "description": _flag(args, "--description")}
    if not all(o.values()):
        sys.exit("usage: hive suggest-dataset --name N --url https://... --license L --kind text|image --description D")
    r = _client().post("/api/propose/dataset", o)
    _out({"ok": True, **r}, "--json" in args, f"Suggested {o['name']}. Reviewers check the source and licence before anyone can train on it.")


def vote(args):
    jid = next((a for a in args if not a.startswith("-")), None) or sys.exit("usage: hive vote PROJECT_ID")
    r = _client().post("/api/vote", {"job": jid})
    _out(r, "--json" in args, f"{'Voted for' if r['voted'] else 'Took back your vote for'} {jid}: it has {r['votes']} votes.")


def donate(args):
    pos = [a for a in args if not a.startswith("-")]
    if len(pos) < 2:
        sys.exit("usage: hive donate PROJECT_ID AMOUNT")
    r = _client().post("/api/donate", {"target": pos[0], "amount": float(pos[1])})
    _out(r, "--json" in args, f"Donated {pos[1]} credits to {pos[0]}. It has {r.get('credits_left')} credits left and trains first until they're used. Your balance: {r['balance']}.")


# ---------- run at login ----------
def service(args):
    action = next((a for a in args if a in ("install", "remove", "status")), "status")
    cmd = _hive_cmd() + ["--no-open"]
    if sys.platform == "darwin":
        plist = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
        if action == "install":
            plist.parent.mkdir(parents=True, exist_ok=True)
            items = "".join(f"<string>{c}</string>" for c in cmd)
            plist.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>{LABEL}</string>
<key>ProgramArguments</key><array>{items}</array>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
<key>ProcessType</key><string>Background</string><key>LowPriorityIO</key><true/><key>Nice</key><integer>10</integer>
<key>StandardOutPath</key><string>{LOGFILE}</string><key>StandardErrorPath</key><string>{LOGFILE}</string>
</dict></plist>
""")
            stop([]) if PIDFILE.exists() else None
            subprocess.run(["launchctl", "unload", str(plist)], capture_output=True)
            r = subprocess.run(["launchctl", "load", "-w", str(plist)], capture_output=True, text=True)
            return _out({"ok": r.returncode == 0, "file": str(plist)}, "--json" in args,
                        f"Hive now starts by itself when you log in (and restarts if it stops). File: {plist}" if r.returncode == 0 else r.stderr)
        if action == "remove":
            subprocess.run(["launchctl", "unload", "-w", str(plist)], capture_output=True)
            plist.unlink(missing_ok=True)
            return _out({"ok": True}, "--json" in args, "Hive no longer starts at login.")
        return _out({"installed": plist.exists(), "running": running()}, "--json" in args,
                    f"Start at login: {'on' if plist.exists() else 'off'} · running: {running()}")
    if sys.platform.startswith("win"):
        sys.exit("start at login isn't automatic on Windows yet: add 'hive --no-open' to Task Scheduler at log on")
    unit = Path.home() / ".config" / "systemd" / "user" / "hive.service"
    if action == "install":
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(f"[Unit]\nDescription=Hive volunteer training worker\n\n[Service]\nExecStart={' '.join(cmd)}\nRestart=always\nNice=10\n\n[Install]\nWantedBy=default.target\n")
        stop([]) if PIDFILE.exists() else None
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
        r = subprocess.run(["systemctl", "--user", "enable", "--now", "hive.service"], capture_output=True, text=True)
        return _out({"ok": r.returncode == 0, "file": str(unit)}, "--json" in args,
                    "Hive now starts by itself when you log in." if r.returncode == 0 else r.stderr)
    if action == "remove":
        subprocess.run(["systemctl", "--user", "disable", "--now", "hive.service"], capture_output=True)
        unit.unlink(missing_ok=True)
        return _out({"ok": True}, "--json" in args, "Hive no longer starts at login.")
    return _out({"installed": unit.exists(), "running": running()}, "--json" in args, f"Start at login: {'on' if unit.exists() else 'off'}")


COMMANDS = {"datasets": datasets, "propose": propose, "suggest-dataset": suggest_dataset, "setup": setup, "stop": stop, "status": status, "projects": projects, "balance": balance,
            "vote": vote, "donate": donate, "service": service,
            "pause": lambda a: pause(a, True), "resume": lambda a: pause(a, False)}
