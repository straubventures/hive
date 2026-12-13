"""The worker loop: ask for a task, verify it, train it in a sandbox, send the
weight change back. The only network peer is the Hive server."""
import json, os, platform, secrets, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
import psutil, requests
from hive_core import signing
from hive_core.signing import sha256
from . import config, guard

_unshare_ok = None


def linux_no_network() -> bool:
    """Whether this Linux lets an ordinary user give the trainer its own empty network (user namespaces)."""
    global _unshare_ok
    if _unshare_ok is None:
        try:
            _unshare_ok = bool(shutil.which("unshare")) and subprocess.run(
                ["unshare", "--user", "--map-root-user", "--net", "true"], capture_output=True, timeout=5).returncode == 0
        except Exception:
            _unshare_ok = False
    return _unshare_ok


SANDBOX = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{task}") (subpath "/private/var/folders") (subpath "/private/tmp") (literal "/dev/null"))
(deny file-read* (subpath "{home}"))
(allow file-read-metadata)
(allow file-read* (subpath "{task}") (subpath "{hive}") (subpath "{py}") (subpath "{code}"))
"""


OFFLINE = "Can't reach the Hive server right now (it may be restarting, or your internet is down). Trying again shortly."


class Offline(RuntimeError):
    pass


class Client:
    def __init__(self):
        self.k = config.key()
        self.pub = self.k.id  # member id (hash of public keys)
        self.http = requests.Session()

    def post(self, path, obj=None, raw=None, extra=None, timeout=60, patience=8, on_wait=None):
        """Signed POST. Retries network failures and 5xx with the SAME body (and so the same
        idempotency key / task id) and a fresh signature, so a retry never double-applies.
        Keeps trying for `patience` seconds (backoff capped at 20 s); on_wait(text) is told why."""
        if raw is None:
            obj = dict(obj or {})
            obj.setdefault("idem", secrets.token_urlsafe(16))
        body = raw if raw is not None else json.dumps(obj).encode()
        t0, delay = time.time(), 1
        while True:
            h = signing.auth_headers(self.k, "POST", path, body) | {"Content-Type": "application/octet-stream" if raw is not None else "application/json"}
            h |= extra or {}
            try:
                r = self.http.post(config.SERVER + path, data=body, headers=h, timeout=timeout)
                if r.status_code < 500 or time.time() - t0 >= patience:
                    break
                why = "The Hive server is having trouble"
            except (requests.ConnectionError, requests.Timeout) as e:
                if time.time() - t0 >= patience:
                    raise Offline(OFFLINE) from e
                why = "Can't reach the Hive server"
            if on_wait:
                on_wait(f"{why}; trying again (keeping your finished work)")
            time.sleep(min(delay, 20, max(0.0, patience - (time.time() - t0)) + 0.1)); delay *= 2
        if r.status_code >= 400:
            raise RuntimeError(f"{r.status_code}: {r.json().get('detail', r.text) if 'json' in r.headers.get('content-type','') else r.text[:200]}")
        return r.json()

    def get(self, path, timeout=60, raw=False):
        r = self.http.get(config.SERVER + path, timeout=timeout)
        r.raise_for_status()
        return r.content if raw else r.json()


class Worker:
    def __init__(self):
        self.c = Client()
        self.status = {"state": "starting", "detail": "", "task": None, "progress": None, "last": None,
                       "balance": None, "fp": signing.fingerprint(self.c.pub), "log": []}
        self.proc = None
        self.paused = False
        self.stop_flag = threading.Event()
        self.server_pub = config.SERVER_PUB

    def log(self, msg):
        self.status["log"] = ([{"t": time.strftime("%H:%M:%S"), "m": msg}] + self.status["log"])[:40]

    def set(self, state, detail=""):
        self.status.update(state=state, detail=detail)

    def hello(self):
        s = config.settings()
        r = self.c.post("/api/worker/hello", {"offer": {k: s[k] for k in ["cores", "ram_gb", "gpu", "vram_gb", "disk_gb"]},
                                             **({"ref": s["ref"]} if s.get("ref") else {})})
        self.status["invites"] = {k: r.get(k) for k in ["ref_code", "referrals", "referral_cap", "referral_bonus", "invited_progress"]}
        if not self.server_pub:
            self.server_pub = r["server_key"]  # trust on first use, then pinned
            p = config.HOME / "server_pub"
            if p.exists():
                self.server_pub = p.read_text().strip()
            else:
                p.write_text(self.server_pub)
        self.status["balance"] = r["credits"]
        return r

    # -------- bandwidth accounting --------
    def count_bytes(self, n):
        st = config.state()
        day = time.strftime("%Y-%m-%d")
        if st["day"] != day:
            st.update(day=day, bytes_today=0)
        st["bytes_today"] += n
        config.save_state(st)

    def over_bandwidth(self, s):
        st = config.state()
        return st["day"] == time.strftime("%Y-%m-%d") and st["bytes_today"] > s["bandwidth_gb"] * 1e9

    # -------- downloads: content-addressed, verified, cached by hash --------
    def cache_dir(self) -> Path:
        return config.CACHE / "blobs"

    def cache_cap(self) -> float:
        """Bytes the blob cache may use: the smaller of the disk you offered and HIVE_CACHE_GB (2)."""
        s = config.settings()
        return min(float(s.get("disk_gb", 2)), float(os.environ.get("HIVE_CACHE_GB", 2))) * 1e9

    def download(self, url) -> bytes:
        """`url` is either a path on the Hive server or an absolute https URL the signed task
        gave us (a short-lived storage link). Absolute links get no Hive headers or cookies."""
        if url.startswith("/"):
            return self.c.get(url, raw=True, timeout=300)
        if not url.startswith(("https://", "http://")):
            raise RuntimeError("unsupported download link")
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        return r.content

    def fetch(self, url, want_sha, dest: Path, src=None):
        """Get one blob by its SHA-256 (from the signed task): local cache first, then the fast
        link (`src`), then the Hive server (`url`). Nothing is used unless its hash matches."""
        cache = self.cache_dir() / want_sha
        try:
            if cache.exists():
                raw = cache.read_bytes()
                if sha256(raw) == want_sha:
                    os.utime(cache)  # most recently used
                    dest.write_bytes(raw)
                    return "cache"
                cache.unlink(missing_ok=True)
        except OSError:
            pass
        err = None
        for where, u in (("fast", src), ("server", url)):
            if not u:
                continue
            try:
                raw = self.download(u)
            except Exception as e:  # network trouble, expired link, 404: try the next source
                err = e; continue
            self.count_bytes(len(raw))
            if sha256(raw) != want_sha:
                err = RuntimeError("download did not match its published hash; refusing it"); continue
            dest.write_bytes(raw)
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(".part")
                tmp.write_bytes(raw); os.replace(tmp, cache)
                self.trim_cache(keep=cache)
            except OSError:
                pass
            return where
        raise err or RuntimeError("no download link")

    def trim_cache(self, keep=None):
        """Least recently used first, until the cache fits its cap."""
        cap = self.cache_cap()
        files = sorted((p for p in self.cache_dir().glob("*") if p.is_file()), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= cap:
                break
            if p != keep:
                total -= p.stat().st_size; p.unlink(missing_ok=True)

    # -------- one task --------
    def run_task(self, task, s):
        d = config.CACHE / "tasks" / task["task_id"]
        d.mkdir(parents=True, exist_ok=True)
        try:
            self.set("downloading", task["title"])
            self.fetch(task["weights"]["url"], task["weights"]["sha256"], d / "weights.safetensors", task["weights"].get("src"))
            self.fetch(task["shard"]["url"], task["shard"]["sha256"], d / "shard.bin", task["shard"].get("src"))
            (d / "task.json").write_text(json.dumps({**task, "limits": {k: s[k] for k in ["cores", "ram_gb", "gpu", "vram_gb"]}}))
            ef_keep = self.ef_path(task)
            if ef_keep and ef_keep.exists():  # error feedback: the part of earlier uploads that wasn't sent
                shutil.copyfile(ef_keep, d / "ef.safetensors")
            code = Path(__file__).resolve().parents[1]
            core = Path(sys.modules["hive_core"].__file__).resolve().parents[1]
            cmd = [sys.executable, "-m", "hive_worker.train_job", str(d)]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join({str(code), str(core)})}
            if platform.system() == "Darwin" and shutil.which("sandbox-exec"):
                prof = SANDBOX.format(task=d.resolve(), home=Path.home(), hive=config.HOME.resolve(),
                                      py=Path(sys.prefix).resolve(), code=code)
                prof += f'(allow file-read* (subpath "{core}") (subpath "{Path(sys.base_prefix).resolve()}"))\n'
                cmd = ["sandbox-exec", "-p", prof] + cmd
            elif platform.system() == "Linux" and linux_no_network():
                cmd = ["unshare", "--user", "--map-root-user", "--net"] + cmd  # own empty network: no internet
            self.set("training", task["title"])
            self.log(f"training {task['title']} · round {task['round']}")
            self.proc = subprocess.Popen(cmd, env=env, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            ps = psutil.Process(self.proc.pid)
            cap = s["ram_gb"] * 2**30
            held, held_since = 0.0, None  # seconds the trainer spent suspended (not this computer's speed)
            while self.proc.poll() is None:
                time.sleep(1)
                why = guard.blocked(config.settings())
                if why and why != "stopped" and not self.paused:
                    self.suspend(True); self.set("paused", why); self.log(f"paused: {why}"); held_since = time.time()
                elif not why and self.paused:
                    self.suspend(False); self.set("training", task["title"]); self.log("resumed")
                    held += time.time() - (held_since or time.time()); held_since = None
                if why == "stopped" or self.stop_flag.is_set():
                    self.kill(); raise RuntimeError("stopped by you")
                if time.time() > task["expires"] - 30:
                    self.kill(); raise RuntimeError("task took too long (paused past its lease); skipping")
                try:
                    rss = sum(p.memory_info().rss for p in [ps] + ps.children(recursive=True))
                except psutil.Error:
                    rss = 0
                if rss > cap * 1.15:
                    self.kill(); raise RuntimeError(f"task needed more memory than you offered ({rss/2**30:.1f} GB); skipped")
                try:
                    self.status["progress"] = json.loads((d / "progress.json").read_text())
                except (OSError, ValueError):
                    pass
            if self.proc.returncode != 0:
                out = self.proc.stdout.read().decode(errors="replace")
                (config.HOME / "last_error.log").write_text(out)
                out = out.strip().splitlines()[-1][-300:] if out.strip() else ""
                raise RuntimeError(f"trainer exited with code {self.proc.returncode}: {out}")
            res = json.loads((d / "result.json").read_text())
            if held_since:
                held += time.time() - held_since
            if held > 0 and isinstance(res.get("seconds"), (int, float)):  # train_job's clock ran while it was stopped
                res["paused_s"] = round(held, 1)
                res["seconds"] = round(max(0.1, res["seconds"] - held), 1)
            delta = (d / "delta.safetensors").read_bytes()
            if ef_keep and (d / "ef_out.safetensors").exists():
                ef_keep.parent.mkdir(parents=True, exist_ok=True)
                os.replace(d / "ef_out.safetensors", ef_keep)
                for old in sorted(ef_keep.parent.glob("*.safetensors"), key=lambda p: p.stat().st_mtime)[:-3]:
                    old.unlink(missing_ok=True)  # keep it for the 3 most recent projects only
            self.set("uploading", task["title"])
            self.count_bytes(len(delta))
            r = self.c.post(f"/api/worker/submit/{task['task_id']}", raw=delta,
                            extra={"X-Hive-Meta": json.dumps(res)}, timeout=300,
                            patience=180, on_wait=lambda m: self.set("uploading", f"{task['title']}: {m}"))
            self.status["balance"] = r["balance"]
            st = config.state()
            if r["accepted"]:
                st["tasks_done"] += 1; st["credits_earned"] = round(st["credits_earned"] + r["credits"], 3)
                config.save_state(st)
            if r.get("skipped"):  # the round finished (or the project paused) first: no penalty, just take a new piece
                self.log(r["reason"])
                return
            self.status["last"] = {**res, **r, "title": task["title"], "round": task["round"], "task_id": task["task_id"]}
            self.log(("✓ +" + str(r["credits"]) + " credits · " if r["accepted"] else "✗ ") + r["reason"])
        finally:
            self.proc = None
            self.paused = False
            self.status["progress"] = None
            shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def ef_path(task):
        """Where this project's error-feedback residual lives between pieces (None if not used)."""
        up = task.get("upload") or {}
        jid = str(task.get("job_id", ""))
        if up.get("codec") != "q8" or not up.get("error_feedback") or not jid.replace("-", "").isalnum():
            return None
        return config.HOME / "ef" / f"{jid}.safetensors"

    def suspend(self, on):
        if self.proc:
            try:
                for p in [psutil.Process(self.proc.pid)] + psutil.Process(self.proc.pid).children(recursive=True):
                    if hasattr(signal, "SIGSTOP"):
                        p.send_signal(signal.SIGSTOP if on else signal.SIGCONT)
                    else:  # Windows has no stop signal
                        p.suspend() if on else p.resume()
            except psutil.Error:
                pass
        self.paused = on

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.suspend(False)
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    # -------- loop --------
    def loop(self):
        backoff = 5
        skip = {}
        while not self.stop_flag.is_set():
            s = config.settings()
            try:
                if self.status["balance"] is None:
                    self.hello()
                why = guard.blocked(s)
                if why:
                    self.set("waiting" if why != "stopped" else "stopped", why); time.sleep(5); continue
                if self.over_bandwidth(s):
                    self.set("waiting", "daily bandwidth limit reached"); time.sleep(60); continue
                self.set("asking", "looking for work")
                skip = {k: v for k, v in skip.items() if v > time.time()}
                r = self.c.post("/api/worker/task", {"ram_gb": s["ram_gb"], "skip_jobs": list(skip), "sizing": 1})  # we run task["steps"]
                if not r.get("task"):
                    self.set("waiting", r.get("reason") or "no work right now"); time.sleep(r.get("retry_in", 60)); continue
                if not signing.verify(self.server_pub, r["task"].encode(), r["sig"]):
                    raise RuntimeError("task signature invalid; refusing it")
                t = json.loads(r["task"])
                self.status["task"] = {k: t[k] for k in ["job_id", "title", "round", "credits"]}
                try:
                    self.run_task(t, s)
                except RuntimeError as e:
                    if "more memory" in str(e):
                        skip[t["job_id"]] = time.time() + 3600
                    raise
                backoff = 5
            except Exception as e:
                if isinstance(e, (requests.ConnectionError, requests.Timeout)):
                    e = Offline(OFFLINE)
                self.set("error", str(e)[:300]); self.log(f"problem: {str(e)[:200]}")
                time.sleep(backoff); backoff = min(backoff * 2, 300)
                self.status["balance"] = None if "401" in str(e) else self.status["balance"]
