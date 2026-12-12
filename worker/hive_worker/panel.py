"""Local control panel at http://127.0.0.1:7777 — only reachable from this
computer. Websites can't drive it: every change needs a per-launch token."""
import json, secrets, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from hive_core import signing
from . import config, detect, update

TOKEN = secrets.token_urlsafe(24)
HTML = Path(__file__).with_name("panel.html")


_cpu = {}


def usage(worker):
    """Real figures for the training process: share of the whole computer's processor, and memory."""
    import psutil
    p = worker.proc
    if not p or p.poll() is not None:
        return {"active": False}
    try:
        ps = _cpu.get(p.pid)
        if ps is None:
            ps = _cpu[p.pid] = psutil.Process(p.pid); ps.cpu_percent(None)
        cpu = ps.cpu_percent(None) / (psutil.cpu_count() or 1)
        return {"active": True, "cpu_pct": round(cpu, 1), "ram_gb": round(sum(x.memory_info().rss for x in [ps] + ps.children(recursive=True)) / 2**30, 2),
                "paused": ps.status() == psutil.STATUS_STOPPED}
    except Exception:
        return {"active": False}


def make_handler(worker):
    det = {"v": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # no request logs
            pass

        def ok_host(self):
            return self.headers.get("Host", "") in (f"127.0.0.1:{config.PANEL_PORT}", f"localhost:{config.PANEL_PORT}")

        def send(self, code, obj=None, body=None, ctype="application/json"):
            b = body if body is not None else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; connect-src 'self'")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(b)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if not self.ok_host():
                return self.send(403, {"error": "forbidden"})
            p = self.path.split("?")[0]
            if p == "/":
                html = HTML.read_text().replace("__TOKEN__", TOKEN).replace("__SERVER__", config.SERVER)
                return self.send(200, body=html.encode(), ctype="text/html; charset=utf-8")
            if p == "/api/state":
                if det["v"] is None:
                    det["v"] = detect.detect()
                return self.send(200, {"status": worker.status, "settings": config.settings(), "detect": det["v"], "usage": usage(worker),
                                       "local": config.state(), "server": config.SERVER, "pub": worker.c.pub})
            if p == "/api/update":
                try:
                    return self.send(200, update.check(worker.c.http, worker.server_pub or config.SERVER_PUB))
                except Exception as e:
                    return self.send(200, {"available": False, "error": str(e)[:200]})
            proxied = {"/api/catalog": "/api/catalog", "/api/stats": "/api/stats", "/api/jobs": "/api/jobs",
                       "/api/me": f"/api/whoami/{worker.c.pub}", "/api/config": "/api/config"}
            if p in proxied:
                try:
                    return self.send(200, worker.c.get(proxied[p]))
                except Exception as e:
                    return self.send(502, {"error": str(e)[:200]})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.ok_host() or not secrets.compare_digest(self.headers.get("X-Panel-Token", ""), TOKEN):
                return self.send(403, {"error": "forbidden"})
            p = self.path
            try:
                o = self.body()
                if p == "/api/detect":
                    det["v"] = detect.detect()
                    return self.send(200, det["v"])
                if p == "/api/settings":
                    d = det["v"] or detect.detect()
                    s = config.settings()
                    for k, (lo, hi) in d["limits"].items():
                        if k in o:
                            s[k] = max(lo, min(hi, float(o[k])))
                    s["cores"] = int(s["cores"])
                    for k in ["gpu", "pause_on_battery", "pause_when_hot"]:
                        if k in o:
                            s[k] = bool(o[k])
                    if o.get("schedule") in ("always", "idle", "hours"):
                        s["schedule"] = o["schedule"]
                    if isinstance(o.get("hours"), list) and len(o["hours"]) == 2:
                        s["hours"] = [int(h) % 24 for h in o["hours"]]
                    if "enabled" in o:
                        s["enabled"] = bool(o["enabled"])
                    s["configured"] = True
                    config.save_settings(s)
                    if s["enabled"]:
                        worker.status["balance"] = None  # re-announce new offer
                    return self.send(200, s)
                if p == "/api/estimate":
                    r = worker.c.http.post(config.SERVER + "/api/estimate", json=o, timeout=30)
                    return self.send(r.status_code, r.json())
                if p == "/api/propose":
                    r = worker.c.post("/api/propose/model", o)
                    try:
                        worker.status["balance"] = worker.c.get(f"/api/whoami/{worker.c.pub}")["stored_record"]["credits"]
                    except Exception:
                        pass
                    return self.send(200, r)
                if p == "/api/propose-dataset":
                    return self.send(200, worker.c.post("/api/propose/dataset", o))
                if p == "/api/donate":
                    r = worker.c.post("/api/donate", o)
                    if "balance" in r:
                        worker.status["balance"] = r["balance"]  # header and totals update on the next poll
                    return self.send(200, r)
                if p == "/api/vote":
                    return self.send(200, worker.c.post("/api/vote", o))
                if p == "/api/update":
                    res = update.apply(worker.c.http, worker.server_pub or config.SERVER_PUB)
                    if res.get("applied"):
                        worker.stop_flag.set(); worker.kill()
                        threading.Timer(1.0, update.restart).start()  # reply first, then restart into the new version
                    return self.send(200, res)
                if p == "/api/backup":
                    return self.send(200, {"key": config.KEYFILE.read_bytes().hex()})
                if p == "/api/restore":
                    raw = bytes.fromhex(o["key"].strip())
                    signing.Identity(raw)
                    config.KEYFILE.write_bytes(raw)
                    worker.c.__init__()
                    worker.status.update(balance=None, fp=signing.fingerprint(worker.c.pub))
                    return self.send(200, {"fp": worker.status["fp"]})
                if p == "/api/forget":
                    worker.c.post("/api/me/forget", {})
                    return self.send(200, {"ok": True})
            except Exception as e:
                return self.send(400, {"error": str(e)[:300]})
            self.send(404, {"error": "not found"})

    return H


def serve(worker):
    srv = ThreadingHTTPServer(("127.0.0.1", config.PANEL_PORT), make_handler(worker))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
