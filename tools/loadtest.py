"""Load test for one Hive coordinator: how many volunteer computers before it breaks?

Two parts:

  serve  Runs the real server app (server/app/main.py, unchanged) on a local port with an
         in-memory store whose backend sleeps like Firestore / GCS would (per-document RPCs,
         default 12 ms per write, 8 ms per read, 40 ms per blob put, 25 ms per blob get), plus
         instrumentation at GET /__lt/stats: event-loop lag, merge time per round, memory, and a
         sampling profile of every thread. Moderation stays off (dev default), so seeding needs
         no cloud access. Data goes to a temp dir that is deleted on exit.

  run    N simulated workers (asyncio + httpx), each with its own real hybrid identity, doing
         what the app does: hello, then lease a task -> download the weights (and its shard
         once) by hash -> "train" (sleep ~--piece seconds) -> submit a q8 update. Updates pass
         validation: for each (job, round) one real local run (Adam, the recipe's steps) is
         computed once on the real shard, then sent with a little noise per worker, so the CPU
         spent is the server's. Tiny recipes (small-cnn width 8) keep training cost out of it.

Example (two terminals, or background the first):
  PYTHONPATH=core:server .venv/bin/python tools/loadtest.py serve --port 8791
  PYTHONPATH=core:server .venv/bin/python tools/loadtest.py run --url http://127.0.0.1:8791 \
      --workers 200 --duration 120 --piece 20 --out /tmp/lt-200.json

Use --write-ms 0 --read-ms 0 --blob-ms 0 to see the pure CPU limit."""
import argparse, asyncio, collections, json, os, random, shutil, statistics, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]


# ============================== serve ==============================
class SlowMemBackend:
    """Per-document backend like Firestore: each call is one RPC (sleep), data kept in memory."""

    def __init__(self, write_s, read_s):
        self.w, self.r, self.d, self.lock = write_s, read_s, collections.defaultdict(dict), threading.Lock()
        self.calls = collections.Counter()

    def _rpc(self, s, kind):
        self.calls[kind] += 1
        if s:
            time.sleep(s)

    def load(self, col):  # main.py reloads everything ~75 s after start
        self._rpc(self.r, "load")
        with self.lock:
            return json.loads(json.dumps(self.d[col]))

    def save(self, col, id, doc):
        self._rpc(self.w, "save")
        with self.lock:
            self.d[col][id] = json.loads(json.dumps(doc))

    def delete(self, col, id):
        self._rpc(self.w, "delete")
        with self.lock:
            self.d[col].pop(id, None)

    def get(self, col, id):
        self._rpc(self.r, "get")
        with self.lock:
            return self.d[col].get(id)

    def incr(self, col, id, fields):
        self._rpc(self.w, "incr")
        with self.lock:
            doc = self.d[col].setdefault(id, {})
            for k, v in fields.items():
                doc[k] = doc.get(k, 0) + v

    def commit(self, ops):
        """One batched write (Firestore WriteBatch): one RPC for up to 500 operations."""
        self._rpc(self.w, "commit")
        self.calls["batched_ops"] += len(ops)
        with self.lock:
            for op, col, id, val in ops:
                if op == "put":
                    self.d[col][id] = json.loads(json.dumps(val))
                elif op == "delete":
                    self.d[col].pop(id, None)
                else:
                    doc = self.d[col].setdefault(id, {})
                    for k, v in val.items():
                        doc[k] = doc.get(k, 0) + v


def serve(a):
    import signal
    tmp = Path(tempfile.mkdtemp(prefix="hive-lt-"))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # uvicorn re-raises it after shutdown; exit cleanly
    try:
        _serve(a, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _serve(a, tmp):
    os.environ["HIVE_DATA"] = str(tmp)
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    import resource
    from app import store as S

    class SlowBlobs(S.LocalBlobs):
        def put(self, name, data):
            time.sleep(a.blob_ms / 1000); super().put(name, data)

        def get(self, name):
            time.sleep(a.blob_get_ms / 1000); return super().get(name)

        def delete(self, name):
            time.sleep(a.blob_ms / 1000); super().delete(name)

        def list(self, prefix):
            time.sleep(a.blob_get_ms / 1000); return super().list(prefix)

    backend = SlowMemBackend(a.write_ms / 1000, a.read_ms / 1000)

    def from_env():
        st = S.Store(backend)
        return st, SlowBlobs(tmp / "blobs")
    S.from_env = from_env
    from app import main
    import uvicorn
    from fastapi.routing import APIRoute

    lags, merges = collections.deque(maxlen=200_000), []
    prof = {"loop": collections.Counter(), "threads": collections.Counter(), "n_loop": 0, "n_threads": 0}
    loop_thread = threading.main_thread().ident

    real_merge = main.coord.merge

    def timed_merge(job):
        t = time.perf_counter()
        n = main.coord.st(job["id"]).count
        real_merge(job)
        merges.append({"job": job["id"], "round": job["round"], "updates": n, "s": round(time.perf_counter() - t, 4)})
    main.coord.merge = timed_merge

    def frames_label(f):
        """innermost repo frame (file:func) plus the innermost frame overall."""
        leaf = f"{Path(f.f_code.co_filename).name}:{f.f_code.co_name}"
        g = f
        while g is not None:
            fn = g.f_code.co_filename
            if str(ROOT) in fn and "/tools/" not in fn and "/.venv/" not in fn:
                rel = Path(fn).name
                return f"{rel}:{g.f_code.co_name}:{g.f_lineno} <- {leaf}" if g is not f else f"{rel}:{g.f_code.co_name}:{g.f_lineno}"
            g = g.f_back
        return leaf

    def sampler():
        me = threading.get_ident()
        while True:
            time.sleep(0.005)
            for tid, f in sys._current_frames().items():
                if tid == me:
                    continue
                lab = frames_label(f)
                if tid == loop_thread:
                    if lab.startswith(("selectors.py:select", "base_events.py:_run_once", "server.py:", "runners.py:")) and "<-" not in lab or lab.endswith("selectors.py:select"):
                        lab = "(idle: waiting for I/O)"
                    prof["loop"][lab] += 1; prof["n_loop"] += 1
                else:
                    if "thread.py:_worker" in lab or "threading.py:wait" in lab or lab.endswith(("sampler", "lagger")) or "_writer" in lab and "<-" not in lab:
                        continue
                    prof["threads"][lab] += 1; prof["n_threads"] += 1
    threading.Thread(target=sampler, daemon=True).start()

    async def lagger():
        while True:
            t = time.perf_counter()
            await asyncio.sleep(0.02)
            lags.append(time.perf_counter() - t - 0.02)
    @main.app.on_event("startup")
    async def _start_lagger():
        asyncio.get_running_loop().create_task(lagger())

    def pct(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0

    def stats():
        ls = list(lags)
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / 2**20
        except Exception:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        top = lambda c, n: {k: round(v / max(1, sum(c.values())), 3) for k, v in c.most_common(n)}
        return {"loop_lag_ms": {"p50": round(pct(ls, .5) * 1e3, 1), "p95": round(pct(ls, .95) * 1e3, 1),
                                "p99": round(pct(ls, .99) * 1e3, 1), "max": round(max(ls, default=0) * 1e3, 1),
                                "blocked_s_over_50ms": round(sum(x for x in ls if x > .05), 2), "samples": len(ls)},
                "rss_mb": round(rss, 1), "merges": merges[-500:],
                "store_docs": {c: len(v) for c, v in main.store.data.items()},
                "backend_calls": dict(backend.calls),
                "profile_loop": top(prof["loop"], 25), "profile_threads": top(prof["threads"], 25),
                "profile_samples": {"loop": prof["n_loop"], "threads": prof["n_threads"]}}

    def reset():
        lags.clear(); merges.clear(); backend.calls.clear()
        for k in ("loop", "threads"):
            prof[k].clear()
        prof["n_loop"] = prof["n_threads"] = 0
        return {"ok": True}
    for path, fn, m in (("/__lt/stats", stats, ["GET"]), ("/__lt/reset", reset, ["POST"])):
        main.app.router.routes.insert(0, APIRoute(path, fn, methods=m))
    print(f"loadtest server on :{a.port}, data {tmp}, pid {os.getpid()}", flush=True)
    uvicorn.run(main.app, host="127.0.0.1", port=a.port, log_level="warning", access_log=False,
                limit_concurrency=None, backlog=4096, timeout_keep_alive=120)


# ============================== run ==============================
REC = {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8}, "dataset": "lt-digits",
       "train": {"lr": 0.003, "batch_size": 16, "local_steps": 10, "rounds": 2000, "updates_per_round": 16,
                 "outer_lr": 0.7, "outer_momentum": 0.9}}


def _shard(n, seed):
    """Learnable synthetic digits: each class is a fixed pattern plus noise."""
    import numpy as np
    from safetensors.numpy import save
    rs = np.random.RandomState(seed)
    tpl = np.random.RandomState(7).rand(10, 1, 28, 28)
    y = rs.randint(0, 10, n)
    x = np.clip(tpl[y] * 200 + rs.rand(n, 1, 28, 28) * 55, 0, 255).astype(np.uint8)
    return save({"x": x, "y": y.astype(np.int64)})


def seed(url, token, njobs, upr):
    import httpx
    h = {"Authorization": f"Bearer {token}"}
    c = httpx.Client(base_url=url, headers=h, timeout=120)
    did = REC["dataset"]
    c.post("/api/admin/dataset", json={"id": did, "kind": "image", "name": "Load test digits", "license": "CC0",
                                        "source_url": "https://example.org/x", "description": "Synthetic digit patterns for the load test only."})
    if (c.get(f"/api/datasets/{did}").json().get("status")) != "approved":
        for i in range(4):
            c.post(f"/api/admin/dataset/{did}/shard", content=_shard(256, i)).raise_for_status()
        c.post(f"/api/admin/dataset/{did}/shard?val=1", content=_shard(128, 99)).raise_for_status()
        c.post("/api/admin/review", json={"kind": "dataset", "id": did, "decision": "approve", "notice_days": 0}).raise_for_status()
    rec = json.loads(json.dumps(REC)); rec["train"]["updates_per_round"] = upr
    for k in range(njobs):
        jid = f"lt-job-{k}"
        r = c.post("/api/admin/job", json={"id": jid, "title": f"Load test {k}", "purpose": "Load test project, synthetic digits.", "recipe": rec})
        if r.status_code == 200:
            c.post("/api/admin/review", json={"kind": "job", "id": jid, "decision": "approve"}).raise_for_status()


class Deltas:
    """One real local training run per (job, weights), reused by every simulated worker with noise."""

    def __init__(self, client):
        self.c, self.cache, self.locks, self.shards = client, {}, collections.defaultdict(asyncio.Lock), {}

    async def get(self, task):
        key = task["weights"]["sha256"]
        if key in self.cache:
            return random.choice(self.cache[key])
        async with self.locks[key]:
            if key not in self.cache:
                w = (await self.c.get(task["weights"]["url"])).content
                ss = task["shard"]["sha256"]
                if ss not in self.shards:
                    self.shards[ss] = (await self.c.get(task["shard"]["url"])).content
                self.cache[key] = await asyncio.to_thread(self._make, task, w, self.shards[ss])
                for k in list(self.cache)[:-12]:
                    self.cache.pop(k, None)
        return random.choice(self.cache[key])

    @staticmethod
    def _make(task, wraw, sraw):
        import torch
        from hive_core import models, weights, data, delta_codec
        r = task["recipe"]
        m = models.build(r["arch"], r["config"])
        weights.apply(m, weights.load(wraw))
        base = {k: v.clone() for k, v in weights.state(m).items()}
        sh = data.open_shard(task["data_kind"], sraw, r)
        opt = torch.optim.AdamW(m.parameters(), lr=r["train"]["lr"], weight_decay=0)
        g = torch.Generator().manual_seed(task["seed"])
        m.train()
        for _ in range(r["train"]["local_steps"]):
            loss = m.loss(sh.batch(r["train"]["batch_size"], g, "cpu"))
            opt.zero_grad(); loss.backward(); opt.step()
        d = {k: (v - base[k]).float() for k, v in weights.state(m).items()}
        out = []
        for _ in range(8):
            s = 1 + random.uniform(-0.15, 0.15)
            dd = {k: v * s + torch.randn_like(v) * float(v.abs().mean()) * 0.05 for k, v in d.items()}
            out.append(delta_codec.encode(dd)[0])
        return out


class Stats:
    def __init__(self):
        self.lat = collections.defaultdict(list)
        self.codes = collections.defaultdict(collections.Counter)
        self.reasons = collections.Counter()
        self.errors = collections.Counter()

    def add(self, ep, dt, code):
        self.lat[ep].append(dt)
        self.codes[ep][code] += 1


async def worker(i, ident, c, deltas, st, a, deadline):
    from hive_core import signing
    await asyncio.sleep(random.uniform(0, a.ramp))
    have_w = None

    async def call(ep, method, path, body=b"", extra=None, timeout=60):
        h = signing.auth_headers(ident, method, path, body) | (extra or {})
        t = time.perf_counter()
        try:
            r = await c.request(method, path, content=body, headers=h, timeout=timeout)
            st.add(ep, time.perf_counter() - t, r.status_code)
            return r
        except Exception as e:
            st.add(ep, time.perf_counter() - t, type(e).__name__)
            st.errors[f"{ep}: {type(e).__name__}"] += 1
            return None

    await call("hello", "POST", "/api/worker/hello", json.dumps({"offer": {"cores": 4, "ram_gb": 8, "client": "app"}}).encode())
    while time.time() < deadline:
        r = await call("task", "POST", "/api/worker/task", json.dumps({"ram_gb": 8}).encode())
        if r is None or r.status_code != 200:
            await asyncio.sleep(5); continue
        o = r.json()
        if not o.get("task"):
            st.reasons["no task: " + (o.get("reason") or "nothing to do")[:40]] += 1
            await asyncio.sleep(min(o.get("retry_in", 60), 10)); continue
        task = json.loads(o["task"])
        ws = task["weights"]
        if have_w != ws["sha256"]:  # each computer downloads the round's weights once
            t = time.perf_counter()
            try:
                rr = await c.get(ws.get("src") or ws["url"], timeout=60)
                st.add("blob", time.perf_counter() - t, rr.status_code); have_w = ws["sha256"]
            except Exception as e:
                st.add("blob", time.perf_counter() - t, type(e).__name__)
        raw = await deltas.get(task)
        await asyncio.sleep(a.piece * random.uniform(0.5, 1.5))
        if time.time() > deadline + a.piece:
            break
        r = await call("submit", "POST", f"/api/worker/submit/{task['task_id']}", raw,
                       {"X-Hive-Meta": json.dumps({"loss": 1.0, "steps": task["recipe"]["train"]["local_steps"]})}, timeout=300)
        if r is not None and r.status_code == 200:
            o = r.json()
            rs = o["reason"]
            st.reasons["accepted" if rs.startswith("accepted") else "skipped (no penalty)" if o.get("skipped")
                       else rs.split("(")[0].strip()[:60]] += 1


async def probe(c, st, deadline):
    while time.time() < deadline:
        t = time.perf_counter()
        try:
            r = await c.get("/api/config", timeout=30)
            st.add("probe /api/config", time.perf_counter() - t, r.status_code)
        except Exception as e:
            st.add("probe /api/config", time.perf_counter() - t, type(e).__name__)
        await asyncio.sleep(0.25)


async def client_lag(out, deadline):
    """The simulator's own event-loop lag: if this is high, the numbers measure the client, not the server."""
    while time.time() < deadline:
        t = time.perf_counter()
        await asyncio.sleep(0.05)
        out.append(time.perf_counter() - t - 0.05)


async def _run_part(a, n, with_probe, t0):
    """One simulator process: n workers on its own event loop."""
    import httpx
    from hive_core import signing
    idents = [signing.Identity.generate() for _ in range(n)]
    limits = httpx.Limits(max_connections=n + 20, max_keepalive_connections=n + 20)
    async with httpx.AsyncClient(base_url=a.url, limits=limits, timeout=60) as c:
        st, deltas = Stats(), Deltas(c)
        await asyncio.sleep(max(0.0, t0 - time.time()))
        deadline = t0 + a.duration
        clag = []
        extra = [probe(c, st, deadline)] if with_probe else []
        await asyncio.gather(client_lag(clag, deadline), *extra, *(worker(i, idn, c, deltas, st, a, deadline) for i, idn in enumerate(idents)))
    return {"lat": dict(st.lat), "codes": {k: dict(v) for k, v in st.codes.items()}, "reasons": dict(st.reasons),
            "errors": dict(st.errors), "clag": clag}


def _part_main(args):
    a, n, with_probe, t0 = args
    return asyncio.run(_run_part(a, n, with_probe, t0))


async def run(a):
    import httpx
    from concurrent.futures import ProcessPoolExecutor
    if a.seed:
        await asyncio.to_thread(seed, a.url, a.token, a.jobs, a.upr)
    async with httpx.AsyncClient(base_url=a.url, timeout=60) as c:
        try:
            await c.post("/__lt/reset")
        except Exception:
            pass
        procs = max(1, min(a.procs, a.workers))
        sizes = [a.workers // procs + (1 if i < a.workers % procs else 0) for i in range(procs)]
        t0 = time.time() + 2 + a.workers / 2000  # every process starts its clock together (after making keys)
        with ProcessPoolExecutor(procs) as ex:
            parts = await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(ex, _part_main, (a, n, i == 0, t0))
                                           for i, n in enumerate(sizes)))
        wall = time.time() - t0
        try:
            server = (await c.get("/__lt/stats")).json()
        except Exception:
            server = {}
    st, clag = Stats(), []
    for p in parts:
        for ep, xs in p["lat"].items():
            st.lat[ep] += xs
        for ep, cs in p["codes"].items():
            st.codes[ep].update(cs)
        st.reasons.update(p["reasons"]); st.errors.update(p["errors"]); clag += p["clag"]
    pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else 0
    eps = {}
    for ep, xs in st.lat.items():
        eps[ep] = {"n": len(xs), "rps": round(len(xs) / wall, 2), "p50_ms": round(pct(xs, .5) * 1e3, 1), "p95_ms": round(pct(xs, .95) * 1e3, 1),
                   "max_ms": round(max(xs) * 1e3, 1), "codes": {str(k): v for k, v in st.codes[ep].items()}}
    ms = server.get("merges", [])
    res = {"workers": a.workers, "procs": a.procs, "duration_s": round(wall), "piece_s": a.piece, "jobs": a.jobs, "upr": a.upr, "endpoints": eps,
           "client_lag_ms": {"p95": round(pct(clag, .95) * 1e3, 1), "max": round(max(clag, default=0) * 1e3, 1)},
           "reasons": dict(st.reasons), "errors": dict(st.errors),
           "merges": {"n": len(ms), "p50_s": round(statistics.median([m["s"] for m in ms]), 3) if ms else None,
                      "max_s": max((m["s"] for m in ms), default=None)},
           "server": {k: v for k, v in server.items() if k != "merges"}}
    print(f"\n== {a.workers} workers, {round(wall)} s, piece ~{a.piece} s ==")
    for ep, e in eps.items():
        print(f"  {ep:20s} n={e['n']:6d} {e['rps']:7.2f}/s  p50 {e['p50_ms']:8.1f} ms  p95 {e['p95_ms']:8.1f} ms  max {e['max_ms']:8.1f}  {e['codes']}")
    print("  outcomes:", dict(st.reasons))
    if st.errors:
        print("  errors:", dict(st.errors))
    print("  merges:", res["merges"], " simulator loop lag ms (high = numbers measure the simulator):", res["client_lag_ms"])
    if server:
        print("  loop lag:", server["loop_lag_ms"], " rss MB:", server["rss_mb"])
        print("  loop busy in:", list(server["profile_loop"].items())[:8])
        print("  threads busy in:", list(server["profile_threads"].items())[:8])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8791)
    s.add_argument("--write-ms", type=float, default=12)
    s.add_argument("--read-ms", type=float, default=8)
    s.add_argument("--blob-ms", type=float, default=40, help="sleep per blob put (GCS upload)")
    s.add_argument("--blob-get-ms", type=float, default=25)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8791")
    r.add_argument("--token", default="dev-admin")
    r.add_argument("--workers", type=int, default=50)
    r.add_argument("--duration", type=float, default=90)
    r.add_argument("--ramp", type=float, default=10, help="spread worker starts over this many seconds")
    r.add_argument("--piece", type=float, default=20, help="mean simulated training time per piece (s)")
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--upr", type=int, default=16, help="updates per round")
    r.add_argument("--no-seed", dest="seed", action="store_false")
    r.add_argument("--procs", type=int, default=4, help="simulator processes (one Python loop can't drive 1000 workers)")
    r.add_argument("--out")
    a = p.parse_args()
    serve(a) if a.cmd == "serve" else asyncio.run(run(a))


if __name__ == "__main__":
    main()
