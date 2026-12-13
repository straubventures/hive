"""Hive server: public registry, anonymous credit ledger, review queue and
training coordinator. Request logging is disabled; no IPs are read or stored."""
import asyncio, hashlib, io, json, os, re, secrets, threading, time
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException, Header, BackgroundTasks
from fastapi.responses import Response, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from hive_core import recipes, signing
from hive_core.signing import sha256, fingerprint, same_fp
from . import screen, mfa, safety, notify, ledger_chain
from .store import from_env
from . import store as store_mod
from .coordinator import Coordinator, SKIPS
from . import coordinator as coord_mod
from .events import Outbox

ROOT = Path(__file__).resolve().parent
if os.environ.get("HIVE_BUCKET") and not (os.environ.get("HIVE_ADMIN_TOKEN") and os.environ.get("HIVE_SERVER_KEY")):
    raise SystemExit("production needs HIVE_ADMIN_TOKEN and HIVE_SERVER_KEY secrets")
ADMIN_TOKEN = os.environ.get("HIVE_ADMIN_TOKEN", "dev-admin")
# Admins sign in with their token AND an authenticator-app code. On by default in
# production (where the real token is set); local dev accepts the bare token.
MFA_REQUIRED = os.environ.get("HIVE_ADMIN_MFA", "1" if "HIVE_ADMIN_TOKEN" in os.environ else "0") == "1"
FIRST_WORK_BONUS = 50.0
BONUS_AFTER = 1
# Referrals: when someone you invited has done REFERRAL_AFTER credits of accepted
# work (about an hour of a laptop), you both get REFERRAL_BONUS. Like the welcome
# bonus it only funds your own model. Capped so it can't be farmed.
REFERRAL_BONUS = 100.0
REFERRAL_AFTER = 60.0
REFERRAL_CAP = 10
STAKE_PER_PROPOSAL = 0  # proposals reserve their full cost instead

store, blobs = from_env()
_key_hex = os.environ.get("HIVE_SERVER_KEY")
if not _key_hex:
    meta = store.get("meta", "server_key")
    if not meta or len(meta["hex"]) != 128:  # dev only; production passes the key as a secret
        meta = store.put("meta", "server_key", {"hex": signing.Identity.generate().raw.hex()})
    _key_hex = meta["hex"]
SERVER_KEY = signing.Identity(bytes.fromhex(_key_hex))
SERVER_PUB = SERVER_KEY.bundle

app = FastAPI(title="Hive", docs_url="/api/docs", redoc_url=None)
_seen_sigs: dict[str, float] = {}
_rate: dict[str, list[float]] = {}
_last_seen: dict[str, float] = {}  # memory only, never persisted
# Hybrid signature checks (~0.35 ms of CPU each) run here, not on the event loop: the crypto
# releases the GIL, so they use several cores, and they don't queue behind the I/O pool's
# threads that wait on the coordinator lock.
from concurrent.futures import ThreadPoolExecutor
_verify_pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2), thread_name_prefix="hive-verify")


def now():
    return int(time.time())


outbox = Outbox(store)


def ledger(pub, amount, reason, ref=None, dedup=None):
    """Move credits exactly once. `dedup` names the real-world cause (a task id, a
    proposal id, a client idempotency key); applying the same cause twice does nothing."""
    # Whole or not at all, and never from a copy that has been replaced or is still taking over (the
    # event marks the move as applied, so an event without its credits could never be retried).
    with store.leading():
        return _ledger(pub, amount, reason, ref, dedup)


def _ledger(pub, amount, reason, ref, dedup):
    dedup = dedup or f"{reason}:{ref}:{secrets.token_hex(8)}"
    if not outbox.emit("credits", pub, {"who": fingerprint(pub), "amount": amount, "reason": reason, "ref": ref}, dedup):
        return False
    w = store.get("workers", pub) or new_worker(pub)
    w["credits"] = round(w.get("credits", 0) + amount, 3)
    if reason == "work":
        w["accepted"] = w.get("accepted", 0) + 1
        w["work_credits"] = round(w.get("work_credits", 0) + amount, 3)
        w["last_work"] = int(time.time())
        if w["accepted"] == BONUS_AFTER and not w.get("bonus"):
            w["bonus"] = True
            w["credits"] = round(w["credits"] + FIRST_WORK_BONUS, 3)
            w["bonus_locked"] = FIRST_WORK_BONUS  # spendable on your own model, not donatable
            _entry(pub, FIRST_WORK_BONUS, "welcome bonus (your computer started helping)", None)
    store.put("workers", pub, w)
    _entry(pub, amount, reason, ref)
    if reason == "work" and w.get("ref_by") and w.get("work_credits", 0) >= REFERRAL_AFTER:
        _pay_referral(pub, w)
    return True


def ref_code(pub):
    return sha256(("ref:" + pub).encode())[:10]


def _locked_bonus(pub, amount, reason, dedup):
    if ledger(pub, amount, reason, None, dedup=dedup):
        w = store.get("workers", pub)
        w["bonus_locked"] = round(w.get("bonus_locked", 0) + amount, 3)
        store.put("workers", pub, w)


def _pay_referral(pub, w):
    """Pay both sides once, then forget who invited whom (no lasting link between members)."""
    inviter = w.pop("ref_by")
    store.put("workers", pub, w)
    iv = store.get("workers", inviter)
    if not iv or iv.get("referrals", 0) >= REFERRAL_CAP:
        return
    iv["referrals"] = iv.get("referrals", 0) + 1
    store.put("workers", inviter, iv)
    _locked_bonus(pub, REFERRAL_BONUS, "referral bonus (you joined through a friend)", f"referral:{pub}")
    _locked_bonus(inviter, REFERRAL_BONUS, "referral bonus (a friend you invited started helping)", f"referral-by:{pub}")


def _entry(pub, amount, reason, ref):
    eid = f"{now():012d}-{secrets.token_hex(4)}"
    ledger_chain.append(store, {"id": eid, "t": now(), "who": fingerprint(pub), "amount": amount, "reason": reason, "ref": ref})


def new_worker(pub):
    return {"id": pub, "fp": fingerprint(pub), "joined": time.strftime("%Y-%m"), "credits": 0.0, "accepted": 0,
            "rejected": 0, "offer": None}


coord = Coordinator(store, blobs, ledger)
# Hidden per-round validation seeds come from this; stable across restarts, never published.
coord.val_secret = hashlib.sha256(b"hive-validation-secret:" + SERVER_KEY.raw).digest()
coord.lease_secret = hashlib.sha256(b"hive-lease-secret:" + SERVER_KEY.raw).digest()
try:  # per-member contribution counts move out of job docs into sharded docs (idempotent)
    coord.migrate_contributors()
except Exception as e:
    print("contributors migration:", e)
try:  # chain ledger lines written before the hash chain existed (idempotent)
    ledger_chain.backfill(store)
except Exception as e:
    print("ledger chain backfill:", e)


# ---------------- auth ----------------
async def signed(req: Request) -> tuple[str, bytes]:
    body = await req.body()
    bundle, ts, sig = req.headers.get("x-hive-key"), req.headers.get("x-hive-ts"), req.headers.get("x-hive-sig")
    if not (bundle and ts and sig):
        raise HTTPException(401, "missing signature")
    if abs(time.time() - int(ts)) > 300:
        raise HTTPException(401, "clock skew too large; check your computer's time")
    if sig in _seen_sigs:
        raise HTTPException(401, "replayed request")
    # Claim the signature before verifying off the loop, so a copy sent while the first is being
    # checked is still a replay; a signature that fails is released again.
    _seen_sigs[sig] = time.time()
    msg = signing.auth_message(req.method, req.url.path, int(ts), body)
    if not await asyncio.get_running_loop().run_in_executor(_verify_pool, signing.verify_cached, bundle, msg, sig):
        _seen_sigs.pop(sig, None)
        raise HTTPException(401, "bad signature")
    pub = signing.key_id(bundle)  # member id = hash of both public keys
    hits = [t for t in _rate.get(pub, []) if t > time.time() - 60]
    if len(hits) > 60:
        raise HTTPException(429, "slow down")
    _rate[pub] = hits + [time.time()]
    _last_seen[pub] = time.time()
    return pub, body


def _token_identity(tok: str):
    """(name, id) for a real admin token, else None."""
    if tok and secrets.compare_digest(tok, ADMIN_TOKEN):
        return "owner", "owner"
    if tok:
        a = store.get("meta", "admin-" + sha256(tok.encode())[:32])
        if a:
            return a["name"], a["id"]
    return None


def _session_key(tok: str) -> str:
    return "sess-" + sha256(("hive-session:" + tok).encode())[:40]


def _identity(auth: str | None):
    """Who is calling: from a signed-in session, or (dev only) from the bare token."""
    tok = (auth or "").removeprefix("Bearer ").strip()
    if not tok:
        return None
    s = store.get("meta", _session_key(tok))
    if s and s["exp"] > time.time():
        if s["aid"] == "owner":
            return "owner", "owner"
        a = store.get("meta", s["aid"])  # removed admins lose their sessions at once
        return (a["name"], a["id"]) if a else None
    return None if MFA_REQUIRED else _token_identity(tok)


def admin_id(auth: str | None):
    i = _identity(auth)
    return i[1] if i else None


def passed_screening(kind, item) -> bool:
    """Admins (other than the owner) may only decide on items the automated checks passed cleanly.
    A project check that merely couldn't run (moderation offline, too big to test) doesn't count against it."""
    if not item or item.get("status") != "review":
        return False
    scr = item.get("screen")
    if kind == "dataset":
        return bool(scr) and all(x.get("ok") for x in scr)
    if kind == "job" and not all(c.get("ok") or c.get("unavailable") for c in item.get("checks") or []):
        return False
    return isinstance(scr, dict) and not scr.get("blocked") and not scr.get("warnings")


def admin(auth: str | None, owner_only=False) -> str:
    """Owner token comes from the environment; other admins get tokens the owner issues.
    Only a hash of each admin token is stored."""
    i = _identity(auth)
    if i and (i[1] == "owner" or not owner_only):
        return i[0]
    raise HTTPException(401, "admin only: sign in again" if MFA_REQUIRED else "admin only")


@app.post("/api/admin/login")
async def admin_login(req: Request):
    """Step 1: token (+ code). First time: returns a QR code to add Hive to an authenticator
    app; the first correct code turns two-step sign-in on. Returns a 12-hour session."""
    o = await req.json()
    ident = _token_identity(str(o.get("token") or "").strip())
    if not ident:
        await asyncio.sleep(0.4)
        raise HTTPException(401, "That token isn't valid.")
    name, aid = ident
    key = "mfa-" + aid
    m = store.get("meta", key) or {"id": key, "last": 0, "fails": 0, "locked": 0}
    if m.get("locked", 0) > time.time():
        raise HTTPException(429, f"Too many wrong codes. Try again in {int((m['locked'] - time.time()) // 60) + 1} minutes.")
    secret = m.get("secret") or m.get("pending")
    if not secret:
        m["pending"] = secret = mfa.new_secret()
        store.put("meta", key, m)
    code = str(o.get("code") or "")
    if not code:
        if m.get("secret"):
            return {"need_code": True}
        uri = mfa.otpauth(secret, "owner" if aid == "owner" else name)
        return {"enroll": True, "secret": secret, "otpauth": uri, "qr_svg": mfa.qr_svg(uri)}
    step = mfa.check(secret, code, m.get("last", 0))
    if step is None:
        m["fails"] = m.get("fails", 0) + 1
        if m["fails"] >= mfa.MAX_FAILS:
            m["fails"], m["locked"] = 0, time.time() + mfa.LOCK_S
        store.put("meta", key, m)
        raise HTTPException(401, "That code isn't right. Use the newest code from your authenticator app.")
    if not m.get("secret"):
        m["secret"] = m.pop("pending")
    m.update(last=step, fails=0, locked=0)
    store.put("meta", key, m)
    sess = secrets.token_urlsafe(32)
    store.put("meta", _session_key(sess), {"id": _session_key(sess), "aid": aid, "exp": time.time() + mfa.SESSION_S})
    return {"session": sess, "name": name, "owner": aid == "owner", "expires_in": mfa.SESSION_S}


@app.post("/api/admin/logout")
def admin_logout(authorization: str | None = Header(None)):
    tok = (authorization or "").removeprefix("Bearer ").strip()
    if tok:
        store.delete("meta", _session_key(tok))
    return {"ok": True}


@app.get("/api/admin/me")
def admin_me(authorization: str | None = Header(None)):
    who = admin(authorization)
    return {"name": who, "owner": who == "owner"}


def _admins():
    return [m for m in store.all("meta") if m.get("kind") == "admin"]


@app.get("/api/admin/admins")
def list_admins(authorization: str | None = Header(None)):
    who = admin(authorization)
    me = "owner" if who == "owner" else admin_id(authorization)
    return [{"id": m["id"], "name": m["name"], "added": m["added"], "remove_votes": len(m.get("remove_votes", [])),
             "voters_needed": _removal_needed(m["id"]), "my_vote": me in m.get("remove_votes", []), "me": m["id"] == me}
            for m in _admins()]


def _removal_needed(aid):
    """Majority of everyone else on the admin team (the owner counts as one)."""
    others = 1 + sum(1 for m in _admins() if m["id"] != aid)
    return others // 2 + 1


@app.post("/api/admin/admins/{aid}/vote-remove")
async def vote_remove(aid: str, req: Request, authorization: str | None = Header(None)):
    """Any admin can vote to remove another; a majority of the rest removes them. Votes can be withdrawn."""
    who = admin(authorization)
    me = "owner" if who == "owner" else admin_id(authorization)
    m = store.get("meta", aid)
    if not m or m.get("kind") != "admin":
        raise HTTPException(404, "no such admin")
    if me == aid:
        raise HTTPException(400, "you can't vote on yourself; ask the owner to remove you")
    votes = set(m.get("remove_votes", []))
    (votes.add if (await req.json()).get("remove", True) else votes.discard)(me)
    votes &= {"owner"} | {a["id"] for a in _admins()}  # removed admins' votes stop counting
    if len(votes) >= _removal_needed(aid):
        store.delete("meta", aid); store.delete("meta", "mfa-" + aid)
        for other in _admins():  # their own votes on others go too
            if aid in other.get("remove_votes", []):
                other["remove_votes"].remove(aid); store.put("meta", other["id"], other)
        return {"removed": True}
    m["remove_votes"] = sorted(votes)
    store.put("meta", aid, m)
    return {"removed": False, "votes": len(votes), "needed": _removal_needed(aid)}


@app.post("/api/admin/admins")
async def add_admin(req: Request, authorization: str | None = Header(None)):
    admin(authorization, owner_only=True)
    name = clean((await req.json()).get("name"), 40)
    if len(name) < 2:
        raise HTTPException(400, "give the admin a name")
    tok = secrets.token_urlsafe(24)
    aid = "admin-" + sha256(tok.encode())[:32]
    store.put("meta", aid, {"id": aid, "kind": "admin", "name": name, "added": now()})
    return {"id": aid, "name": name, "token": tok}


@app.delete("/api/admin/admins/{aid}")
def remove_admin(aid: str, authorization: str | None = Header(None)):
    admin(authorization, owner_only=True)
    if aid.startswith("admin-"):
        store.delete("meta", aid)
        store.delete("meta", "mfa-" + aid)
    return {"ok": True}


def pub_job(j, full=False):
    keys = ["id", "title", "purpose", "status", "kind", "round", "recipe", "created", "started", "finished",
            "accepted", "compute_flops", "proposer", "review", "escrow", "cost", "donated", "votes", "checks"]
    out = {k: j.get(k) for k in keys}
    if j.get("kind") != "ops":
        out["votes"] = coord.active_votes(j)
        out["credits_left"] = recipes.credits_left(j)
    out["labels"] = job_labels(j) if j.get("recipe", {}).get("arch") == "small-cnn" else None
    out["params"] = recipes.param_count(j["recipe"])
    out["memory_mb"] = recipes.memory_mb(j["recipe"])
    out["contributors"] = coord_mod.contributor_count(j)
    if j.get("kind") != "ops" and j.get("status") == "running" and out["credits_left"] <= 0:
        out["share"] = round(coord.vote_shares().get(j["id"], 0), 4)  # share of the vote-shared computers
    h = j.get("history", [])
    out["val_loss"] = h[-1]["val_loss"] if h else None
    if full:
        out["history"] = h
        out["samples"] = j.get("samples", [])
        out["weights_sha"] = j.get("weights_sha")
        out["weights_url"] = f"/api/jobs/{j['id']}/weights" if j.get("weights_blob") else None
        out["task_credits"] = recipes.task_credits(j["recipe"])
    return out


def pub_dataset(d):
    return {k: d.get(k) for k in ["id", "name", "kind", "description", "source_url", "license", "status", "review",
                                  "screen", "size", "notice_until", "created", "proposer"]} | {
        "shards": [{"sha256": s["sha256"], "size": s["size"]} for s in d.get("shards", [])],
        "val_shard": {"sha256": d["val_shard"]["sha256"]} if d.get("val_shard") else None}


# ---------------- network totals and the live network view ----------------
_tot_cache = [0.0, {}]


def totals() -> dict:
    """Running totals kept in the database with atomic increments: they only ever go up."""
    if time.time() - _tot_cache[0] > 20:
        try:
            _tot_cache[1] = store.fresh("meta", "totals") or {}
        except Exception:
            _tot_cache[1] = store.get("meta", "totals") or {}
        _tot_cache[0] = time.time()
    return _tot_cache[1]


def count_work(job, credits, flops):
    try:
        store.incr("meta", "totals", {"flops": flops, "updates": 1, "credits": credits})
        _recent.append((time.time(), flops, job["id"]))
    except Exception as e:
        print("totals:", e)


_recent: list = []      # (t, flops, job) for accepted work, last hour, memory only
_net_last = [0.0]


def network_now() -> dict:
    t = time.time()
    while _recent and _recent[0][0] < t - 3600:
        _recent.pop(0)
    online = [p for p, s in _last_seen.items() if s > t - 300]
    offers = [(store.get("workers", p) or {}).get("offer") or {} for p in online]
    tabs = sum(1 for o in offers if o.get("client") == "tab")
    leases = [l for l in store.all("leases") if l.get("expires", 0) > t]
    by_job = {}
    for l in leases:
        by_job[l["job"]] = by_job.get(l["job"], 0) + 1
    f10 = sum(f for (ts, f, _) in _recent if ts > t - 600)
    f60 = sum(f for (_, f, _) in _recent)
    return {"t": int(t), "online": len(online), "apps": len(online) - tabs, "tabs": tabs,
            "cores": sum(int(o.get("cores", 0)) for o in offers), "ram_gb": round(sum(float(o.get("ram_gb", 0)) for o in offers), 1),
            "gpus": sum(1 for o in offers if o.get("gpu")), "vram_gb": round(sum(float(o.get("vram_gb", 0)) for o in offers), 1),
            "training_now": len(leases), "by_job": by_job,
            "flops_per_s_10m": round(f10 / 600), "flops_per_s_1h": round(f60 / 3600),
            "updates_1h": len(_recent)}


def record_network():
    """Every 5 minutes, keep a snapshot (last 7 days) in the database, plus all-time peaks."""
    if time.time() - _net_last[0] < 300:
        return
    _net_last[0] = time.time()
    n = network_now()
    h = store.get("meta", "net-history") or {"points": [], "peak": {}}
    h["points"] = (h["points"] + [{k: n[k] for k in ("t", "online", "tabs", "cores", "gpus", "training_now", "flops_per_s_10m")}])[-2016:]
    for k in ("online", "cores", "gpus", "flops_per_s_10m"):
        h["peak"][k] = max(h["peak"].get(k, 0), n[k])
    store.put("meta", "net-history", h)


@app.get("/api/admin/network")
def admin_network(authorization: str | None = Header(None)):
    admin(authorization)
    h = store.get("meta", "net-history") or {"points": [], "peak": {}}
    return {"now": network_now(), "totals": totals(), "history": h["points"][-288:], "peak": h["peak"],
            "flops_per_credit": recipes.FLOPS_PER_CREDIT}


# ---------------- public ----------------
@app.get("/api/stats")
def stats():
    jobs = store.all("jobs")
    tot = totals()
    flops = max(tot.get("flops", 0), sum(j.get("compute_flops", 0) for j in jobs))
    updates = max(tot.get("updates", 0), sum(j.get("accepted", 0) for j in jobs))
    return {"online": len([t for t in _last_seen.values() if t > time.time() - 300]),
            "members": len(store.all("workers")), "training": sum(j["status"] == "running" for j in jobs),
            "finished": sum(j["status"] == "done" for j in jobs), "updates": updates,
            "pflops": round(flops / 1e15, 2 if flops >= 1e13 else 4), "datasets": sum(d["status"] == "approved" for d in store.all("datasets")),
            "server_key": SERVER_PUB}


@app.get("/api/catalog")
def catalog():
    return {"archs": recipes.LIMITS, "data_kind": recipes.DATA_KIND, "train": recipes.TRAIN_LIMITS,
            "max_params": recipes.MAX_PARAMS, "flops_per_credit": recipes.FLOPS_PER_CREDIT,
            "datasets": [pub_dataset(d) for d in store.all("datasets") if d["status"] == "approved"]}


@app.get("/api/presets")
def presets():
    """Ready-made model sizes for proposals, with what each costs."""
    out = {}
    for k, p in recipes.PRESETS.items():
        r = p["recipe"]
        out[k] = {**p, "params": recipes.param_count({**r, "dataset": "x"}), "cost": recipes.job_cost({**r, "dataset": "x"})}
    return out


@app.post("/api/estimate")
async def estimate(req: Request):
    try:
        r = recipes.validate(await req.json())
    except recipes.RecipeError as e:
        raise HTTPException(400, str(e))
    return {"recipe": r, "params": recipes.param_count(r), "memory_mb": recipes.memory_mb(r),
            "task_credits": recipes.task_credits(r), "cost": recipes.job_cost(r)}


@app.get("/api/jobs")
def jobs():
    js = [pub_job(j) for j in store.all("jobs") if j["status"] not in ("rejected",)]
    order = {"running": 0, "checking": 1, "review": 1, "paused": 2, "done": 3, "flagged": 4}
    return sorted(js, key=lambda j: (order.get(j["status"], 9), -(j.get("created") or 0)))


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = store.get("jobs", jid)
    if not j:
        raise HTTPException(404)
    return pub_job(j, full=True)


@app.get("/api/jobs/{jid}/validation")
def job_validation(jid: str):
    """Each round, updates are also checked on a hidden sample of the held-out data, drawn with a
    secret seed. While a round is open only a commitment to its seed is shown; once it has closed
    the seed is published, so anyone holding the held-out shard can re-draw the exact sample."""
    j = store.get("jobs", jid)
    if not j or j.get("status") in ("review", "checking", "rejected"):
        raise HTTPException(404)
    r = int(j.get("round") or 0)
    open_round = None if j.get("status") == "done" else r
    closed = []
    for i in range(r if open_round is not None else r + 1):
        sd = coord.val_seed(jid, i)
        closed.append({"round": i, "seed": sd, "commit": coord.val_commit(jid, i, sd)})
    out = {"job": jid, "batch": coord_mod.SECRET_VAL_BATCH, "closed": closed,
           "how": "torch.Generator().manual_seed(seed); data.open_shard(kind, held_out_shard, recipe).batch(batch, gen, 'cpu'); "
                  "commit = sha256('hive-val-seed:{job}:{round}:{seed}')",
           "held_out_sha256": ((store.get("datasets", j["recipe"]["dataset"]) or {}).get("val_shard") or {}).get("sha256")}
    if open_round is not None:
        out["open"] = {"round": open_round, "commit": coord.val_commit(jid, open_round, coord.val_seed(jid, open_round))}
    return out


@app.get("/api/jobs/{jid}/weights")
def job_weights(jid: str):
    j = store.get("jobs", jid)
    if not j or not j.get("weights_blob"):
        raise HTTPException(404)
    return Response(blobs.get(j["weights_blob"]), media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="{jid}-round{j["round"]}.safetensors"'})


_pkg_cache = {}


def job_labels(j):
    ds = store.get("datasets", j["recipe"].get("dataset")) or {}
    if ds.get("labels"):
        return ds["labels"]
    if "mnist" in (j["recipe"].get("dataset") or "") and j["recipe"]["config"].get("classes") == 10:
        return [str(i) for i in range(10)]
    return None


@app.get("/api/jobs/{jid}/package.zip")
def job_package(jid: str):
    """Everything needed to run a model offline: weights, model card, the model code, a script."""
    import zipfile
    j = store.get("jobs", jid)
    if not j or not j.get("weights_blob") or j.get("status") == "rejected":
        raise HTTPException(404)
    key = (jid, j.get("weights_sha"))
    if key not in _pkg_cache:
        r = j["recipe"]
        ds = store.get("datasets", r.get("dataset") or "") or {}
        data_note = (f"Trained on {ds.get('name') or r.get('dataset')}, licensed {ds.get('license') or 'see its page'}"
                     f"{' (' + ds['source_url'] + ')' if ds.get('source_url') else ''}. That license may also apply to the "
                     "weights; check it before you redistribute them.")
        card = {"id": jid, "title": j["title"], "purpose": j.get("purpose"), "arch": r["arch"], "config": r["config"],
                "dataset": r.get("dataset"), "round": j["round"], "status": j["status"],
                "weights_sha256": j.get("weights_sha"), "val_loss": (j.get("history") or [{}])[-1].get("val_loss"),
                "labels": job_labels(j), "invert_light_background": "mnist" in (r.get("dataset") or ""),
                "page": f"{PUBLIC_URL or ''}/model.html?id={jid}", "license": "MIT",
                "data_license": ds.get("license"), "data_source": ds.get("source_url")}
        how = 'python use.py "Once upon a time"' if r["arch"] == "tiny-gpt" else "python use.py picture.png"
        readme = f"""# {j['title']}

{j.get('purpose') or ''}

Trained by volunteers on the Hive network ({card['page']}).
Round {j['round']} ({j['status']}). Hive's code and these weights are offered under the MIT licence.
{data_note}

## Run it

    pip install torch safetensors pillow
    {how}

## Files

- weights.safetensors: the weights (SHA-256 {j.get('weights_sha')})
- model.json: architecture, settings and labels
- hive_model.py: the model code (plain PyTorch)
- use.py: a small script that runs it

hive_model.py and use.py are short, plain Python with no network access; read them before you run them.
To check the weights, compare their SHA-256 with the one on the model's page.

In your own code:

    import json, torch
    from safetensors.torch import load_file
    from hive_model import build
    card = json.load(open("model.json"))
    model = build(card["arch"], card["config"])
    model.load_state_dict(load_file("weights.safetensors"), strict=False)
"""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            base = f"{jid}/"
            z.writestr(base + "weights.safetensors", blobs.get(j["weights_blob"]))
            z.writestr(base + "model.json", json.dumps(card, indent=2))
            z.writestr(base + "hive_model.py", (ROOT.parents[1] / "core" / "hive_core" / "models.py").read_text())
            z.writestr(base + "use.py", (ROOT / "package" / "use.py").read_text())
            z.writestr(base + "README.md", readme)
            z.writestr(base + "LICENSE", "MIT License. See https://github.com/straubventures/hive/blob/main/LICENSE\n\n" + data_note + "\n")
        _pkg_cache.clear()  # keep only the newest package in memory
        _pkg_cache[key] = buf.getvalue()
    return Response(_pkg_cache[key], media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{jid}-round{j["round"]}.zip"'})


@app.get("/api/datasets")
def datasets():
    return [pub_dataset(d) for d in store.all("datasets")]


@app.get("/api/datasets/{did}")
def dataset(did: str):
    d = store.get("datasets", did)
    if not d:
        raise HTTPException(404)
    return pub_dataset(d)


def get_ledger(limit: int = 100, who: str | None = None, cursor: int | None = None, order: str = "desc"):
    """Ledger lines, newest first (order=asc: oldest first). `who` accepts 64-bit and old 32-bit fingerprints."""
    q = (who or "").strip().lower()
    match = (lambda e: same_fp(e.get("who"), q)) if who else None
    any_of = ("who", [q, q[:12]]) if len(q) == 22 else None  # a 12-char legacy label also matches longer ones: scan
    return ledger_chain.page(store, limit, cursor, order, match, any_of)


@app.get("/api/ledger")
def api_ledger(limit: int = 100, who: str | None = None, cursor: int | None = None, order: str = "desc"):
    es, nxt = get_ledger(limit, who, cursor, order)
    return JSONResponse(es, headers={"X-Next-Cursor": str(nxt)} if nxt is not None else {})


_head_sig: dict = {}


@app.get("/api/ledger/head")
def ledger_head():
    """The newest line of the hash chain, signed with the server key. Check it with tools/verify_ledger.py."""
    h = ledger_chain.head()
    key = (h["seq"], h["hash"])
    if _head_sig.get("key") != key:
        _head_sig.update(key=key, sig=SERVER_KEY.sign(ledger_chain.head_message(*key)))
    return {"seq": h["seq"], "hash": h["hash"], "count": h["seq"] + 1, "genesis": ledger_chain.GENESIS,
            "message": ledger_chain.head_message(*key).decode(), "sig": _head_sig["sig"], "server_key": SERVER_PUB,
            "scheme": "hybrid ML-DSA-65 + Ed25519", "hash_rule": "sha256 of the line's JSON without 'hash', keys sorted, separators (',', ':')"}


@app.get("/api/requests")
def get_requests():
    return [{k: r.get(k) for k in ["id", "kind", "name", "source_url", "license", "description", "status", "created",
                                    "screen", "review"]} for r in store.all("requests")]


@app.get("/api/whoami/{pub}")
def whoami(pub: str):
    """Everything the server stores about a key. It is all public anyway."""
    w = store.get("workers", pub)
    if not w:
        raise HTTPException(404, "nothing stored for this key")
    fp = fingerprint(pub)
    return {"stored_record": w, "ledger": get_ledger(500, fp)[0],
            "proposed": [pub_job(j) for j in store.all("jobs") if same_fp(j.get("proposer"), fp)]}


@app.get("/api/server-key")
def server_key():
    return {"bundle": SERVER_PUB, "scheme": "hybrid ML-DSA-65 + Ed25519"}


BLOB_RE = re.compile(r"^(jobs|datasets)/[A-Za-z0-9_\-]+/[A-Za-z0-9_\-.]+$")


def _val_shas() -> set:
    return {d["val_shard"].get("sha256") for d in store.all("datasets") if d.get("val_shard")}


def blob_public(name: str) -> bool:
    """May workers download this blob? Project files (weights) yes. Dataset files only if they are
    a training shard of an approved dataset: never a held-out (test) shard, which the hidden
    rotating validation depends on (workers never need it), never one it replaced, and nothing
    from a dataset still awaiting review or rejected (an owner's upload, scanned or not). Admin
    and owner previews read blobs directly, not through these endpoints."""
    parts = name.split("/")
    if len(parts) < 3 or parts[0] not in ("jobs", "datasets"):
        return False
    if parts[0] == "jobs":
        return True
    d = store.get("datasets", parts[1])
    if len(parts) != 3 or not d or d.get("status") != "approved":
        return False
    rec = next((s for s in d.get("shards") or [] if s.get("blob") == name), None)
    if rec is None or name == (d.get("val_shard") or {}).get("blob"):
        return False
    return rec.get("sha256") not in _val_shas()


@app.get("/api/blob/{name:path}")
def blob(name: str):
    if not BLOB_RE.match(name) or ".." in name or not blob_public(name):
        raise HTTPException(404)
    data = blobs.get(name)
    if data is None:
        raise HTTPException(404)
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "public, max-age=31536000, immutable"})


# ---------------- content-addressed blobs (take bulk bytes off the coordinator) ----------------
# Every task names its weights and shard by SHA-256 (inside the signed task). Workers try `src`
# first: a short-lived GCS V4 signed URL when HIVE_SIGNED_URLS=1 (and HIVE_BUCKET is set), else
# /blobs/<sha256>, immutable so Firebase Hosting's CDN serves repeats. `url` stays the old
# endpoint, the fallback, and what installed apps that predate `src` keep using.
SIGNED_URLS = bool(os.environ.get("HIVE_BUCKET")) and os.environ.get("HIVE_SIGNED_URLS") == "1"
SIGNED_TTL = 900
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_blob_names: dict[str, str] = {}   # sha256 -> blob name
_signed: dict[str, tuple] = {}     # blob name -> (url, expires)
# An unknown hash used to re-index every dataset and job on each request (a cheap way to load the
# server): unknown hashes are remembered for MISS_TTL_S, and re-indexing runs at most every REINDEX_S.
MISS_TTL_S = 300
MISS_MAX = 20_000
REINDEX_S = 10.0
_blob_miss: dict[str, float] = {}  # sha256 -> until when it is known to be missing
_reindex = {"at": 0.0}
_index_lock = threading.Lock()


def _index_blobs():
    idx = {}
    val = _val_shas()
    for d in store.all("datasets"):
        if d.get("status") != "approved":
            continue
        for s in d.get("shards", []):
            if s.get("blob") and SHA_RE.match(str(s.get("sha256", ""))) and s["sha256"] not in val:
                idx[s["sha256"]] = s["blob"]
    for j in store.all("jobs"):
        if j.get("weights_blob") and SHA_RE.match(str(j.get("weights_sha", ""))):
            idx[j["weights_sha"]] = j["weights_blob"]
    _blob_names.clear(); _blob_names.update(idx)


def _blob_lookup(sha: str):
    """The blob name for a hash, re-indexing (rate-limited) only for hashes not recently missed."""
    name = _blob_names.get(sha)
    if name:
        return name
    t = time.time()
    if _blob_miss.get(sha, 0) > t:
        return None
    if t - _reindex["at"] >= REINDEX_S and _index_lock.acquire(blocking=False):
        try:
            _reindex["at"] = t
            _index_blobs()
        finally:
            _index_lock.release()
        name = _blob_names.get(sha)
    if not name:
        if len(_blob_miss) >= MISS_MAX:
            for k in [k for k, u in list(_blob_miss.items()) if u <= t] or list(_blob_miss)[:MISS_MAX // 2]:
                _blob_miss.pop(k, None)
        _blob_miss[sha] = t + MISS_TTL_S
    return name


def blob_src(sha: str, name: str) -> str:
    """Where a worker should download this blob first."""
    _blob_names[sha] = name
    _blob_miss.pop(sha, None)
    if SIGNED_URLS and hasattr(blobs, "signed_url"):
        hit = _signed.get(name)
        if hit and hit[1] - time.time() > SIGNED_TTL / 3:
            return hit[0]
        try:
            u = blobs.signed_url(name, SIGNED_TTL)
            _signed[name] = (u, time.time() + SIGNED_TTL)
            return u
        except Exception as e:  # missing IAM role etc.: the coordinator path still works
            print("signed url:", type(e).__name__, str(e)[:200])
    return f"/blobs/{sha}"


def add_blob_src(t: dict) -> dict:
    for k in ("weights", "shard"):
        ref = t.get(k) or {}
        name = str(ref.get("url", "")).removeprefix("/api/blob/")
        if SHA_RE.match(str(ref.get("sha256", ""))) and BLOB_RE.match(name):
            ref["src"] = blob_src(ref["sha256"], name)
    return t


@app.get("/blobs/{sha}")
def blob_by_hash(sha: str):
    if not SHA_RE.match(sha):
        raise HTTPException(404)
    name = _blob_lookup(sha)
    if name and (not blob_public(name) or sha in _val_shas()):
        raise HTTPException(404, headers={"Cache-Control": "no-store"})
    data = blobs.get(name) if name else None
    # Cached for a year by browsers and the CDN, so never serve bytes that don't match the name.
    if data is None or sha256(data) != sha:
        _blob_names.pop(sha, None)
        _blob_miss[sha] = time.time() + MISS_TTL_S
        raise HTTPException(404, headers={"Cache-Control": "no-store"})
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "public, max-age=31536000, immutable"})


# ---------------- worker ----------------
def round_offer(o: dict) -> dict:
    """Keep only coarse, rounded capacity. No model names, serials or hostnames."""
    def num(k, step, hi):
        try:
            return max(0, min(hi, round(float(o.get(k, 0)) / step) * step))
        except (TypeError, ValueError):
            return 0
    return {"cores": int(num("cores", 1, 256)), "ram_gb": num("ram_gb", 1, 1024), "gpu": bool(o.get("gpu")),
            "vram_gb": num("vram_gb", 1, 256) if o.get("gpu") else 0, "disk_gb": num("disk_gb", 1, 1000),
            "client": "tab" if o.get("client") == "tab" else "app"}


@app.post("/api/worker/hello")
async def hello(req: Request):
    pub, body = await signed(req)
    o = json.loads(body or b"{}")
    w = store.get("workers", pub) or new_worker(pub)
    w["offer"] = round_offer(o.get("offer", {}))
    code = ref_code(pub)
    if not w.get("ref_listed"):
        store.put("refs", code, {"pub": pub})
        w["ref_listed"] = True
    ref = o.get("ref")
    if (isinstance(ref, str) and re.fullmatch(r"[0-9a-f]{10}", ref) and ref != code and not w.get("accepted")
            and not w.get("ref_by") and not w.get("ref_checked")):
        m = store.get("refs", ref)
        if m and m["pub"] != pub:
            w["ref_by"] = m["pub"]
    w["ref_checked"] = True  # an invite only counts if it's there from the very first visit
    store.put("workers", pub, w)
    return {"fp": fingerprint(pub), "credits": w["credits"], "server_key": SERVER_PUB, "accepted": w.get("accepted", 0),
            "ref_code": code, "referrals": w.get("referrals", 0), "referral_cap": REFERRAL_CAP,
            "referral_bonus": REFERRAL_BONUS, "invited_progress": round(min(1, w.get("work_credits", 0) / REFERRAL_AFTER), 3) if w.get("ref_by") else None}


COOLDOWN_S = 6 * 3600


@app.post("/api/worker/task")
async def task(req: Request):
    pub, body = await signed(req)
    o = json.loads(body or b"{}")
    w = store.get("workers", pub) or {}
    if w.get("cooldown_until", 0) > now():
        return {"task": None, "retry_in": 600, "reason": "too many rejected updates recently; work resumes later"}
    ram_mb = float(o.get("ram_gb", 2)) * 1024
    archs = [a for a in o.get("archs", []) if a in recipes.LIMITS] or None
    sized = bool(o.get("sizing"))  # the client runs the piece's own "steps" (older apps: the recipe's)
    r = await asyncio.to_thread(_hand_out, pub, ram_mb, set(o.get("skip_jobs", [])), archs, sized, w)
    return r or {"task": None, "retry_in": 60}


ROUND_FULL = {"task": None, "retry_in": 20, "reason": "every round has all the pieces it needs right now; the next one opens shortly"}


def _hand_out(pub, ram_mb, exclude, archs, sized=False, w=None):
    """Pick a project and lease a piece of it. Runs in a thread, never on the event loop: the
    project's lock may be held by a submission being recorded or a round being merged.
    `pick_job` takes no lock (and answers at once when every round is full); `lease` re-checks the
    round cap under the project's lock and returns None if another request took the last slot,
    so pick again (bounded; the next pick sees that round as full)."""
    for _ in range(8):
        info = {}
        j = coord.pick_job(ram_mb, exclude=exclude, archs=archs, info=info)
        if not j:
            return dict(ROUND_FULL) if info.get("full") else None
        t = coord.lease(j, pub, sized=sized, w=w)
        if t is not None:
            break
    else:
        return dict(ROUND_FULL)
    t = json.dumps(add_blob_src(t))
    return {"task": t, "sig": SERVER_KEY.sign(t.encode())}


@app.post("/api/worker/submit/{tid}")
async def submit(tid: str, req: Request):
    pub, body = await signed(req)
    try:
        meta = json.loads(req.headers.get("x-hive-meta", "{}"))
    except ValueError:
        meta = {}
    prev = store.get("idem", f"task-{tid}")
    if prev and prev["pub"] == pub:  # a retried upload gets the original verdict, never paid twice
        w = store.get("workers", pub) or {}
        return prev["resp"] | {"balance": w.get("credits", 0)}
    ok, reason, credits = await asyncio.to_thread(coord.submit, tid, pub, body, meta)
    skipped = not ok and reason in SKIPS  # a piece we handed out that came too late: never held against anyone
    if "unknown or expired" not in reason and not skipped:
        store.put("idem", f"task-{tid}", {"t": now(), "pub": pub, "resp": {"accepted": ok, "reason": reason, "credits": credits}})
    if skipped:
        w = store.get("workers", pub) or {}
        return {"accepted": False, "skipped": True, "reason": reason, "credits": 0, "balance": w.get("credits", 0)}
    if not ok:
        w = store.get("workers", pub) or new_worker(pub)
        w["rejected"] = w.get("rejected", 0) + 1
        w["recent"] = (w.get("recent", []) + [0])[-20:]
        if w["recent"].count(0) >= 5 and w["recent"].count(0) > len(w["recent"]) / 2:
            w["cooldown_until"] = now() + COOLDOWN_S  # mostly-bad recent work: pause assignments
            w["recent"] = []
        store.put("workers", pub, w)
    elif ok:
        w = store.get("workers", pub)
        w["recent"] = (w.get("recent", []) + [1])[-20:]
        store.put("workers", pub, w)
    w = store.get("workers", pub) or {}
    return {"accepted": ok, "reason": reason, "credits": credits, "balance": w.get("credits", 0)}


# ---------------- member actions (signed) ----------------
def idem_get(pub, path, o):
    """Client idempotency: the same signed `idem` key returns the first response."""
    k = o.get("idem")
    if not isinstance(k, str) or not 8 <= len(k) <= 64:
        return None, None
    key = "i-" + sha256(f"{pub}:{path}:{k}".encode())[:40]
    hit = store.get("idem", key)
    return key, (hit["resp"] if hit else None)


def idem_put(key, resp):
    if key:
        store.put("idem", key, {"t": now(), "resp": resp})
    return resp


def clean(s, n):
    return re.sub(r"[\x00-\x1f<>]", "", str(s or ""))[:n].strip()


@app.post("/api/propose/model")
async def propose_model(req: Request, bg: BackgroundTasks):
    pub, body = await signed(req)
    o = json.loads(body)
    ikey, cached = idem_get(pub, "/api/propose/model", o)
    if cached is not None:
        return cached
    title, purpose = clean(o.get("title"), 80), clean(o.get("purpose"), 1200)
    if len(title) < 4 or len(purpose) < 40:
        raise HTTPException(400, "give a title and a research purpose of at least 40 characters")
    try:
        r = recipes.validate(o.get("recipe"))
    except recipes.RecipeError as e:
        raise HTTPException(400, str(e))
    d = store.get("datasets", r["dataset"])
    if not d or d["status"] != "approved":
        raise HTTPException(400, "dataset is not in the approved catalog")
    if recipes.DATA_KIND[r["arch"]] != d["kind"]:
        raise HTTPException(400, f"{r['arch']} needs a {recipes.DATA_KIND[r['arch']]} dataset")
    scr = screen.screen_text(title, purpose)
    if scr["blocked"]:
        raise HTTPException(400, f"blocked by content rules: {', '.join(scr['blocked'])}")
    cost = recipes.job_cost(r)
    w = store.get("workers", pub)
    if not w or w["credits"] < cost:
        raise HTTPException(402, f"this model costs {cost} credits; you have {w['credits'] if w else 0}")
    jid = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] + "-" + secrets.token_hex(2)
    ledger(pub, -cost, "reserved for model proposal", jid, dedup=f"reserve:{jid}")
    w = store.get("workers", pub)
    bonus_used = round(min(w.get("bonus_locked", 0), cost), 3)  # only what this model spends stops being locked
    w["bonus_locked"] = round(w.get("bonus_locked", 0) - bonus_used, 3); store.put("workers", pub, w)
    job = {"id": jid, "title": title, "purpose": purpose, "recipe": r, "status": "review", "kind": "member",
           "proposer": fingerprint(pub), "proposer_pub": pub, "cost": cost, "escrow": cost, "created": now(), "bonus_used": bonus_used,
           "screen": scr, "round": 0, "history": []}
    job["status"] = "checking"  # nobody can approve, reject or pause it until the checks finish
    store.put("jobs", jid, job)
    out = idem_put(ikey, pub_job(job))  # a retry now returns this job instead of charging again
    bg.add_task(run_checks, jid)
    return out


_checks_lock = asyncio.Lock()


async def run_checks(jid):
    """Automated checks for a proposal, then start, send to a person, or reject + refund.
    Runs after the response; one at a time. Acts only if the job is still `checking`."""
    async with _checks_lock:
        job = store.get("jobs", jid)
        if not job or job.get("status") != "checking":
            return
        try:
            d = store.get("datasets", job["recipe"]["dataset"])
            res = await asyncio.to_thread(safety.check_project, dict(job), job.get("screen") or {}, d, coord.blob)
        except Exception as e:
            res = {"decision": "review", "checks": [{"name": "checks", "ok": False, "unavailable": True,
                                                     "detail": f"the checks couldn't finish ({e.__class__.__name__}); a person looks at it"}]}
        job = store.get("jobs", jid)
        if not job or job.get("status") != "checking":
            return
        job["checks"] = res["checks"]
        rv = lambda dec, note: {"decision": dec, "notes": note, "at": now(), "by": "Automated checks"}
        if res["decision"] == "start":
            try:
                job["review"] = rv("approve", "every automated check passed")
                await asyncio.to_thread(coord.start_job, job)
                return
            except Exception as e:
                job.pop("review", None)
                job["checks"].append({"name": "start", "ok": False, "unavailable": True, "detail": f"couldn't start ({e.__class__.__name__}); a person looks at it"})
                job["status"] = "review"
        elif res["decision"] == "reject":
            job["review"] = rv("reject", "; ".join(c["detail"] for c in res["checks"] if not c["ok"]))
            job["status"] = "rejected"
            refund_job(job)
        else:
            job["status"] = "review"  # a check couldn't run or raised a warning: a person looks at it
        store.put("jobs", jid, job)
        if job["status"] == "review":
            notify.job_review(job)


@app.post("/api/propose/dataset")
async def propose_dataset(req: Request):
    pub, body = await signed(req)
    o = json.loads(body)
    ikey, cached = idem_get(pub, "/api/propose/dataset", o)
    if cached is not None:
        return cached
    rec = {k: clean(o.get(k), 1500 if k == "description" else 300) for k in ["name", "source_url", "license", "description", "kind"]}
    if rec["kind"] not in ("text", "image") or len(rec["name"]) < 3 or not rec["source_url"].startswith("https://"):
        raise HTTPException(400, "need a name, kind (text/image) and an https source link")
    if len(rec["license"]) < 2 or len(rec["description"]) < 40:
        raise HTTPException(400, "add the license and a description of at least 40 characters")
    w = store.get("workers", pub) or {}
    if not w.get("accepted"):
        raise HTTPException(403, "suggestions open once your computer has done one accepted piece of work")
    fp = fingerprint(pub)
    if sum(1 for r in store.all("requests") if same_fp(r.get("proposer"), fp) and r.get("status") == "review") >= 3:
        raise HTTPException(429, "you have 3 suggestions waiting for review already")
    scr = screen.screen_text(*rec.values())
    rid = f"req-{secrets.token_hex(4)}"
    rec.update(id=rid, status="blocked" if scr["blocked"] else "review", screen=scr, created=now(),
               proposer=fingerprint(pub))
    store.put("requests", rid, rec)
    if rec["status"] == "review":
        notify.request_review(rec)
    return idem_put(ikey, rec)


@app.post("/api/donate")
async def donate(req: Request):
    """Give credits to a project in training. While it has credits it trains ahead of the
    projects that share computers by votes; 1 credit donated buys 1 credit of training."""
    pub, body = await signed(req)
    o = json.loads(body)
    ikey, cached = idem_get(pub, "/api/donate", o)
    if cached is not None:
        return cached
    try:
        amount = round(float(o.get("amount", 0)), 3)
    except (TypeError, ValueError):
        raise HTTPException(400, "amount must be a number")
    target = clean(o.get("target"), 80)
    w = store.get("workers", pub)
    free = round((w["credits"] - w.get("bonus_locked", 0)) if w else 0, 3)
    if amount <= 0 or free < amount:
        raise HTTPException(400, f"you can donate up to {max(free, 0)} credits (the starting bonus can only fund your own model)")
    j = store.get("jobs", target) if target else None
    if not j or j.get("kind") == "ops" or j["status"] != "running":
        raise HTTPException(404, "pick a project that's training now")
    ledger(pub, -amount, "donation", target, dedup=f"donate:{ikey or secrets.token_hex(8)}")
    j["funding"] = round((j.get("funding") or 0) + amount, 3)
    j["donated"] = round(j.get("donated", 0) + amount, 3)
    j.setdefault("donors", {})[pub] = round(j.get("donors", {}).get(pub, 0) + amount, 3)
    store.put("jobs", j["id"], j)
    return idem_put(ikey, {"ok": True, "balance": store.get("workers", pub)["credits"], "credits_left": recipes.credits_left(j)})


@app.post("/api/vote")
async def vote(req: Request):
    """One vote per qualifying member per project; projects without credits share computers by votes."""
    pub, body = await signed(req)
    o = json.loads(body)
    ikey, cached = idem_get(pub, "/api/vote", o)
    if cached is not None:
        return cached
    jid = clean(o.get("job"), 80)
    w = store.get("workers", pub)
    done = (w or {}).get("work_credits", 0)
    if done < recipes.VOTE_AFTER_WORK:
        raise HTTPException(403, f"Voting opens once your computer has earned {recipes.VOTE_AFTER_WORK:g} credits by helping "
                                 f"(you're at {done:g}). This keeps one person from voting many times.")
    j = store.get("jobs", jid)
    if not j or j.get("kind") == "ops" or j["status"] not in ("running", "review", "paused"):
        raise HTTPException(404, "that project isn't taking votes")
    voters = set(j.get("voters", []))
    if pub in voters:
        voters.discard(pub)
    else:
        voters.add(pub)
    j["voters"] = sorted(voters)
    j["votes"] = coord.active_votes(j)
    store.put("jobs", jid, j)
    return idem_put(ikey, {"votes": j["votes"], "voted": pub in voters})


@app.get("/api/config")
def site_config():
    """Public site settings (e.g. the money-donation link, once the owner sets one)."""
    m = store.get("meta", "site") or {}
    return {"support_url": m.get("support_url") or os.environ.get("HIVE_SUPPORT_URL"),
            "public_url": os.environ.get("HIVE_PUBLIC_URL", "https://thehivenet.web.app").rstrip("/")}  # invite links always use the public site


@app.post("/api/admin/site")
async def admin_site(req: Request, authorization: str | None = Header(None)):
    admin(authorization, owner_only=True)
    o = await req.json()
    url = clean(o.get("support_url"), 300)
    if url and not url.startswith("https://"):
        raise HTTPException(400, "support link must start with https://")
    store.put("meta", "site", {"support_url": url or None})
    return {"support_url": url or None}


@app.post("/api/flag")
async def flag(req: Request):
    """Anyone can report something for review. A report counts toward pausing a project only when it's
    signed by a member with at least VOTE_AFTER_WORK credits of work, one per member."""
    pub = None
    if req.headers.get("x-hive-sig"):
        pub, body = await signed(req)
        o = json.loads(body)
    else:
        o = await req.json()
    target = clean(o.get("target"), 80)
    if not (store.get("jobs", target) or store.get("datasets", target)):
        raise HTTPException(404, "nothing to flag")
    open_ = [f for f in store.all("flags") if f["target"] == target and f["status"] == "open"]
    if len(open_) >= 200:
        return {"ok": True}  # already well reported; reviewers have it
    w = store.get("workers", pub) if pub else None
    counts = bool(w and w.get("work_credits", 0) >= recipes.VOTE_AFTER_WORK)
    voter = sha256(f"flag:{target}:{pub}".encode())[:16] if counts else None
    if voter and any(f.get("voter") == voter for f in open_):
        return {"ok": True}
    fid = f"flag-{secrets.token_hex(4)}"
    store.put("flags", fid, {"id": fid, "target": target, "reason": clean(o.get("reason"), 600), "t": now(), "status": "open",
                             "counts": counts, "voter": voter})
    j = store.get("jobs", target)
    if j and j["status"] == "running" and counts:
        flags = [f for f in open_ if f.get("counts")] + [1]
        if len(flags) >= 3:  # three members with real work pause a job until reviewed
            j["status"] = "flagged"
            store.put("jobs", target, j)
    return {"ok": True}


@app.post("/api/me/forget")
async def forget(req: Request):
    """Delete the stored record for a key. Ledger lines stay (they keep totals honest) but are already anonymous."""
    pub, _ = await signed(req)
    store.delete("workers", pub)
    store.delete("refs", ref_code(pub))
    return {"ok": True}


# ---------------- admin ----------------
@app.get("/api/admin/queue")
def queue(authorization: str | None = Header(None)):
    owner = admin(authorization) == "owner"
    ok = lambda k, x: owner or passed_screening(k, x)
    return {"jobs": [pub_job(j) | {"screen": j.get("screen")} for j in store.all("jobs")
                     if j["status"] in ("review", "flagged") and ok("job", j)],
            "requests": [r for r in store.all("requests") if r["status"] == "review" and ok("request", r)],
            "datasets": [pub_dataset(d) for d in store.all("datasets") if d["status"] in ("review", "notice") and ok("dataset", d)],
            "flags": [f for f in store.all("flags") if f["status"] == "open"] if owner else [],
            "incidents": [i for i in store.all("incidents") if i.get("status") == "open"] if owner else [],
            "owner": owner}


@app.get("/api/admin/dataset/{did}/preview")
def dataset_preview(did: str, authorization: str | None = Header(None)):
    """What reviewers look at before approving: text excerpts from across the dataset,
    or a grid of sample images with their labels."""
    admin(authorization)
    d = store.get("datasets", did)
    if not d:
        raise HTTPException(404)
    shards = d.get("shards", [])
    pick = [d["val_shard"]] if d.get("val_shard") else []
    if shards:
        idx = sorted({0, len(shards) // 3, (2 * len(shards)) // 3, len(shards) - 1})
        pick += [shards[i] for i in idx]
    out = {"id": did, "kind": d["kind"], "shards": len(shards), "screen": d.get("screen")}
    rnd = __import__("random").Random(did)
    if d["kind"] == "text":
        ex = []
        for sh in pick:
            raw = blobs.get(sh["blob"])
            for _ in range(2):
                a = rnd.randrange(0, max(1, len(raw) - 900))
                ex.append(raw[a:a + 900].decode("ascii", "replace"))
        out["excerpts"] = ex
    else:
        import base64, numpy as np
        from safetensors.numpy import load as np_load
        t = np_load(blobs.get(pick[-1]["blob"]))
        x, y = t["x"], t["y"]
        ids = rnd.sample(range(len(x)), min(24, len(x)))
        out["images"] = [{"c": int(x.shape[1]), "h": int(x.shape[2]), "w": int(x.shape[3]), "label": int(y[i]),
                          "px": base64.b64encode(np.ascontiguousarray(x[i]).astype(np.uint8).tobytes()).decode()} for i in ids]
        out["labels"] = d.get("labels")
    return out


def refund_job(j):
    """A stopped project gives back what it hasn't spent: donors first, in proportion to what each gave
    (donations are spent before the proposer's reserve), then the proposer's reserve."""
    left, given = j.get("funding") or 0, j.get("donated") or 0
    if left > 0 and given > 0:
        for pub, amt in (j.get("donors") or {}).items():
            back = round(left * amt / given, 3)
            if back > 0:
                ledger(pub, back, "refund (project stopped)", j["id"], dedup=f"refund-gift:{j['id']}:{pub[:16]}")
    j["funding"] = 0
    if j.get("kind") == "member" and j.get("escrow", 0) > 0:
        ledger(j["proposer_pub"], j["escrow"], "refund", j["id"], dedup=f"refund:{j['id']}")
        bonus = min(j.get("bonus_used", 0), j["escrow"])
        if bonus > 0:  # the starting bonus comes back locked, as it went out
            w = store.get("workers", j["proposer_pub"])
            if w:
                w["bonus_locked"] = round(w.get("bonus_locked", 0) + bonus, 3); store.put("workers", j["proposer_pub"], w)
        j["escrow"] = 0


coord.on_done = refund_job
coord.on_work = count_work


@app.post("/api/admin/review")
async def review(req: Request, authorization: str | None = Header(None)):
    who = admin(authorization)
    return await apply_review(who, await req.json())


async def apply_review(who: str, o: dict):
    """The one place review decisions are applied (admin page and the owner's /approve links)."""
    kind, id_, decision, notes = o.get("kind"), o.get("id"), o.get("decision"), clean(o.get("notes"), 600)
    if who != "owner":
        item = store.get({"job": "jobs", "dataset": "datasets", "request": "requests"}.get(kind, "none"), id_) if kind in ("job", "dataset", "request") else None
        if decision not in ("approve", "reject") or not passed_screening(kind, item):
            raise HTTPException(403, "admins can approve or reject only items that passed the automated checks; the owner handles the rest")
    rv = {"decision": decision, "notes": notes, "at": now(), "by": "Hive owner" if who == "owner" else f"Reviewer {who}"}
    if kind == "job":
        j = store.get("jobs", id_)
        if not j:
            raise HTTPException(404)
        if j.get("status") == "checking":
            raise HTTPException(409, "the automated checks are still running on this project")
        if decision == "approve":
            d = store.get("datasets", j["recipe"]["dataset"])
            if not d or d.get("status") != "approved" or not d.get("val_shard"):
                raise HTTPException(409, "can't start: the project's dataset isn't approved or has no test data yet")
        j["review"] = rv
        if decision == "approve":
            try:
                await asyncio.to_thread(coord.start_job, j)
            except ValueError as e:
                raise HTTPException(409, f"can't start: {e}")
        elif decision == "pause":
            j["status"] = "paused"; store.put("jobs", id_, j)
        elif decision == "resume":
            j["status"] = "running"; store.put("jobs", id_, j)
        else:
            j["status"] = "rejected"
            refund_job(j)
            store.put("jobs", id_, j)
        return pub_job(j)
    if kind == "dataset":
        d = store.get("datasets", id_)
        if not d:
            raise HTTPException(404)
        try:
            days = min(90.0, max(0.0, float(o.get("notice_days", 7))))
        except (TypeError, ValueError):
            days = 7.0
        if who != "owner":
            days = max(days, 7.0)
        if decision == "approve" and (not d.get("shards") or not d.get("val_shard")):
            raise HTTPException(409, "can't approve: this dataset has no data or no held-out test data yet; upload some first")
        d["review"] = rv
        d["status"] = ("approved" if days <= 0 else "notice") if decision == "approve" else "rejected"
        d["notice_until"] = now() + int(days * 86400) if decision == "approve" and days > 0 else None
        store.put("datasets", id_, d)
        return pub_dataset(d)
    if kind == "request":
        r = store.get("requests", id_)
        r["review"], r["status"] = rv, ("accepted" if decision == "approve" else "rejected")
        store.put("requests", id_, r)
        return r
    if kind == "incident":
        if who != "owner":
            raise HTTPException(403, "owner only")
        i = store.get("incidents", id_)
        if not i:
            raise HTTPException(404)
        i["status"], i["review"] = ("dismissed" if decision == "dismiss" else "reported"), rv
        store.put("incidents", id_, i)
        return i
    if kind == "flag":
        f = store.get("flags", id_)
        f["status"] = "resolved"; f["review"] = rv
        store.put("flags", id_, f)
        return f
    raise HTTPException(400, "unknown kind")


@app.post("/api/admin/dataset")
async def admin_dataset(req: Request, authorization: str | None = Header(None)):
    admin(authorization, owner_only=True)
    o = await req.json()
    did = str(o.get("id", ""))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", did):
        raise HTTPException(400, "dataset id: 2–64 lowercase letters, digits and dashes")
    if o.get("kind") not in ("text", "image"):
        raise HTTPException(400, "kind must be text or image")
    for k, n in (("name", 3), ("license", 2), ("source_url", 8), ("description", 30)):
        if len(clean(o.get(k), 1200)) < n:
            raise HTTPException(400, f"{k.replace('_', ' ')} is required (it's shown publicly)")
    d = store.get("datasets", did) or {"shards": [], "created": now()}
    if d.get("status") not in (None, "review"):
        raise HTTPException(409, "this dataset was already approved or rejected; upload new data under a new id so it gets its own review")
    d.update({k: clean(o[k], 1200) if k != "id" else o[k] for k in ["id", "name", "kind", "description", "source_url", "license"] if k in o})
    d.setdefault("status", "review")
    d["size"] = sum(s["size"] for s in d["shards"])
    store.put("datasets", d["id"], d)
    return pub_dataset(d)


@app.post("/api/admin/dataset/{did}/shard")
async def admin_shard(did: str, req: Request, val: int = 0, authorization: str | None = Header(None)):
    admin(authorization, owner_only=True)
    d = store.get("datasets", did)
    if not d:
        raise HTTPException(404)
    if d.get("status") != "review":
        raise HTTPException(409, "only datasets still in review can get new shards")
    raw = await req.body()
    if not 10_000 <= len(raw) <= 8_000_000:
        raise HTTPException(400, "each shard must be between 10 KB and 8 MB")
    if d["kind"] == "image":
        try:
            from safetensors.numpy import load as np_load
            t = np_load(raw)
            x, y = t["x"], t["y"]
            assert set(t) == {"x", "y"} and x.dtype.name == "uint8" and x.ndim == 4 and y.ndim == 1 and len(x) == len(y)
        except Exception:
            raise HTTPException(400, "image shards must be safetensors with x (uint8, N×C×H×W) and y (labels) only")
    h = sha256(raw)
    if d["kind"] == "text":
        rules = await asyncio.to_thread(safety.scan_text_rules, raw)  # before anything else, so abuse material always becomes an incident
        scr = rules if rules["hard_block"] else (await asyncio.to_thread(screen.screen_shard, raw))
        if not rules["hard_block"] and scr["ok"]:
            scr = scr | await asyncio.to_thread(safety.scan_text_shard, raw)
    else:
        scr = await asyncio.to_thread(safety.scan_image_shard, x)
    if scr.get("hard_block"):  # suspected child-abuse material: never stored; the owner must report it
        old = store.get("incidents", h[:24])
        if old:
            old["attempts"] = old.get("attempts", 1) + 1; old["last_at"] = now()
            store.put("incidents", h[:24], old)
        else:
            store.put("incidents", h[:24], {"dataset": did, "sha256": h, "size": len(raw), "at": now(), "attempts": 1,
                                            "rules": scr.get("rules", []), "scan": {k: v for k, v in scr.items() if k != "moderation"},
                                            "status": "open"})
            notify.incident(h[:24])
        raise HTTPException(451, "shard blocked: suspected child-abuse material. Nothing was stored; the owner has been alerted.")
    if not scr["ok"] and not scr.get("moderation_error"):
        raise HTTPException(400, f"shard failed screening: {scr}")
    # moderation offline: stored with the error recorded, so only the owner can approve the dataset
    name = f"datasets/{did}/{h[:24]}.bin"
    blobs.put(name, raw)
    rec = {"sha256": h, "size": len(raw), "blob": name, "scan_ok": bool(scr.get("ok"))}  # only passed pieces are previewed in texts' links
    if val:
        d["val_shard"] = rec
    elif h not in {s["sha256"] for s in d["shards"]}:
        d["shards"].append(rec)
    d["size"] = sum(s["size"] for s in d["shards"])
    d.setdefault("screen", []).append(scr)
    d["screen"] = d["screen"][-3:]
    store.put("datasets", did, d)
    notify.dataset_review(d)
    return {"sha256": h, "shards": len(d["shards"])}


@app.post("/api/admin/job")
async def admin_job(req: Request, authorization: str | None = Header(None)):
    """Create a project as Hive (no credits of its own, so it trains on votes like any other)."""
    admin(authorization, owner_only=True)
    o = await req.json()
    r = recipes.validate(o["recipe"])
    jid = o.get("id") or secrets.token_hex(4)
    old = store.get("jobs", jid)
    if old and old.get("status") != "rejected":  # re-running a seed script must never wipe a project's progress
        raise HTTPException(409, f"a project with id {jid} already exists ({old.get('status')}, round {old.get('round')})")
    j = {"id": jid, "title": clean(o["title"], 80), "purpose": clean(o["purpose"], 1200), "recipe": r,
         "status": "review", "kind": "commons", "proposer": "Hive", "created": now(), "round": 0,
         "history": [], "cost": recipes.job_cost(r)}
    store.put("jobs", jid, j)
    return pub_job(j)


# ---------------- background + static ----------------
INSTANCE = secrets.token_hex(8)
STARTED = time.time()


def claim_leader():
    """Become the copy that writes (store.py: one writer at a time). True if this copy must stand
    by until the copy it replaced has stopped."""
    return store.claim_leader(INSTANCE)


def still_leader() -> bool:
    return store.leader_ok(0)  # a fresh read of meta/leader


def _after_takeover():
    """Runs once the copy we replaced has stopped and the store has reloaded, before this copy
    writes anything: forget round state read before the reload, re-chain lines the old copy wrote."""
    for jid in list(coord.state):
        with coord.job_lock(jid):
            coord.state.pop(jid, None)
    _blob_names.clear(); _blob_miss.clear()
    ledger_chain.backfill(store)


@app.exception_handler(store_mod.Replaced)
async def _replaced(req: Request, e: Exception):
    """Mid-handover between two copies of the server (a deploy): clients retry 5xx with the same body."""
    return JSONResponse({"detail": "The Hive server is restarting; try again in a few seconds."}, status_code=503,
                        headers={"Retry-After": "5", "Cache-Control": "no-store"})


@app.on_event("startup")
async def _bg():
    # asyncio.to_thread's default pool is cpu_count+4 threads (5-6 on Cloud Run); submissions,
    # leases and checks all use it, so give it room to queue on the coordinator lock.
    from concurrent.futures import ThreadPoolExecutor
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=48, thread_name_prefix="hive-io"))
    await asyncio.to_thread(claim_leader)
    store.on_reloaded = _after_takeover
    store.watch_leader()

    async def resume_checks():  # proposals whose checks a restart interrupted (after the takeover)
        await asyncio.sleep(5)
        while store.standby and not store.readonly:
            await asyncio.sleep(1)
        for j in store.all("jobs"):
            if j.get("status") == "checking":
                await run_checks(j["id"])
    asyncio.create_task(resume_checks())
    try:
        await outbox.start()
    except Exception as e:
        print("event bus unavailable, events kept in store only:", e)

    async def pump():
        while True:
            await asyncio.sleep(2)
            try:
                await outbox.flush()
            except Exception as e:
                print("outbox:", e)
    asyncio.create_task(pump())

    async def loop():
        while True:
            await asyncio.sleep(30)
            # store.watch_leader keeps meta/leader fresh, ends the standby (reload + _after_takeover)
            # and stops this copy's writes the moment a newer copy claims it
            if store.standby or not await asyncio.to_thread(store.leader_ok):
                continue
            try:
                record_network()
                await asyncio.to_thread(coord.tick)
                for d in store.all("datasets"):
                    if d["status"] == "notice" and d.get("notice_until") and d["notice_until"] < now():
                        d["status"] = "approved"; store.put("datasets", d["id"], d)
                cutoff = time.time() - 600
                for k in [k for k, t in _seen_sigs.items() if t < cutoff]:
                    _seen_sigs.pop(k, None)
                week = now() - 7 * 86400
                for d in [d for d in list(store.data["idem"].items()) if d[1].get("t", 0) < week]:
                    store.delete("idem", d[0])
                notify.expire_markers()
                for c in store_mod.WINDOWS:  # older ledger lines / events stay in the backend only
                    await asyncio.to_thread(store.trim, c, True)
            except Exception as e:  # keep the loop alive
                print("tick error:", type(e).__name__, e)
    asyncio.create_task(loop())


@app.on_event("shutdown")
async def _flush_store():
    """Cloud Run sends SIGTERM and allows ~10 s: write out changes still queued for Firestore."""
    if not await asyncio.to_thread(store.flush, 8.0):
        print("store: shutdown flush timed out with", store.pending(), "documents unwritten")


# ---------------- downloads ----------------
PUBLIC_URL = os.environ.get("HIVE_PUBLIC_URL", "").rstrip("/")
_src_cache: dict[str, tuple[bytes, str]] = {}


def _origin(req: Request) -> str:
    return PUBLIC_URL or str(req.base_url).rstrip("/")


def worker_source(origin: str) -> tuple[bytes, str]:
    """core/ + worker/ as a reproducible tarball, with pinned.json (this server's URL and
    signing key) inside the worker, so an installed worker trusts only this server."""
    import io, tarfile
    src = ROOT.parents[1]
    stamp = max(f.stat().st_mtime for pkg in ("core", "worker") for f in (src / pkg).rglob("*") if f.is_file())
    if _src_cache.get(origin, (None, None, None))[2] == stamp:  # rebuilt whenever the source changes
        return _src_cache[origin][:2]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        def add(path: Path, arc: str):
            ti = tarfile.TarInfo(arc); data = path.read_bytes()
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tar.addfile(ti, io.BytesIO(data))
        for pkg in ("core", "worker"):
            for f in sorted((src / pkg).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.name != "pinned.json" and not f.name.startswith("."):
                    add(f, str(f.relative_to(src)))
        pin = json.dumps({"server": origin, "server_pub": SERVER_PUB}).encode()
        ti = tarfile.TarInfo("worker/hive_worker/pinned.json"); ti.size, ti.mtime, ti.mode = len(pin), 0, 0o644
        tar.addfile(ti, io.BytesIO(pin))
    raw = buf.getvalue()
    _src_cache[origin] = (raw, sha256(raw), stamp)
    return raw, _src_cache[origin][1]


@app.get("/api/worker/version")
def worker_version(req: Request):
    """The newest worker source, signed with the server key so installed apps can trust the update."""
    _, sha = worker_source(_origin(req))
    if _ver_sig.get("sha") != sha:  # every installed app asks every 30 min; sign each version once
        _ver_sig.update(sha=sha, sig=SERVER_KEY.sign(f"hive-worker-src:{sha}".encode()))
    return {"sha": sha, "sig": _ver_sig["sig"]}


_ver_sig: dict = {}


@app.get("/dl/hive-src.tar.gz")
def dl_source(req: Request):
    raw, _ = worker_source(_origin(req))
    return Response(raw, media_type="application/gzip", headers={"Cache-Control": "no-cache"})


def _installer(req: Request, name: str) -> Response:
    origin = _origin(req)
    _, sha = worker_source(origin)
    text = (ROOT / name).read_text().replace("__SERVER__", origin).replace("__SHA__", sha)
    return Response(text, media_type="text/plain; charset=utf-8")


def _agent_doc(name: str, req: Request, ctype: str) -> Response:
    text = (ROOT / "agents" / name).read_text().replace("__SERVER__", _origin(req))
    return Response(text, media_type=ctype, headers={"Cache-Control": "public, max-age=300"})


@app.get("/llms.txt")
def llms_txt(req: Request):
    """Guide for AI agents: how to put a computer to work on Hive and how to get models."""
    return _agent_doc("llms.txt", req, "text/plain; charset=utf-8")


@app.get("/agents.md")
def agents_md(req: Request):
    return _agent_doc("llms.txt", req, "text/markdown; charset=utf-8")


@app.get("/skill/SKILL.md")
def skill_md(req: Request):
    return _agent_doc("SKILL.md", req, "text/markdown; charset=utf-8")


@app.get("/install.sh")
def install_sh(req: Request):
    return _installer(req, "install.sh")


@app.get("/install.ps1")
def install_ps1(req: Request):
    return _installer(req, "install.ps1")


# ---------------- discovery: search engines and AI agents ----------------
import html as _html
from urllib.parse import quote as _quote
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute

SITE_URL = "https://thehivenet.web.app"  # the one public home; copies on *.run.app ask not to be indexed
SITE_PAGES = ["/", "/contribute.html", "/download.html", "/models.html", "/learn.html", "/faq.html", "/datasets.html",
              "/credits.html", "/safety.html", "/privacy.html", "/rules.html", "/ledger.html"]
LISTED = ("running", "paused", "done")  # reviewed models; proposals still in review aren't put forward to search engines
STATUS_WORDS = {"running": "Training now", "paused": "Paused", "done": "Finished", "review": "In review",
                "flagged": "Paused by flags"}
_JOB_ID = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
API_NOTES = {
    "/api/stats": "Network totals: computers, compute, credits.",
    "/api/jobs": "Every project (model): id, title, purpose, status, votes, credits_left, val_loss, params, recipe.",
    "/api/jobs/{jid}": "One project with its training history and text samples.",
    "/api/jobs/{jid}/weights": "The current weights (safetensors).",
    "/api/datasets": "Approved and proposed datasets with licence, source and shard hashes.",
    "/api/datasets/{did}": "One dataset.",
    "/api/ledger": "The public, anonymous credit ledger, hash-chained (?who=FINGERPRINT&limit=N≤500&cursor=SEQ&order=asc|desc; next page cursor in the X-Next-Cursor header).",
    "/api/ledger/head": "The ledger chain's newest seq and hash, signed with the server key (verify with tools/verify_ledger.py).",
    "/api/jobs/{jid}/validation": "Hidden validation sample per round: the commitment for the open round and the seeds of closed rounds.",
    "/api/whoami/{pub}": "Everything stored about one member key.",
    "/api/catalog": "Allowed architectures, limits and approved datasets for proposals.",
    "/api/presets": "Ready-made model sizes for proposals and what each costs.",
    "/api/estimate": "Price a recipe before proposing it (parameters, memory, cost).",
    "/api/config": "Public site settings (public URL, support link).",
    "/api/requests": "Dataset suggestions from members and where their review stands.",
    "/api/server-key": "The server's public signing key (workers pin it).",
    "/api/blob/{name:path}": "Dataset shards and model weights for workers (checked against signed SHA-256 hashes).",
    "/api/worker/hello": "Signed. A worker says hello and offers its capacity.",
    "/api/worker/task": "Signed. Lease the next piece of training work.",
    "/api/worker/submit/{tid}": "Signed. Submit a finished piece; it's checked on test data before credits are paid.",
    "/api/propose/model": "Signed. Propose a project; its cost in credits is reserved and refunded if not approved.",
    "/api/propose/dataset": "Signed. Suggest a dataset by link.",
    "/api/donate": "Signed. Give credits to a project.",
    "/api/vote": "Signed. Vote for a project, or take the vote back (after 500 credits of work).",
    "/api/flag": "Signed. Flag a model for review.",
}


def _public_host(req: Request) -> str:
    """The host the visitor asked for. Firebase Hosting passes it on in X-Forwarded-Host."""
    return (req.headers.get("x-forwarded-host") or req.headers.get("host") or "").split(",")[0].strip().lower()


def _listed_jobs() -> list:
    js = [j for j in store.all("jobs") if j.get("status") in LISTED and j.get("kind") != "ops"]
    return sorted(js, key=lambda j: (LISTED.index(j["status"]), -(j.get("created") or 0)))


def _params(j) -> str:
    try:
        n = recipes.param_count(j["recipe"])
    except Exception:
        return ""
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


@app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
def robots_txt():
    return Response("# Hive: a volunteer network that trains open AI models. People, search engines and AI agents are welcome.\n"
                    f"# Guide for AI agents: {SITE_URL}/llms.txt\n"
                    "User-agent: *\nAllow: /\nDisallow: /api/admin/\n\n"
                    f"Sitemap: {SITE_URL}/sitemap.xml\n",
                    media_type="text/plain; charset=utf-8", headers={"Cache-Control": "public, max-age=3600"})


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
def sitemap_xml():
    def url(loc, t=None):
        lm = f"<lastmod>{time.strftime('%Y-%m-%d', time.gmtime(t))}</lastmod>" if isinstance(t, (int, float)) and t > 0 else ""
        return f"  <url><loc>{_html.escape(loc)}</loc>{lm}</url>"
    urls = [url(SITE_URL + p) for p in SITE_PAGES]
    urls += [url(f"{SITE_URL}/model.html?id={_quote(j['id'])}", j.get("finished") or j.get("started") or j.get("created"))
             for j in _listed_jobs()]
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
           + "\n".join(urls) + "\n</urlset>\n")
    return Response(xml, media_type="application/xml", headers={"Cache-Control": "public, max-age=3600"})


def _api_summary(origin: str) -> str:
    out = ["# Public HTTP API", "",
           f"Base URL: {origin}. JSON in and out, no account or API key. Interactive docs: {origin}/api/docs",
           "GET requests need nothing. Member requests (POST) are signed with the member's own key: headers X-Hive-Key "
           "(public key bundle), X-Hive-Ts (unix seconds) and X-Hive-Sig, a hybrid ML-DSA-65 + Ed25519 signature over "
           "\"METHOD\\nPATH\\nTS\\nsha256(body)\". Requests older than 5 minutes, or seen before, are refused. The `hive` "
           "command and the MCP server sign for you, so agents rarely need to do this by hand.", ""]
    for r in app.routes:
        if not isinstance(r, APIRoute) or not r.path.startswith("/api/") or r.path.startswith("/api/admin"):
            continue
        note = API_NOTES.get(r.path) or (r.endpoint.__doc__ or "").strip().split("\n")[0]
        out.append(f"- {' '.join(sorted(r.methods - {'HEAD'}))} {r.path}" + (f": {note}" if note else ""))
    return "\n".join(out)


def _faq_text() -> str:
    page = (ROOT / "static" / "faq.html").read_text()
    for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        d = json.loads(block)
        if d.get("@type") == "FAQPage":
            return "# Questions and answers\n\n" + "\n\n".join(
                f"## {q['name']}\n\n{q['acceptedAnswer']['text']}" for q in d["mainEntity"])
    return ""


def _models_text(origin: str) -> str:
    out = ["# Models right now", ""]
    for j in _listed_jobs():
        out.append(f"- {j['title']} (id `{j['id']}`, {STATUS_WORDS.get(j['status'], j['status'])}, {_params(j)} parameters): "
                   f"{(j.get('purpose') or '').strip()} Page: {origin}/model.html?id={_quote(j['id'])}"
                   + (f" Download: {origin}/api/jobs/{_quote(j['id'])}/package.zip" if j.get("weights_blob") else ""))
    return "\n".join(out if len(out) > 2 else out + ["No models yet."])


@app.api_route("/llms-full.txt", methods=["GET", "HEAD"], include_in_schema=False)
def llms_full_txt(req: Request):
    """llms.txt, the Agent Skill, the API, the FAQ and today's models, in one file for AI agents."""
    origin = _origin(req)
    doc = lambda n: (ROOT / "agents" / n).read_text().replace("__SERVER__", origin).strip()
    head = ("# Hive: everything for AI agents in one file\n\n"
            "> Hive is a volunteer network that trains small, open AI models on idle computers. "
            "This file joins the agent guide (/llms.txt, also served as /agents.md), the Agent Skill (/skill/SKILL.md), "
            "a summary of the public API, the FAQ and the current models.")
    parts = [head, doc("llms.txt"), f"# Agent Skill ({origin}/skill/SKILL.md)\n\n" + doc("SKILL.md"),
             _api_summary(origin), _faq_text(), _models_text(origin)]
    return Response("\n\n---\n\n".join(p for p in parts if p) + "\n", media_type="text/plain; charset=utf-8",
                    headers={"Cache-Control": "public, max-age=300"})


def _with_meta(page: str, title: str, desc: str, url: str) -> str:
    t, d, u = _html.escape(title), _html.escape(desc), _html.escape(url)
    page = re.sub(r"<title>.*?</title>", lambda m: f"<title>{t}</title>", page, count=1)
    page = re.sub(r'(<meta (?:name|property)="(?:og:|twitter:)title" content=")[^"]*"', lambda m: m.group(1) + t + '"', page)
    page = re.sub(r'(<meta (?:name|property)="(?:og:|twitter:)?description" content=")[^"]*"', lambda m: m.group(1) + d + '"', page)
    return re.sub(r'(<link rel="canonical" href="|<meta property="og:url" content=")[^"]*"', lambda m: m.group(1) + u + '"', page)


@app.api_route("/models.html", methods=["GET", "HEAD"], include_in_schema=False)
def models_page():
    """The models page with the list already in it, for readers and fetchers that don't run JavaScript."""
    page = (ROOT / "static" / "models.html").read_text()
    js, groups, e = _listed_jobs(), [], _html.escape
    for st in LISTED:
        rows = [f'<li><a href="/model.html?id={_quote(j["id"])}"><strong>{e(j["title"])}</strong></a>'
                f'{" (" + _params(j) + " parameters)" if _params(j) else ""}: {e((j.get("purpose") or "").strip())}</li>'
                for j in js if j["status"] == st]
        if rows:
            groups.append(f'<h2>{STATUS_WORDS[st]} <span class="mute">{len(rows)}</span></h2><ul class="ssr-models">{"".join(rows)}</ul>')
    if groups:
        page = page.replace('<p class="loading">Loading models…</p>', '<div class="ssr">' + "".join(groups) + "</div>", 1)
    return HTMLResponse(page)


@app.api_route("/model.html", methods=["GET", "HEAD"], include_in_schema=False)
def model_page(id: str | None = None):
    """One model's page with its title, purpose and key facts already in it (the JavaScript then fills in the rest)."""
    page = (ROOT / "static" / "model.html").read_text()
    if not id:
        return HTMLResponse(page)
    j = store.get("jobs", id) if _JOB_ID.match(id) else None
    if not j or j.get("status") == "rejected":
        return HTMLResponse(page.replace('<h1 id="title">Loading…</h1>', '<h1 id="title">Model not found</h1>', 1), status_code=404)
    e, title, purpose = _html.escape, j.get("title") or j["id"], (j.get("purpose") or "").strip()
    desc = (purpose[:197] + "…") if len(purpose) > 200 else (purpose or f"{title}: an open model trained by the Hive volunteer network.")
    page = _with_meta(page, f"{title} · Hive", desc, f"{SITE_URL}/model.html?id={_quote(j['id'])}")
    if j.get("status") not in LISTED:  # not reviewed yet, or paused by flags
        page = page.replace("</head>", '<meta name="robots" content="noindex">\n</head>', 1)
    h = j.get("history") or []
    facts = [("Status", STATUS_WORDS.get(j.get("status"), j.get("status"))), ("Parameters", _params(j)),
             ("Contributors", coord_mod.contributor_count(j)), ("Updates accepted", j.get("accepted") or 0),
             ("Test loss (data it never trained on)", round(h[-1]["val_loss"], 3) if h and isinstance(h[-1].get("val_loss"), (int, float)) else None)]
    dl = "".join(f"<div><dt>{e(k)}</dt><dd>{e(str(v))}</dd></div>" for k, v in facts if v not in (None, ""))
    links = [f'<a href="/api/jobs/{_quote(j["id"])}/package.zip">Download the model (weights, code and a script)</a>'] if j.get("weights_blob") else []
    links.append('<a href="/models.html">All models</a>')
    page = page.replace('<h1 id="title">Loading…</h1>', f'<h1 id="title">{e(title)}</h1>', 1)
    page = page.replace('<p id="purpose"></p>', f'<p id="purpose">{e(purpose)}</p>', 1)
    page = page.replace('<div id="body"></div>', f'<div id="body"><section class="band"><div class="wrap stack"><dl class="kv">{dl}</dl>'
                        f'<p>{" · ".join(links)}</p></div></section></div>', 1)
    return HTMLResponse(page)


@app.middleware("http")
async def discovery_headers(req: Request, call_next):
    """Only thehivenet.web.app gets indexed; HTML pages point agents at /llms.txt."""
    resp = await call_next(req)
    if _public_host(req).endswith(".run.app"):
        resp.headers["X-Robots-Tag"] = "noindex"
    if resp.headers.get("content-type", "").startswith("text/html"):
        resp.headers["Link"] = '</llms.txt>; rel="llms-txt", </llms-full.txt>; rel="llms-full-txt", </sitemap.xml>; rel="sitemap"'
    return resp


@app.middleware("http")
async def headers(req: Request, call_next):
    resp = await call_next(req)
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Permissions-Policy"] = "interest-cohort=(), camera=(), microphone=(), geolocation=()"
    if req.url.path.startswith("/api/") and "Cache-Control" not in resp.headers:
        resp.headers["Cache-Control"] = "no-store"
    elif req.url.path.startswith(("/vendor/", "/fonts/")):
        resp.headers["Cache-Control"] = "public, max-age=86400"
    elif "Cache-Control" not in resp.headers:
        resp.headers["Cache-Control"] = "no-cache"  # always revalidate pages and scripts
    return resp


from . import approve  # noqa: E402  (owner's /approve/<kind>/<id> pages, linked from text alerts)
approve.install(app, __import__(__name__, fromlist=["_"]))
app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
