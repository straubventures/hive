"""Owner text alerts. When something lands in front of the owner (a project the automated checks
sent to a person, a member's dataset suggestion, new dataset data, a safety incident) the owner
gets one SMS with a signed link to /approve/<kind>/<id>. The link only shows the item; acting on
it needs the owner's authenticator code on that page.

Sends through Twilio's REST API when TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM and
HIVE_OWNER_PHONE are all set; otherwise it logs and does nothing. Never raises into callers.
Each item is texted at most once (a marker in the `meta` collection survives restarts), and at
most MAX_PER_HOUR texts go out per hour, then one summary text until the hour is up.
Texts never carry member identifiers, member-written links or flagged content."""
import hashlib, hmac, logging, os, re, threading, time

log = logging.getLogger("hive.notify")
MAX_PER_HOUR = 20
MARKER_TTL_S = 30 * 86400  # "already texted about this item" markers expire after 30 days
LINK_TTL = 7 * 86400
KINDS = ("job", "request", "dataset", "incident")

_store = None
_secret = b""
_public_url = ""
_lock = threading.Lock()
_send_hook = None  # tests can replace the HTTP call


def setup(store, secret: bytes, public_url: str):
    global _store, _secret, _public_url
    _store, _public_url = store, public_url.rstrip("/")
    _secret = hmac.new(secret, b"hive-approve-link-v1", hashlib.sha256).digest()  # derived; not the server key itself


def configured() -> bool:
    return all(os.environ.get(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM", "HIVE_OWNER_PHONE"))


# ---------- signed links ----------
def _sig(kind: str, id_: str, exp: int) -> str:
    return hmac.new(_secret, f"{kind}\n{id_}\n{exp}".encode(), hashlib.sha256).hexdigest()[:40]


def make_token(kind: str, id_: str, now: float | None = None) -> str:
    exp = int((now or time.time()) + LINK_TTL)
    return f"{exp}.{_sig(kind, id_, exp)}"


def verify_token(kind: str, id_: str, token: str | None, now: float | None = None) -> bool:
    try:
        exp_s, sig = str(token or "").split(".", 1)
        exp = int(exp_s)
    except ValueError:
        return False
    if not _secret or exp < (now or time.time()) or exp > (now or time.time()) + LINK_TTL + 60:
        return False
    return hmac.compare_digest(sig, _sig(kind, id_, exp))


def link(kind: str, id_: str) -> str:
    from urllib.parse import quote
    return f"{_public_url}/approve/{kind}/{quote(id_, safe='')}?t={make_token(kind, id_)}"


# ---------- message text ----------
_URLISH = re.compile(r"(?i)(https?://|www\.|[a-z0-9-]+\.[a-z]{2,}\b|@)")


def safe_title(t: str, flagged: bool) -> str:
    """A short, link-free version of a member-written title, or nothing if anything flagged it."""
    if flagged:
        return "(title hidden: it was flagged)"
    t = re.sub(r"[^\x20-\x7e]", "", str(t or "")).strip()
    if _URLISH.search(t):
        return "(title hidden: contains a link)"
    return f"'{t[:40]}{'...' if len(t) > 40 else ''}'"


CHECK_REASON = {"words": "flagged words", "links": "has a link or contact details", "trains": "training test didn't pass",
                "checks": "checks couldn't finish", "start": "couldn't start"}


def job_reasons(job: dict) -> str:
    out = []
    for c in job.get("checks") or []:
        if c.get("ok"):
            continue
        if c.get("name") == "purpose":
            out.append("moderation offline" if c.get("unavailable") else "moderation flagged it")
        else:
            out.append(CHECK_REASON.get(c.get("name"), "a check needs a person"))
    return ", ".join(dict.fromkeys(out)) or "needs a person"


def job_flagged(job: dict) -> bool:
    scr = job.get("screen") or {}
    return bool(scr.get("blocked") or scr.get("warnings")) or any(
        not c.get("ok") and not c.get("unavailable") and c.get("name") in ("words", "purpose", "links") for c in job.get("checks") or [])


# ---------- sending ----------
def _twilio_post(body: str):
    import httpx
    sid = os.environ["TWILIO_ACCOUNT_SID"]
    r = httpx.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                   auth=(sid, os.environ["TWILIO_AUTH_TOKEN"]),
                   data={"To": os.environ["HIVE_OWNER_PHONE"], "From": os.environ["TWILIO_FROM"], "Body": body}, timeout=20)
    r.raise_for_status()


def _send_now(body: str):
    try:
        (_send_hook or _twilio_post)(body)
        log.info("owner text sent")
    except Exception as e:  # never surfaces; the owner still sees the item on the admin page
        log.warning("owner text failed: %s", e.__class__.__name__)


def _rate_ok(now: float) -> str:
    """'send', 'summary' (send one summary instead) or 'drop'."""
    r = _store.get("meta", "notify-rate") or {"id": "notify-rate", "sent": [], "summary_at": 0}
    r["sent"] = [t for t in r.get("sent", []) if t > now - 3600]
    if len(r["sent"]) < MAX_PER_HOUR:
        r["sent"].append(now); verdict = "send"
    elif r.get("summary_at", 0) <= now - 3600:
        r["summary_at"] = now; verdict = "summary"
    else:
        verdict = "drop"
    _store.put("meta", "notify-rate", r)
    return verdict


def send_once(key: str, body: str, wait: bool = False) -> bool:
    """Text `body` unless `key` was already texted. Returns True if a text was queued."""
    try:
        if _store is None:
            return False
        with _lock:
            mk = "notify-" + hashlib.sha256(key.encode()).hexdigest()[:32]
            now = time.time()
            old = _store.get("meta", mk)
            if old and old.get("at", 0) > now - MARKER_TTL_S:
                return False
            if not configured():
                _store.put("meta", mk, {"id": mk, "at": int(now), "sent": False})
                log.info("owner text skipped (Twilio not configured): %s", body)
                return False
            verdict = _rate_ok(now)
            _store.put("meta", mk, {"id": mk, "at": int(now), "sent": verdict != "drop", "rate": verdict})
        if verdict == "drop":
            return False
        if verdict == "summary":
            body = f"Hive: more items are waiting for review than I text about ({MAX_PER_HOUR} an hour). See {_public_url}/review.html"
        t = threading.Thread(target=_send_now, args=(body,), daemon=True)
        t.start()
        if wait:
            t.join(30)
        return True
    except Exception as e:
        log.warning("owner text not queued: %s", e.__class__.__name__)
        return False


def expire_markers(now: float | None = None) -> int:
    """Delete "already texted" markers older than MARKER_TTL_S (the server's periodic tick)."""
    if _store is None:
        return 0
    cut = (now or time.time()) - MARKER_TTL_S
    with _lock:
        old = [k for k, d in list(_store.data["meta"].items())
               if k.startswith("notify-") and k != "notify-rate" and isinstance(d, dict) and d.get("at", 0) < cut]
        for k in old:
            _store.delete("meta", k)
    return len(old)


# ---------- the events ----------
def job_review(job: dict, wait=False):
    try:
        body = (f"Hive: new project to review: {safe_title(job.get('title'), job_flagged(job))} "
                f"(checks: needs a person - {job_reasons(job)}). Review: {link('job', job['id'])}")
        return send_once(f"job:{job['id']}", body, wait)
    except Exception:
        return False


def request_review(req: dict, wait=False):
    try:
        scr = req.get("screen") or {}
        flagged = bool(scr.get("blocked") or scr.get("warnings"))
        body = (f"Hive: new dataset suggestion to review: {safe_title(req.get('name'), flagged)} "
                f"(screening: {'flagged words' if flagged else 'clean'}). Review: {link('request', req['id'])}")
        return send_once(f"request:{req['id']}", body, wait)
    except Exception:
        return False


def dataset_review(d: dict, wait=False):
    try:
        scans = d.get("screen") or []
        state = ("moderation offline on a piece" if any(s.get("moderation_error") for s in scans)
                 else "clean" if all(s.get("ok") for s in scans) else "needs a look")
        body = (f"Hive: dataset {safe_title(d.get('name') or d.get('id'), False)} has data waiting for your approval "
                f"(scanning: {state}). Review: {link('dataset', d['id'])}")
        return send_once(f"dataset:{d['id']}", body, wait)
    except Exception:
        return False


def incident(iid: str, wait=False):
    try:
        return send_once(f"incident:{iid}", f"Hive: a safety incident needs your attention. {link('incident', iid)}", wait)
    except Exception:
        return False
