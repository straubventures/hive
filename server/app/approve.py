"""The owner's approval pages, opened from a text alert: /approve/<kind>/<id>?t=<signed token>.
The signed link (7 days) only shows the item. Approving, rejecting, or closing an incident needs
the owner's authenticator code typed on the page; the decision goes through main.apply_review,
the same code the admin page uses. Incident pages never show or link the material itself."""
import asyncio, base64, html, io, os, time
from urllib.parse import parse_qs, quote
from fastapi import Request, HTTPException
from fastapi.responses import HTMLResponse
from starlette.routing import Mount
from . import mfa, notify

M = None  # the main module (store, blobs, apply_review, ...), set by install()
e = lambda s: html.escape(str(s if s is not None else ""), quote=True)
CYBERTIP = "https://report.cybertip.org/"
COLL = {"job": "jobs", "request": "requests", "dataset": "datasets", "incident": "incidents"}
OPEN = {"job": ("review",), "request": ("review",), "dataset": ("review",), "incident": ("open",)}
NOUN = {"job": "project", "request": "dataset suggestion", "dataset": "dataset", "incident": "safety incident"}


def install(app, main_module):
    global M
    M = main_module
    notify.setup(M.store, bytes.fromhex(M._key_hex), os.environ.get("HIVE_PUBLIC_URL", "https://thehivenet.web.app"))
    app.add_api_route("/approve/{kind}/{id_}", page, methods=["GET"], include_in_schema=False)
    app.add_api_route("/approve/{kind}/{id_}", act, methods=["POST"], include_in_schema=False)
    app.router.routes.sort(key=lambda r: isinstance(r, Mount))  # stay ahead of the static mount at "/"


# ---------- layout ----------
def shell(title: str, body: str, status=200) -> HTMLResponse:
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · Hive</title><meta name="robots" content="noindex, nofollow"><meta name="color-scheme" content="light dark">
<link rel="stylesheet" href="/css/fonts.css"><link rel="stylesheet" href="/css/site.css">
<style>
.ap{{max-width:720px;margin:0 auto;padding:20px 16px 64px}} .ap h1{{font-size:clamp(26px,7vw,40px)}}
.ap .card{{margin:0 0 18px}} .ap dl.rows{{margin:0}} .ap dl.rows div{{padding:8px 0;border-bottom:1px solid var(--soft)}}
.ap dl.rows dt{{font-size:13.5px;color:var(--mute)}} .ap dl.rows dd{{margin:0;font-weight:600;overflow-wrap:anywhere}}
.ap .chk{{list-style:none;padding:0}} .ap .chk li{{padding:8px 0;border-bottom:1px solid var(--soft)}}
.ap .pass{{color:var(--ok);font-weight:700}} .ap .need{{color:var(--acc);font-weight:700}}
.ap .ex{{white-space:pre-wrap;font-size:13.5px;max-height:220px;overflow:auto}}
.ap .imgs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(64px,1fr));gap:6px}} .ap .imgs img{{width:100%;image-rendering:pixelated;border:1px solid var(--soft)}}
.ap form .btn{{width:100%;justify-content:center;margin-top:10px}} .ap input[name=code]{{font-size:24px;letter-spacing:.2em;text-align:center}}
</style></head><body><main class="ap" id="main">
<p><a href="/" class="mute">Hive</a> · <span class="mute">owner review</span></p>
{body}
</main></body></html>"""
    return HTMLResponse(doc, status_code=status, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


def rows(pairs) -> str:
    return '<dl class="rows">' + "".join(f"<div><dt>{e(k)}</dt><dd>{v}</dd></div>" for k, v in pairs) + "</dl>"


def when(ts) -> str:
    return time.strftime("%d %b %Y, %H:%M UTC", time.gmtime(ts)) if ts else "unknown"


def bad_link():
    return shell("Link not valid", '<h1>This link has expired or isn\'t valid</h1><p>Links in Hive texts work for 7 days. '
                 'Everything waiting for review is also on the <a href="/admin.html">admin page</a>.</p>', 403)


# ---------- what each kind shows ----------
CHECK_NAME = {"words": "Word screening", "links": "Links and contact details", "purpose": "Moderation of the title and purpose",
              "trains": "Training test (3 steps on a cut-down copy)", "checks": "Automated checks", "start": "Starting"}


def check_list(checks) -> str:
    if not checks:
        return '<p class="mute">No automated check results were recorded.</p>'
    out = []
    for c in checks:
        name = CHECK_NAME.get(c.get("name"), c.get("name"))
        if c.get("ok"):
            state, why = '<span class="pass">Passed</span>', e(c.get("detail"))
        elif c.get("unavailable"):
            state, why = '<span class="need">Couldn\'t run</span>', e(c.get("detail")) + " A person has to decide instead."
        else:
            state, why = '<span class="need">Needs a person</span>', e(plain(c))
        out.append(f"<li><b>{e(name)}</b>: {state}<br><span class=\"small\">{why}</span></li>")
    return '<ul class="chk">' + "".join(out) + "</ul>"


def plain(c) -> str:
    d = str(c.get("detail") or "")
    if c.get("name") == "purpose":
        return f"Google's moderation service rated it likely to be about: {d}. That is a judgement of the words, not proof of harm."
    if c.get("name") == "words":
        return f"It uses words that often go with harmful projects: {d}. Many innocent projects use them too."
    return d


def preset_of(r) -> str:
    for k, p in M.recipes.PRESETS.items():
        if p["recipe"]["arch"] == r.get("arch") and p["recipe"]["config"] == r.get("config"):
            return p["label"]
    return f"Custom {r.get('arch')}"


def job_body(j) -> str:
    r = j.get("recipe") or {}
    d = M.store.get("datasets", r.get("dataset")) or {}
    t = r.get("train") or {}
    info = rows([
        ("Purpose", e(j.get("purpose"))),
        ("Dataset", e(f"{d.get('name') or r.get('dataset')} ({r.get('dataset')})")),
        ("Size", e(f"{preset_of(r)}: {M.recipes.param_count(r):,} parameters, {t.get('rounds')} rounds" if r else "unknown")),
        ("Cost", e(f"{j.get('cost', 0)} credits; {j.get('escrow', 0)} still reserved from the proposer"
                   + (f", {j.get('funding', 0)} from donations" if j.get("funding") else ""))),
        ("Proposed by", e(f"member {j.get('proposer') or 'Hive'} (anonymous) on {when(j.get('created'))}")),
        ("Status", e(j.get("status"))),
    ])
    smoke = next((c for c in j.get("checks") or [] if c.get("name") == "trains"), None)
    smoke_html = (f"<p>{'<span class=pass>It trained.</span>' if smoke.get('ok') else '<span class=need>It did not pass.</span>'} {e(smoke.get('detail'))}</p>"
                  if smoke else '<p class="mute">The training test didn\'t run.</p>')
    reasons = notify.job_reasons(j)
    return (f'<h1>{e(j.get("title"))}</h1><p class="note">The automated checks sent this project to a person: {e(reasons)}. '
            f'If you approve it, it starts training straight away. If you reject it, every credit is refunded.</p>'
            f'<div class="card">{info}</div><div class="card"><h3>Automated checks</h3>{check_list(j.get("checks"))}</div>'
            f'<div class="card"><h3>Training test</h3>{smoke_html}</div>')


def request_body(r) -> str:
    scr = r.get("screen") or {}
    flagged = scr.get("blocked") or scr.get("warnings")
    fp = r.get("proposer")
    accepted = sum(int(w.get("accepted") or 0) for pub, w in M.store.data["workers"].items() if fp and M.same_fp(M.fingerprint(pub), fp))
    info = rows([
        ("Link (shown as text, not opened)", f'<code>{e(r.get("source_url"))}</code><br><span class="small mute">Hive has screened the words of this link but '
                                             f'has not opened the page. Don\'t open it on this phone unless you trust the site; '
                                             f'the data is scanned piece by piece when it is uploaded.</span>'),
        ("Kind", e(r.get("kind"))),
        ("License", e(r.get("license") or "not given")),
        ("Description", e(r.get("description"))),
        ("Suggested", e(when(r.get("created")))),
        ("Suggester's track record", e(f"{accepted} accepted pieces of work")),
    ])
    s = ('<span class="pass">Clean.</span> No blocked or warning words.' if not flagged else
         f'<span class="need">Flagged.</span> Words that often go with harmful data: {e(", ".join((scr.get("blocked") or []) + (scr.get("warnings") or [])))}.')
    return (f'<h1>Dataset suggestion: {e(r.get("name"))}</h1><p class="note">A member suggested this dataset. Accepting it doesn\'t download '
            f'anything; it tells members you\'ll consider adding it. The data itself is scanned when it is uploaded.</p>'
            f'<div class="card">{info}</div><div class="card"><h3>Screening</h3><p>{s}</p></div>')


def _png(img) -> str:
    import numpy as np
    from PIL import Image
    a = img.transpose(1, 2, 0)
    a = a[:, :, 0] if a.shape[2] == 1 else a[:, :, :3]
    buf = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def preview(d) -> str:
    """Excerpts / thumbnails ONLY from pieces whose scan passed (rules + moderation, or SafeSearch)."""
    passed = [s for s in ([d["val_shard"]] if d.get("val_shard") else []) + list(d.get("shards") or []) if s.get("scan_ok")]
    held = len(d.get("shards") or []) + (1 if d.get("val_shard") else 0) - len(passed)
    note = (f'<p class="small mute">{held} piece(s) didn\'t pass every automated scan (or were scanned before this page existed), '
            f'so nothing from them is shown here. Use the admin page\'s review screen for those.</p>' if held else "")
    if not passed:
        return note or '<p class="mute">No data uploaded yet.</p>'
    import random
    rnd = random.Random(d["id"])
    pick = [passed[i] for i in sorted({0, len(passed) // 2, len(passed) - 1})]
    try:
        if d.get("kind") == "text":
            ex = []
            for sh in pick:
                raw = M.blobs.get(sh["blob"]) or b""
                a = rnd.randrange(0, max(1, len(raw) - 700))
                ex.append(f'<pre class="ex">{e(raw[a:a + 700].decode("ascii", "replace"))}</pre>')
            return note + "".join(ex)
        from safetensors.numpy import load as np_load
        t = np_load(M.blobs.get(pick[-1]["blob"]))
        x, y = t["x"], t["y"]
        labels = d.get("labels") or []
        ids = rnd.sample(range(len(x)), min(24, len(x)))
        cells = "".join(f'<figure style="margin:0"><img alt="" src="{_png(x[i])}"><figcaption class="small">'
                        f'{e(labels[int(y[i])] if int(y[i]) < len(labels) else int(y[i]))}</figcaption></figure>' for i in ids)
        return note + f'<div class="imgs">{cells}</div>'
    except Exception as ex:
        return note + f'<p class="mute">Couldn\'t load a preview ({e(ex.__class__.__name__)}).</p>'


def scan_summary(s) -> str:
    if s.get("moderation_error"):
        return f'<span class="need">Moderation couldn\'t run</span> ({e(s["moderation_error"])}); only you can approve this dataset.'
    if s.get("kind") == "image":
        return (('<span class="pass">Passed.</span> ' if s.get("ok") else '<span class="need">Needs a look.</span> ')
                + e(f"{s.get('images')} images checked with SafeSearch; {s.get('adult_sheets', 0)} adult sheets, "
                    f"{s.get('racy_or_violent_sheets', 0)} racy/violent sheets. Known-image hash matching: {s.get('hash_match')}."))
    worst = ", ".join(f"{k} {round(v * 100)}%" for k, v in (s.get("moderation") or {}).items())
    return (('<span class="pass">Passed.</span> ' if s.get("ok") else '<span class="need">Needs a look.</span> ')
            + e(f"Checked {s.get('checked', 'the text')}. Explicit words per MB: {s.get('explicit_per_mb', 0)}, personal data per MB: "
                f"{s.get('pii_per_mb', 0)}." + (f" Highest moderation scores (how likely Google thinks a sample is about it): {worst}." if worst else "")))


def dataset_body(d) -> str:
    info = rows([
        ("Kind", e(d.get("kind"))), ("Source", f'<code>{e(d.get("source_url"))}</code>'), ("License", e(d.get("license"))),
        ("Description", e(d.get("description"))),
        ("Size", e(f"{len(d.get('shards') or [])} pieces, {round((d.get('size') or 0) / 1e6, 1)} MB"
                   + (", plus test data" if d.get("val_shard") else ", no test data yet"))),
    ])
    scans = "".join(f"<li>{scan_summary(s)}</li>" for s in d.get("screen") or []) or "<li>No scans recorded.</li>"
    return (f'<h1>Dataset: {e(d.get("name") or d.get("id"))}</h1><p class="note">Approving starts a public notice period '
            f'(7 days unless you change it below); after that projects can train on it.</p>'
            f'<div class="card">{info}</div><div class="card"><h3>Latest scans</h3><ul class="chk">{scans}</ul></div>'
            f'<div class="card"><h3>Samples (from pieces that passed scanning)</h3>{preview(d)}</div>')


def incident_body(i) -> str:
    """Never the material, its terms, its dataset contents or any link to them."""
    scan = i.get("scan") or {}
    counts = [("Abuse-material term matches", scan.get("abuse_terms")), ("Minors-near-sexual-terms matches", scan.get("minor_sexual_hits")),
              ("Known-image hash matches", scan.get("hash_match"))]
    info = rows([("SHA-256 of the blocked upload", f'<code>{e(i.get("sha256"))}</code>'), ("Size", e(f"{i.get('size')} bytes")),
                 ("First attempt", e(when(i.get("at")))), ("Attempts", e(i.get("attempts", 1)))]
                + [("Rules that fired", e(f"{len(i.get('rules') or [])} rule(s)"))]
                + [(k, e(v)) for k, v in counts if v not in (None, "")])
    return ('<h1>A safety incident needs your attention</h1>'
            '<p class="note">An upload was blocked as suspected child sexual abuse material. <b>Nothing was stored</b>, and this page '
            'deliberately shows none of it. In the US you are required to report apparent CSAM to NCMEC\'s CyberTipline; '
            'give them the hash, size and time below.</p>'
            f'<div class="card">{info}</div>'
            f'<p><a class="btn btn-primary" href="{CYBERTIP}" target="_blank" rel="noopener noreferrer">Open the CyberTipline</a></p>')


BODY = {"job": job_body, "request": request_body, "dataset": dataset_body, "incident": incident_body}


def action_form(kind, id_, token, msg="") -> str:
    act = f"/approve/{kind}/{quote(id_, safe='')}"
    if kind == "incident":
        buttons = ('<button class="btn btn-primary" name="decision" value="reported">Mark reported</button>'
                   '<button class="btn" name="decision" value="dismiss">Dismiss (not abuse material)</button>')
        extra = '<label for="reason" style="margin-top:12px">Note (optional, e.g. the CyberTipline report number)</label><input type="text" id="reason" name="reason" maxlength="300">'
    else:
        buttons = ('<button class="btn btn-primary" name="decision" value="approve">Approve</button>'
                   '<button class="btn btn-danger" name="decision" value="reject">Reject</button>')
        extra = ('<label for="reason" style="margin-top:12px">Reason (needed to reject; members see it)</label>'
                 '<input type="text" id="reason" name="reason" maxlength="300">')
        if kind == "dataset":
            extra += '<label for="notice" style="margin-top:12px">Public notice before use (days)</label><input type="number" id="notice" name="notice_days" value="7" min="0" max="90">'
    alert = f'<p class="alert" role="alert">{e(msg)}</p>' if msg else ""
    return (f'<div class="card"><h3>Decide</h3>{alert}<form method="post" action="{act}">'
            f'<input type="hidden" name="t" value="{e(token)}">'
            '<label for="code">Code from your authenticator app</label>'
            '<input type="text" id="code" name="code" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9 ]*" maxlength="8" required>'
            f'{extra}{buttons}</form><p class="small mute">The link only lets you look. Every decision needs a fresh code.</p></div>')


def render(kind, id_, token, msg="", status=200):
    item = M.store.get(COLL[kind], id_)
    if not item:
        return shell("Not found", f"<h1>This {NOUN[kind]} no longer exists</h1>", 404)
    body = BODY[kind](item)
    if item.get("status") in OPEN[kind]:
        body += action_form(kind, id_, token, msg)
    else:
        rv = item.get("review") or {}
        body += (f'<p class="ok-msg">Already decided: {e(item.get("status"))}'
                 + (f' by {e(rv.get("by"))} on {e(when(rv.get("at")))}' if rv else "") + ".</p>")
    return shell(f"Review {NOUN[kind]}", body, status)


# ---------- routes ----------
def page(kind: str, id_: str, t: str = ""):
    if kind not in COLL or not notify.verify_token(kind, id_, t):
        return bad_link()
    return render(kind, id_, t)


def check_owner_code(code: str) -> str | None:
    """None if the code is right (and burns it), else a message. Same lockout as the admin sign-in."""
    key = "mfa-owner"
    m = M.store.get("meta", key)
    if not m or not m.get("secret"):
        return "Two-step sign-in isn't set up yet. Sign in once on the admin page to set it up."
    if m.get("locked", 0) > time.time():
        return f"Too many wrong codes. Try again in {int((m['locked'] - time.time()) // 60) + 1} minutes."
    step = mfa.check(m["secret"], code, m.get("last", 0))
    if step is None:
        m["fails"] = m.get("fails", 0) + 1
        if m["fails"] >= mfa.MAX_FAILS:
            m["fails"], m["locked"] = 0, time.time() + mfa.LOCK_S
        M.store.put("meta", key, m)
        return "That code isn't right. Use the newest code from your authenticator app."
    m.update(last=step, fails=0, locked=0)
    M.store.put("meta", key, m)
    return None


async def act(kind: str, id_: str, req: Request):
    f = {k: v[0] for k, v in parse_qs((await req.body()).decode("utf-8", "replace")).items()}
    token = f.get("t", "")
    if kind not in COLL or not notify.verify_token(kind, id_, token):
        return bad_link()
    decision, reason = f.get("decision"), M.clean(f.get("reason"), 300)
    allowed = ("reported", "dismiss") if kind == "incident" else ("approve", "reject")
    if decision not in allowed:
        return render(kind, id_, token, "Choose one of the buttons.", 400)
    if decision == "reject" and len(reason) < 3:
        return render(kind, id_, token, "Add a short reason to reject.", 400)
    item = M.store.get(COLL[kind], id_)
    if not item or item.get("status") not in OPEN[kind]:
        return render(kind, id_, token, "", 409)
    msg = check_owner_code(f.get("code", ""))
    if msg:
        await asyncio.sleep(0.4)
        return render(kind, id_, token, msg, 401)
    o = {"kind": kind, "id": id_, "decision": decision, "notes": reason}
    if kind == "dataset":
        o["notice_days"] = f.get("notice_days", 7)
    try:
        await M.apply_review("owner", o)
    except HTTPException as ex:
        return render(kind, id_, token, f"Couldn't apply that: {ex.detail}", ex.status_code)
    done = {"approve": "Approved", "reject": "Rejected", "reported": "Marked reported", "dismiss": "Dismissed"}[decision]
    return shell("Done", f'<h1>{done}</h1><p class="ok-msg">{done}: this {NOUN[kind]} is now '
                         f'{e((M.store.get(COLL[kind], id_) or {}).get("status"))}.</p><p><a href="/admin.html">Admin page</a></p>')
