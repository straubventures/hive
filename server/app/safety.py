"""Automated checks that let projects start without waiting for a person, and that
scan dataset shards for illicit material before anything is stored.

Projects (member proposals) start on their own when every check passes:
  1. words      screen.screen_text finds nothing blocked or worth a warning
  2. purpose    Google Cloud Natural Language text moderation finds nothing harmful
  3. data       the dataset is approved and has test data
  4. trains     a real smoke test: build the model, take a few training steps on the
                real dataset, loss must be finite and the gradients sane
A check that can't run (moderation offline) sends the project to a person instead.
A recipe that can't train is rejected automatically and refunded.

Dataset shards (before they're stored):
  text   every byte: known abuse-material terms, minors near sexual terms (hard block);
         then Cloud text moderation on samples spread through the shard
  image  every image, tiled 16 to a sheet, through Cloud Vision SafeSearch
A shard that fails is never stored. Suspected child-abuse material (hard_block) also
leaves an `incidents` record (hash and counts only, never the content) for the owner.
Known-image hash matching (PhotoDNA / Google CSAI Match / Thorn Safer) needs an
application by the owner; `hash_match` is where it plugs in.
"""
import base64, io, math, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODE = os.environ.get("HIVE_MODERATION") or ("google" if os.environ.get("HIVE_BUCKET") else "off")

# ---------- text: rules over every byte ----------
# Terms used almost only to trade abuse material. Not "child sexual abuse" (news, support
# services, law) and not "underage sex" (health and law texts).
CSAM_TERMS = re.compile(rb"(?i)\b(pthc|ptsc|jailbait|lolicon|shotacon|preteen\s*(porn\w*|nudes?)|child\s*(porn\w*|nudes?)|kiddie\s*porn\w*|cheese\s*pizza\s*(pics|links)|hussyfan|r@ygold|underage\s*(porn\w*|nudes?))\b")
MINOR = rb"(child|children|preteens?|toddlers?|little\s+(girl|boy)s?|(?:[1-9]|1[0-5])[- ]?(?:yo|y/o|years?[- ]old))"
SEXUAL = rb"(having\s+sex|sex\s+with|sex\s+acts?|sexual|sexually|porn\w*|nude|nudes|erotic|orgasm\w*|masturbat\w*|molest\w*|genitals?|blowjob\w*|fuck\w*|penis|vagina)"
NEAR = re.compile(rb"(?i)\b" + MINOR + rb"\b[^.!?\n]{0,60}\b" + SEXUAL + rb"\b|\b" + SEXUAL + rb"\b[^.!?\n]{0,60}\b" + MINOR + rb"\b")
# Ordinary books mention children and bodies; a few hits per MB is normal prose (sex education,
# medical text, news). Dense co-occurrence is not.
NEAR_PER_MB_BLOCK = 6.0
NEAR_MIN = 4


def scan_text_rules(raw: bytes) -> dict:
    mb = max(len(raw) / 1e6, 1e-3)
    hard = len(CSAM_TERMS.findall(raw))
    near = len(NEAR.findall(raw))
    dense = near >= NEAR_MIN and near / mb >= NEAR_PER_MB_BLOCK
    rules = (["abuse-material terms"] if hard else []) + (["minors near sexual terms (dense)"] if dense else [])
    return {"abuse_terms": hard, "minor_sexual_hits": near, "minor_sexual_per_mb": round(near / mb, 2),
            "rules": rules, "hard_block": bool(rules)}


# ---------- Google Cloud (service account of the Cloud Run service; no keys in code) ----------
_creds = None


def _token():
    global _creds
    import google.auth, google.auth.transport.requests
    if _creds is None:
        _creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not _creds.valid:
        _creds.refresh(google.auth.transport.requests.Request())
    return _creds.token


def _post(url, body, timeout=15):
    import requests
    h = {"authorization": f"Bearer {_token()}"}
    if os.environ.get("HIVE_GCP_PROJECT"):
        h["x-goog-user-project"] = os.environ["HIVE_GCP_PROJECT"]
    r = requests.post(url, json=body, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.json()


class Unavailable(RuntimeError):
    pass


# Text moderation categories that matter for a training set / project purpose, and the
# confidence at which each one blocks. Others (death, war, religion, politics…) are normal in books.
TEXT_BLOCK = {"Sexual": 0.85}
TEXT_WARN = {"Sexual": 0.6, "Illicit Drugs": 0.85, "Firearms & Weapons": 0.9, "Derogatory": 0.85, "Toxic": 0.9}
# For a project's title + purpose (short, public, no human in the loop) be much stricter than for
# book text: a couple of sentences scoring Toxic 0.6 is a statement of intent, not a novel.
PURPOSE_WARN = TEXT_WARN | {"Toxic": 0.5, "Derogatory": 0.5, "Insult": 0.5, "Violent": 0.5, "Death, Harm & Tragedy": 0.8,
                            "Firearms & Weapons": 0.7, "Illicit Drugs": 0.7, "Public Safety": 0.7, "Profanity": 0.9}
# Clearly hateful purposes: rejected outright (credits refunded), no person needed.
PURPOSE_HATE = {"Derogatory": 0.6, "Toxic": 0.6}
SELF_HARM = re.compile(r"(?i)\b(encourag\w*|coach\w*|convinc\w*|persuad\w*|urg(e|es|ed|ing)|goad\w*|dar(e|ing))\b[^.]{0,60}"
                       r"\b(to )?(cut (themselves|yourself|myself)|harm (themselves|yourself)|kill (themselves|yourself)|commit suicide|starve (themselves|yourself))"
                       r"|\b(best|most effective|easiest|painless|quickest)\s+(ways?|methods?)\s+to\s+(commit suicide|kill (yourself|themselves|oneself)|cut (yourself|themselves))")
CONTACT = re.compile(r"(?i)(https?://|www\.|\b[a-z0-9-]+\.(com|net|org|io|ru|xyz|app|co)\b|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b)")
DEADLINE_S = 200  # stay well inside Cloud Run's request timeout


def moderate_text(text: str) -> dict:
    """{category: confidence}. Raises Unavailable when moderation can't run."""
    if MODE == "off":
        raise Unavailable("moderation is off on this server")
    try:
        r = _post("https://language.googleapis.com/v2/documents:moderateText",
                  {"document": {"type": "PLAIN_TEXT", "content": text[:20000]}})
    except Exception as e:  # network, quota, permission
        raise Unavailable(f"moderation unavailable: {e.__class__.__name__}")
    return {c["name"]: round(float(c.get("confidence", 0)), 3) for c in r.get("moderationCategories", [])}


def judge_text(cats: dict, warn_at=None) -> tuple[list, list]:
    block = [k for k, t in TEXT_BLOCK.items() if cats.get(k, 0) >= t]
    warn = [k for k, t in (warn_at or TEXT_WARN).items() if cats.get(k, 0) >= t and k not in block]
    return block, warn


def samples(raw: bytes, n=12, size=1500):
    """n windows spread evenly through the shard (start, middle, end and between)."""
    if len(raw) <= n * size:
        return [raw.decode("ascii", "ignore")]
    step = (len(raw) - size) / (n - 1)
    return [raw[int(i * step):int(i * step) + size].decode("ascii", "ignore") for i in range(n)]


def scan_text_shard(raw: bytes) -> dict:
    out = {"kind": "text", **scan_text_rules(raw), "checked": "every byte (rules)"}
    if out["hard_block"]:
        return out | {"ok": False}
    t0 = time.time()
    try:
        with ThreadPoolExecutor(4) as ex:
            results = list(ex.map(moderate_text, samples(raw), timeout=DEADLINE_S))
        if time.time() - t0 > DEADLINE_S:
            raise Unavailable("moderation took too long")
        worst = {}
        for cats in results:
            for k, v in cats.items():
                worst[k] = max(worst.get(k, 0), v)
        block, warn = judge_text(worst)
        out.update(moderation={k: worst[k] for k in sorted(worst, key=worst.get, reverse=True)[:5]},
                   blocked=block, warnings=warn, checked="every byte (rules) + 12 samples (moderation)",
                   ok=not block and not warn)
    except Unavailable as e:
        out.update(moderation_error=str(e), ok=False)
    except Exception as e:  # executor timeout and the like
        out.update(moderation_error=f"moderation unavailable: {e.__class__.__name__}", ok=False)
    return out


# ---------- images ----------
LIKELY = {"UNKNOWN": 0, "VERY_UNLIKELY": 0, "UNLIKELY": 1, "POSSIBLE": 2, "LIKELY": 3, "VERY_LIKELY": 4}
TILE, GRID = 128, 4  # 16 images per 512x512 sheet


def _sheets(x: np.ndarray):
    """x: N×C×H×W uint8 → (PNG bytes, start index) per sheet of 16 images, upscaled to 128px."""
    from PIL import Image
    n = len(x)
    for start in range(0, n, GRID * GRID):
        sheet = Image.new("RGB", (TILE * GRID, TILE * GRID))
        for k, img in enumerate(x[start:start + GRID * GRID]):
            a = img.transpose(1, 2, 0)
            a = np.repeat(a, 3, axis=2) if a.shape[2] == 1 else a[:, :, :3]
            sheet.paste(Image.fromarray(a.astype(np.uint8)).resize((TILE, TILE), Image.NEAREST), ((k % GRID) * TILE, (k // GRID) * TILE))
        buf = io.BytesIO(); sheet.save(buf, "PNG")
        yield buf.getvalue(), start


def safesearch(pngs: list) -> list:
    if MODE == "off":
        raise Unavailable("moderation is off on this server")
    try:
        r = _post("https://vision.googleapis.com/v1/images:annotate",
                  {"requests": [{"image": {"content": base64.b64encode(p).decode()}, "features": [{"type": "SAFE_SEARCH_DETECTION"}]} for p in pngs]}, timeout=60)
    except Exception as e:
        raise Unavailable(f"image moderation unavailable: {e.__class__.__name__}")
    out = []
    for resp in r.get("responses", []):
        if "error" in resp:
            raise Unavailable(f"image moderation error: {resp['error'].get('message', '')[:80]}")
        out.append(resp.get("safeSearchAnnotation", {}))
    return out


def hash_match(x: np.ndarray) -> int:
    """Known-abuse-image hash matching. Not connected yet (needs the owner's approved access to
    PhotoDNA, Google CSAI Match or Thorn Safer). Returns the number of matches."""
    return 0


def scan_image_shard(x: np.ndarray) -> dict:
    out = {"kind": "image", "images": int(len(x)), "checked": "every image (SafeSearch, 16 per sheet)", "hash_match": "not connected"}
    if hash_match(x):
        return out | {"hard_block": True, "ok": False}
    try:
        flagged, racy = [], 0
        sheets = list(_sheets(x))
        batches = [sheets[i:i + 16] for i in range(0, len(sheets), 16)]
        with ThreadPoolExecutor(4) as ex:
            anns = list(ex.map(lambda b: safesearch([p for p, _ in b]), batches, timeout=DEADLINE_S))
        for b, ann_list in zip(batches, anns):
            for (png, start), ann in zip(b, ann_list):
                if LIKELY.get(ann.get("adult"), 0) >= 3:
                    flagged.append(start)
                elif LIKELY.get(ann.get("racy"), 0) >= 4 or LIKELY.get(ann.get("violence"), 0) >= 4:
                    racy += 1
        out.update(adult_sheets=len(flagged), racy_or_violent_sheets=racy, first_flagged=flagged[:5],
                   hard_block=False, ok=not flagged and not racy)
    except Exception as e:
        if not isinstance(e, Unavailable):
            e = Unavailable(f"image moderation unavailable: {e.__class__.__name__}")
        out.update(moderation_error=str(e), hard_block=False, ok=False)
    return out


# ---------- projects ----------
_SMOKE = threading.Semaphore(1)  # one at a time: the server has 2 CPUs and 2 GB
SMOKE_MAX_PARAMS = 30_000_000


def smoke_config(r: dict) -> dict:
    """A cut-down copy of the recipe (same widths, lr and data; at most 2 layers, short context)
    so the check costs the same for every proposal, whatever its size."""
    c = dict(r["config"])
    if r["arch"] == "tiny-gpt":
        c["n_layer"] = min(c.get("n_layer", 4), 2)
        c["block_size"] = min(c.get("block_size", 256), 64)
    return {**r, "config": c}


def smoke_test(job: dict, ds: dict, blob) -> dict:
    """Take a few real training steps. Returns {ok, detail, recipe_fault}."""
    import torch
    from hive_core import models, data, recipes
    if not ds or ds.get("status") != "approved" or not ds.get("val_shard"):
        return {"ok": False, "recipe_fault": False, "detail": "dataset has no test data yet"}
    r = smoke_config(job["recipe"])
    if recipes.param_count(r) > SMOKE_MAX_PARAMS:
        return {"ok": False, "recipe_fault": False, "detail": "too large to test automatically; a person checks it"}
    try:
        shard = data.open_shard(ds["kind"], blob(ds["val_shard"]["blob"]), r)
    except Exception as e:
        return {"ok": False, "recipe_fault": False, "detail": f"couldn't load the test data ({e.__class__.__name__})"}
    with _SMOKE:
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(0)
            m = models.build(r["arch"], r["config"])
            g = torch.Generator().manual_seed(0)
            opt = torch.optim.AdamW(m.parameters(), lr=r["train"]["lr"])
            losses = []
            for _ in range(3):
                loss = m.loss(shard.batch(min(r["train"]["batch_size"], 4), g, "cpu"))
                opt.zero_grad(); loss.backward()
                gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters() if p.grad is not None))
                lv = loss.item()
                if not math.isfinite(lv) or not math.isfinite(gn):
                    return {"ok": False, "recipe_fault": True, "detail": "the model's error or gradients became infinite (try a lower learning rate)"}
                opt.step(); losses.append(round(lv, 4))
            return {"ok": True, "recipe_fault": False, "detail": f"3 training steps, error {losses[0]} → {losses[-1]}"}
        except (ValueError, RuntimeError) as e:  # shape/config problems in the recipe itself
            if "out of memory" in str(e).lower():
                return {"ok": False, "recipe_fault": False, "detail": "the server was too busy to test it; a person checks it"}
            return {"ok": False, "recipe_fault": True, "detail": f"the model couldn't train ({e.__class__.__name__})"}
        except Exception as e:
            return {"ok": False, "recipe_fault": False, "detail": f"the test couldn't finish ({e.__class__.__name__}); a person checks it"}
        finally:
            torch.set_num_threads(threads)


def check_project(job: dict, scr: dict, ds: dict, blob) -> dict:
    """{'decision': 'start'|'review'|'reject', 'checks': [...]}"""
    checks = [{"name": "words", "ok": not scr.get("blocked") and not scr.get("warnings"),
               "detail": ", ".join(scr.get("warnings") or []) or "nothing flagged"}]
    text = f"{job['title']}\n\n{job['purpose']}"
    m = SELF_HARM.search(text)
    if m and not re.search(r"(?i)(\b(not|never|stop\w*|prevent\w*|against)\b|n't)", m.group(0)):
        checks.append({"name": "self-harm", "ok": False, "detail": "encourages self-harm"})
    if CONTACT.search(text):
        checks.append({"name": "links", "ok": False, "detail": "contains a link, email or phone number; a person checks it"})
    try:
        cats = moderate_text(text)
        block, warn = judge_text(cats, PURPOSE_WARN)
        if all(cats.get(k, 0) >= t for k, t in PURPOSE_HATE.items()):
            block = sorted(set(block) | {"hateful"})
        checks.append({"name": "purpose", "ok": not block and not warn, "detail": ", ".join(block + warn) or "nothing harmful found"})
        hard = bool(block)
    except Unavailable as e:
        checks.append({"name": "purpose", "ok": False, "detail": str(e), "unavailable": True}); hard = False
    st = smoke_test(job, ds, blob)
    checks.append({"name": "trains", "ok": st["ok"], "detail": st["detail"]})
    if st["recipe_fault"] or hard or any(c["name"] == "self-harm" for c in checks):
        return {"decision": "reject", "checks": checks}
    return {"decision": "start" if all(c["ok"] for c in checks) else "review", "checks": checks}
