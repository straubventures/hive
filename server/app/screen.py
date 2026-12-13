"""Automated first-pass word screening. Strong terms block a proposal outright; softer
terms send it to a person. Projects that pass this and the checks in safety.py start
on their own; datasets are scanned by safety.py and still approved by an admin."""
import re

BLOCK = ["porn", "xxx", "nsfw", "hentai", "onlyfans", "rule34", "erotic", "fetish", "nude", "nudity",
         "camgirl", "sex video", "adult content", "lewd", "milf", "malware", "ransomware", "keylogger",
         "phishing", "deepfake", "doxx", "bioweapon", "nerve agent", "password dump", "scraped profiles",
         "credit card numbers", "social security numbers"]
WARN = ["sex", "naked", "explicit", "escort", "surveil", "stalk", "facial recognition", "face recognition",
        "weapon", "explosive", "leaked", "personal data", "private messages", "medical records", "faces"]
# Unambiguous terms only (e.g. not "xxx", which is also a Roman numeral).
SHARD_TERMS = re.compile(rb"(?i)\b(porn\w*|nsfw|hentai|onlyfans|rule34|camgirl\w*|sex video\w*|xxx porn)\b")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(rb"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
SSN = re.compile(rb"\b\d{3}-\d{2}-\d{4}\b")


def screen_text(*fields: str) -> dict:
    t = " ".join(f or "" for f in fields).lower()
    return {"blocked": [w for w in BLOCK if w in t], "warnings": [w for w in WARN if w in t]}


def screen_shard(raw: bytes) -> dict:
    """Density of strongly explicit terms and personal data in a text shard."""
    mb = max(len(raw) / 1e6, 1e-3)
    explicit = len(SHARD_TERMS.findall(raw))
    pii = len(EMAIL.findall(raw)) + len(PHONE.findall(raw)) + len(SSN.findall(raw))
    return {"explicit_per_mb": round(explicit / mb, 2), "pii_per_mb": round(pii / mb, 2),
            "ok": explicit / mb < 2 and pii / mb < 20}
