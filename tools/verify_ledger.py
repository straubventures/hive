#!/usr/bin/env python3
"""Check the Hive ledger yourself: walks every line from the first, recomputes each hash,
checks each line points at the one before, and checks the server's signature on the head.

    python tools/verify_ledger.py https://thehivenet.web.app [--key hv1....]

--key pins the server's public key (from /api/server-key, or a copy you saved earlier);
without it the key the server sends is used and its SHA-256 is printed so you can compare.
Needs the repo's core package (hive_core) for signature checks: run from a Hive checkout."""
import hashlib, json, sys, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
GENESIS = "0" * 64


def canonical(e):
    return json.dumps({k: v for k, v in e.items() if k != "hash"}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()


def get(url, fetch=None):
    if fetch:
        return fetch(url)
    req = urllib.request.Request(url, headers={"User-Agent": "hive-verify-ledger"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read()), dict(r.headers)


def verify(base, key=None, fetch=None, out=print):
    """Returns (ok, message). `fetch(url) -> (json, headers)` lets tests pass a client."""
    from hive_core import signing
    base = base.rstrip("/")
    head, _ = get(base + "/api/ledger/head", fetch)
    bundle = key or head["server_key"]
    if key and head.get("server_key") != key:
        return False, "the server is using a different key than the one you pinned"
    msg = f"hive-ledger-head:v1:{int(head['seq'])}:{head['hash']}".encode()
    if not signing.verify(bundle, msg, head["sig"]):
        return False, "the head's signature does not verify"
    prev, seq, cursor = GENESIS, -1, -1
    while seq < head["seq"]:
        q = urllib.parse.urlencode({"order": "asc", "limit": 500, "cursor": cursor})
        page, hdrs = get(f"{base}/api/ledger?{q}", fetch)
        if not page:
            break
        for e in page:
            if e.get("seq") is None or e["seq"] > head["seq"]:
                continue
            if e["seq"] != seq + 1:
                return False, f"line {seq + 1} is missing (got {e['seq']})"
            if e.get("prev_hash") != prev:
                return False, f"line {e['seq']} does not point at the line before it"
            if hashlib.sha256(canonical(e)).hexdigest() != e.get("hash"):
                return False, f"line {e['seq']} was changed after it was written"
            prev, seq = e["hash"], e["seq"]
        cursor = page[-1]["seq"]
        nxt = {k.lower(): v for k, v in hdrs.items()}.get("x-next-cursor")
        if nxt is None:
            break
    if seq != head["seq"] or prev != head["hash"]:
        return False, f"the chain ends at line {seq}, but the signed head is line {head['seq']}"
    out(f"server key sha256: {hashlib.sha256(bundle.encode()).hexdigest()}")
    return True, f"ok: {seq + 1} lines, head {prev}"


def main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__); return 2
    key = argv[argv.index("--key") + 1] if "--key" in argv else None
    ok, msg = verify(argv[0], key)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
