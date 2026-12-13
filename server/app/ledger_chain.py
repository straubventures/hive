"""Hash chain over the public ledger.

Every line carries `seq`, `prev_hash` and `hash` = SHA-256 of the line's canonical JSON
(every field except `hash`, keys sorted, no spaces). The first line's prev_hash is 64 zeros.
The server signs the newest (seq, hash) at /api/ledger/head, so anyone can walk the chain
(tools/verify_ledger.py) and know no line was changed, dropped or reordered afterwards.
No new identifying fields: lines still hold only id, time, fingerprint, amount, reason, ref."""
import hashlib, json

GENESIS = "0" * 64
_head = {"seq": -1, "hash": GENESIS}


def canonical(e: dict) -> bytes:
    return json.dumps({k: v for k, v in e.items() if k != "hash"}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()


def entry_hash(e: dict) -> str:
    return hashlib.sha256(canonical(e)).hexdigest()


def head_message(seq: int, h: str) -> bytes:
    return f"hive-ledger-head:v1:{int(seq)}:{h}".encode()


def head() -> dict:
    return dict(_head)


def backfill(store) -> int:
    """Chain every line that has no hash yet, after the current head (oldest first). Safe to run
    again: lines already chained are left alone. Returns how many lines were chained."""
    global _head
    with store.lock:
        es = store.all("ledger")
        chained = [e for e in es if e.get("hash") and isinstance(e.get("seq"), int)]
        top = max(chained, key=lambda e: e["seq"], default=None)
        _head = {"seq": top["seq"], "hash": top["hash"]} if top else {"seq": -1, "hash": GENESIS}
        todo = sorted((e for e in es if not e.get("hash")), key=lambda e: (e.get("t", 0), e.get("id", "")))
        for e in todo:
            _link(store, dict(e))
        return len(todo)


def _link(store, e):
    global _head
    e["seq"], e["prev_hash"] = _head["seq"] + 1, _head["hash"]
    e.pop("hash", None)
    e["hash"] = entry_hash(e)
    store.put("ledger", e["id"], e)
    _head = {"seq": e["seq"], "hash": e["hash"]}
    return e


def append(store, e: dict) -> dict:
    with store.lock:
        return _link(store, e)


def page(store, limit=100, cursor=None, order="desc", match=None):
    """(lines, next_cursor). desc: newest first, cursor = return lines with seq < cursor.
    asc: oldest first, cursor = return lines with seq > cursor."""
    limit = max(1, min(int(limit), 500))
    asc = order == "asc"
    es = [e for e in store.all("ledger") if match is None or match(e)]
    big = float("inf")
    es.sort(key=lambda e: (e.get("seq", big), e.get("id", "")), reverse=not asc)
    if cursor is not None:
        es = [e for e in es if (e.get("seq", big) > cursor if asc else e.get("seq", big) < cursor)]
    out = es[:limit]
    nxt = out[-1].get("seq") if len(es) > limit and out else None
    return out, nxt
