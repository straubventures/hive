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
    again: lines already chained are left alone. Returns how many lines were chained.
    Only the recent window of the ledger is in memory (store.WINDOWS); the head comes from the
    backend too, so it is right even if the newest line by seq is not among the newest by time."""
    global _head
    with store.lock:
        top = store.top("ledger", "seq")
        _head = {"seq": top["seq"], "hash": top["hash"]} if top and top.get("hash") else {"seq": -1, "hash": GENESIS}
        es = store.all("ledger")
        fixed = _repair(store, es)
        todo = sorted((e for e in es if not e.get("hash")), key=lambda e: (e.get("t", 0), e.get("id", "")))
        for e in todo:
            _link(store, dict(e))
        return len(todo) + fixed


def _repair(store, es) -> int:
    """Two copies of the server (old and new, during a deploy) both append from the same head
    until the old one notices it was replaced, so a seq can have two lines. Find the first seq in
    memory that is duplicated or doesn't link to the line before it, and re-link every line from
    there on, oldest first. Returns how many lines were re-linked."""
    global _head
    chained = sorted((e for e in es if isinstance(e.get("seq"), int) and e.get("hash")),
                     key=lambda e: (e["seq"], e.get("t", 0), e.get("id", "")))
    by_seq: dict = {}
    for e in chained:
        by_seq.setdefault(e["seq"], []).append(e)
    seqs = sorted(by_seq)
    brk = None
    for i, q in enumerate(seqs):
        prev = by_seq.get(q - 1)
        if len(by_seq[q]) > 1 or (prev and len(prev) == 1 and by_seq[q][0].get("prev_hash") != prev[0]["hash"]):
            brk = q
            break
    if brk is None:
        return 0
    before = by_seq.get(brk - 1)
    if before is None and brk != 0:
        return 0  # the line before the fork is outside memory; leave it for the verifier to report
    _head = {"seq": brk - 1, "hash": before[0]["hash"]} if before else {"seq": -1, "hash": GENESIS}
    redo = sorted((e for e in chained if e["seq"] >= brk), key=lambda e: (e.get("t", 0), e.get("id", "")))
    for e in redo:
        _link(store, dict(e))
    return len(redo)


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


def _floor(store, mem_desc):
    """Lowest seq L such that every line with seq >= L is in memory (memory sorted newest first)."""
    lo = _head["seq"] + 1
    for e in mem_desc:
        q = e.get("seq")
        if not isinstance(q, int) or q >= lo:
            continue
        if q != lo - 1:
            break
        lo = q
    return lo


def page(store, limit=100, cursor=None, order="desc", match=None, any_of=None):
    """(lines, next_cursor). desc: newest first, cursor = return lines with seq < cursor.
    asc: oldest first, cursor = return lines with seq > cursor.
    Memory holds the newest lines (seq >= floor); older ones are read from the store's backend
    on demand. `any_of` = ("who", [labels]) lets the backend narrow a member's lines."""
    limit = max(1, min(int(limit), 500))
    asc = order == "asc"
    big = float("inf")
    mem = sorted(store.all("ledger"), key=lambda e: (e.get("seq", big), e.get("id", "")), reverse=True)
    lo = _floor(store, mem)
    in_mem = [e for e in mem if not isinstance(e.get("seq"), int) or e["seq"] >= lo]
    ok = (lambda e: True) if match is None else match
    want = limit + 1  # one extra tells whether there is a next page
    if asc:
        older = []
        if lo > 0 and (cursor is None or cursor + 1 < lo):  # starts below the window: read the gap from the backend
            older = store.query("ledger", "seq", gt=cursor, lt=lo, asc=True, limit=want, match=match, any_of=any_of)
        es = older
        if len(es) < want:
            es += [e for e in reversed(in_mem) if ok(e) and (cursor is None or e.get("seq", big) > cursor)][:want - len(es)]
    else:
        es = [e for e in in_mem if ok(e) and (cursor is None or e.get("seq", big) < cursor)][:want]
        if len(es) < want and lo > 0:
            top = lo if cursor is None else min(lo, cursor)
            es += store.query("ledger", "seq", lt=top, asc=False, limit=want - len(es), match=match, any_of=any_of)
    out = es[:limit]
    nxt = out[-1].get("seq") if len(es) > limit and out else None
    return out, nxt
