"""Persistence. The service runs as a single instance, so state lives in memory
and every write goes through to the backend (Firestore in production, JSON files
locally). Nothing here ever stores an IP address, name, email or device id.

Backends that can batch (`commit`, i.e. Firestore) are written behind: put/delete/incr
change memory at once and a writer thread sends the changes in batches (one RPC for up
to BATCH_MAX documents, each document once with its latest value). Before this every
write was one blocking Firestore RPC, mostly on the event loop and under the store lock,
which capped the whole server at roughly 1 / RPC time writes per second (tools/loadtest.py).
Changes reach the backend within about LINGER_S; flush() waits for them (fresh(),
reload() and shutdown call it).

`ledger` and `events` only ever grow, so only a recent window of them stays in memory
(WINDOWS): the newest lines by `seq` / events from the last week, capped. Older documents
stay in the backend; `query()` pages them on demand (the public /api/ledger cursor walk) and
`exists()` answers "was this event ever recorded" with a Bloom filter of every id that is not
in memory, asking the backend only on a (rare) filter hit. Nothing that is still waiting to be
written is ever dropped from memory."""
import hashlib, json, logging, os, threading, time
from pathlib import Path

log = logging.getLogger("hive.store")
LINGER_S = 0.2     # gather writes this long, so a busy document is written a few times a second, not on every change
BATCH_MAX = 400    # Firestore allows 500 writes per batch

COLLECTIONS = ["workers", "ledger", "datasets", "jobs", "requests", "flags", "meta", "events", "idem", "refs", "leases",
               "incidents", "contrib"]
# collection -> (field the backend loads the newest by, field memory keeps the newest by, how many, max age in s or None)
WINDOWS = {"ledger": ("t", "seq", 10_000, None), "events": ("t", "t", 20_000, 7 * 86400)}
TRIM_SLACK = 1_000  # trim once a window is this far over its size, so sorting is rare


class Bloom:
    """Ids that are in the backend but not in memory. Layers of 1M ids at ~0.1% false hits each;
    a hit costs one backend read, a miss is certain."""
    CAP, BITS, K = 1_000_000, 1_000_000 * 15, 10

    def __init__(self):
        self.layers, self.n = [], 0

    def _idx(self, key: str):
        d = hashlib.blake2b(key.encode(), digest_size=16).digest()
        a, b = int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1
        return [(a + i * b) % self.BITS for i in range(self.K)]

    def add(self, key: str):
        if not self.layers or self.n >= self.CAP:
            self.layers.append(bytearray(self.BITS // 8 + 1)); self.n = 0
        bits = self.layers[-1]
        for i in self._idx(key):
            bits[i >> 3] |= 1 << (i & 7)
        self.n += 1

    def __contains__(self, key: str):
        if not self.layers:
            return False
        idx = self._idx(key)
        return any(all(bits[i >> 3] >> (i & 7) & 1 for i in idx) for bits in self.layers)


class Store:
    def __init__(self, backend, write_behind=None):
        self.b = backend
        self.lock = threading.RLock()
        self._trim_at: dict = {}
        self._inflight: set = set()  # (col, id) the writer has taken from _pending and is writing now
        self.cold = {c: Bloom() for c in WINDOWS}  # ids of windowed docs that live only in the backend
        self.data = {c: self._load(c) for c in COLLECTIONS}
        self.readonly = False  # set when a newer copy of the server has taken over (during a deploy)
        self.write_behind = hasattr(backend, "commit") if write_behind is None else write_behind
        # (col, id) -> "set" (write the in-memory document, or delete it if gone) or {field: amount} (atomic increments)
        self._pending: dict = {}
        self._cv = threading.Condition()
        self._busy = False
        self._urgent = False
        self._writer = None
        self._attempts: dict = {}    # (col, id) -> failed tries while other writes went through
        self._first_fail: dict = {}  # (col, id) -> when it first failed
        self._last_ok = 0.0

    def reload(self):
        """Re-read everything from the backend (after an older copy of the server has stopped writing)."""
        self.flush()
        with self.lock:
            # Again under the lock: a put that slipped in after the first flush is still queued, and
            # once memory is swapped the writer would send the backend's older copy (or a delete).
            # The writer thread never takes self.lock, so this can't deadlock.
            self.flush()
            for c in WINDOWS:  # what memory held may fall outside the new window: remember it
                for k in self.data.get(c, {}):
                    self.cold[c].add(k)
            self.data = {c: self._load(c) for c in COLLECTIONS}

    # ---------- windowed collections (ledger, events) ----------
    def _load(self, col):
        if col not in WINDOWS:
            return self.b.load(col)
        load_by, _, keep, max_age = WINDOWS[col]
        if hasattr(self.b, "latest"):
            # newest by time, so recent lines not chained yet (no seq) are included for backfill
            docs = self.b.latest(col, load_by, keep)
            if col == "events":  # exists() must know every event id ever written (ids only, no bodies)
                for k in self.b.ids(col):
                    if k not in docs:
                        self.cold[col].add(k)
        else:
            docs = self.b.load(col)
        cut = self._overflow(col, docs, keep, max_age)
        for k in cut:
            docs.pop(k, None)
            self.cold[col].add(k)
        return docs

    @staticmethod
    def _overflow(col, docs, keep, max_age, skip=()):
        """Ids to drop from memory: the oldest beyond `keep` and anything older than max_age."""
        _, by, _, _ = WINDOWS[col]
        big = float("inf")
        order = sorted((d.get(by, big) if isinstance(d.get(by), (int, float)) else big, k) for k, d in docs.items())
        cut = [k for _, k in order[:max(0, len(order) - keep)]]
        if max_age:
            old = time.time() - max_age
            cut += [k for v, k in order[len(cut):] if v < old]
        return [k for k in cut if k not in skip]

    def trim(self, col, force=False):
        """Drop the oldest documents of a windowed collection from memory (never from the backend,
        never one still waiting to be written). Runs from put() when the window overflows and
        from the server's periodic tick (for the age limit)."""
        _, _, keep, max_age = WINDOWS[col]
        with self.lock:
            docs = self.data[col]
            if not force and len(docs) <= keep + TRIM_SLACK:
                return 0
            with self._cv:
                pend = {k[1] for k in list(self._pending) + list(self._inflight) if k[0] == col}
            cut = self._overflow(col, docs, keep, max_age, pend)
            for k in cut:
                docs.pop(k, None)
                self.cold[col].add(k)
            # if queued writes kept it over, wait for another TRIM_SLACK docs before sorting again
            self._trim_at[col] = max(keep, len(docs)) + TRIM_SLACK
            return len(cut)

    def exists(self, col, id) -> bool:
        """Was this document ever written? Memory first; for windowed collections, documents that
        left the window are found through the Bloom filter plus one backend read on a hit."""
        if id in self.data[col]:
            return True
        if col in self.cold and id in self.cold[col]:
            return self.b.get(col, id) is not None
        return False

    def top(self, col, field):
        """The document with the highest numeric `field`, in memory or in the backend."""
        with self.lock:
            mem = max((d for d in self.data[col].values() if isinstance(d.get(field), (int, float))),
                      key=lambda d: d[field], default=None)
        if col in WINDOWS:
            self.flush()
            if hasattr(self.b, "latest"):
                got = list(self.b.latest(col, field, 1).values())
            else:
                got = _filter_sort(self.b.load(col).values(), field, None, None, False, 1, None)
            if got and isinstance(got[0].get(field), (int, float)) and (mem is None or got[0][field] > mem[field]):
                return got[0]
        return mem

    def query(self, col, field, gt=None, lt=None, asc=True, limit=100, match=None, any_of=None):
        """Documents from the BACKEND with gt < doc[field] < lt, ordered by field, at most `limit`
        that pass `match`. `any_of=(field, values)` narrows the backend query when it can (it must
        be implied by `match`). Used to page what is no longer in memory (those documents were
        written long ago, so this does not wait for queued writes)."""
        if hasattr(self.b, "query"):
            return self.b.query(col, field, gt, lt, asc, limit, match, any_of)
        return _filter_sort(self.b.load(col).values(), field, gt, lt, asc, limit, match)

    def fresh(self, col, id):
        """Read one document straight from the backend, not the in-memory copy."""
        self.flush()
        return self.b.get(col, id)

    def incr(self, col, id, fields: dict):
        """Add to counters atomically in the backend, so no copy of the server can overwrite them."""
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            doc = self.data[col].setdefault(id, {})
            for k, v in fields.items():
                doc[k] = doc.get(k, 0) + v
            if not self.write_behind:
                self.b.incr(col, id, fields)
                return
            with self._cv:
                p = self._pending.get((col, id))
                if p == "set":
                    pass  # the pending full write already carries the new value from memory
                elif p is None:
                    self._pending[(col, id)] = dict(fields)
                else:
                    for k, v in fields.items():
                        p[k] = p.get(k, 0) + v
                self._wake()

    # ---------- write-behind ----------
    def _queue_set(self, col, id):
        with self._cv:
            self._pending[(col, id)] = "set"  # replaces pending increments too: memory already includes them
            self._wake()

    def _wake(self):
        if self._writer is None:
            self._writer = threading.Thread(target=self._write_loop, name="store-writer", daemon=True)
            self._writer.start()
        self._cv.notify_all()

    def flush(self, timeout=30.0) -> bool:
        """Wait until every change made so far is in the backend. False on timeout."""
        if not self.write_behind:
            return True
        end = time.time() + timeout
        with self._cv:
            self._urgent = True
            self._cv.notify_all()
            while self._pending or self._busy:
                left = end - time.time()
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.5))
        return True

    def pending(self) -> int:
        return len(self._pending)

    def _retry(self, batch, ops, err):
        """A batch failed. Write its documents one by one, so one bad document (say, over
        Firestore's 1 MiB limit) can't hold up the rest. While the backend is down nothing is
        dropped: everything is kept and retried. A document that keeps failing while other
        writes go through is dropped after a few tries with a loud log line (the old
        synchronous write would have raised in that one request instead)."""
        print("store write failed, retrying one by one:", type(err).__name__, str(err)[:200])
        now = time.time()
        failed = []
        if len(ops) == len(batch) and len(ops) > 1:
            for item, op in zip(batch, ops):
                try:
                    self.b.commit([op])
                    self._ok([item[0]])
                except Exception as e:
                    failed.append((item, e))
        else:
            failed = [(item, err) for item in batch]
        with self._cv:
            for (k, p), e in failed:
                first = self._first_fail.setdefault(k, now)
                if self._last_ok > first:  # other writes succeed, this one doesn't: count it
                    self._attempts[k] = self._attempts.get(k, 0) + 1
                    if self._attempts[k] >= 5:
                        self._ok([k])
                        log.error("store: giving up writing %s/%s: %s", k[0], k[1], e)
                        print(f"store: GIVING UP writing {k[0]}/{k[1]}: {type(e).__name__} {str(e)[:200]}")
                        continue
                cur = self._pending.get(k)  # newer changes to the same document win
                if cur is None:
                    self._pending[k] = p
                elif cur != "set" and p == "set":
                    self._pending[k] = "set"
                elif cur != "set" and p != "set":
                    for f, v in p.items():
                        cur[f] = cur.get(f, 0) + v
        if len(failed) == len(batch):
            time.sleep(1.0)

    def _ok(self, keys):
        self._last_ok = time.time()
        for k in keys:
            self._attempts.pop(k, None)
            self._first_fail.pop(k, None)

    @staticmethod
    def _snapshot(doc):
        # Documents are plain JSON (the local backend stores them as JSON). The C encoder holds the
        # GIL for the whole dump, so this is a consistent copy even while request threads mutate docs.
        return json.loads(json.dumps(doc))

    def _write_loop(self):
        while True:
            with self._cv:
                while not self._pending:
                    self._cv.wait()
                end = time.time() + LINGER_S
                while not self._urgent and time.time() < end:
                    self._cv.wait(max(0.0, end - time.time()))
                keys = list(self._pending)[:BATCH_MAX]
                batch = [(k, self._pending.pop(k)) for k in keys]
                self._inflight = set(keys)  # trim() must not drop these from memory before they are read
                self._busy = True
                if not self._pending:
                    self._urgent = False
            try:
                ops, keep = [], []
                for (col, id), p in batch:
                    if p == "set":
                        doc = self.data[col].get(id)
                        try:
                            ops.append(("delete", col, id, None) if doc is None else ("put", col, id, self._snapshot(doc)))
                        except (TypeError, ValueError) as e:  # not plain JSON: can never be written
                            log.error("store: can't write %s/%s: %s", col, id, e)
                            continue
                    else:
                        ops.append(("incr", col, id, p))
                    keep.append(((col, id), p))
                batch = keep
                if ops:
                    self.b.commit(ops)
                    if self._first_fail:
                        self._ok([k for k, _ in batch])
                    else:
                        self._last_ok = time.time()
            except Exception as e:
                self._retry(batch, ops, e)
            finally:
                with self._cv:
                    self._inflight = set()
                    self._busy = False
                    self._cv.notify_all()

    def get(self, col, id, default=None):
        return self.data[col].get(id, default)

    def all(self, col):
        return list(self.data[col].values())

    def put(self, col, id, doc):
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            self.data[col][id] = doc
            if self.write_behind:
                self._queue_set(col, id)
            else:
                self.b.save(col, id, doc)
            if col in WINDOWS and len(self.data[col]) > self._trim_at.get(col, WINDOWS[col][2] + TRIM_SLACK):
                self.trim(col)
        return doc

    def delete(self, col, id):
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            self.data[col].pop(id, None)
            if self.write_behind:
                self._queue_set(col, id)
            else:
                self.b.delete(col, id)


def _filter_sort(docs, field, gt, lt, asc, limit, match):
    out = [d for d in docs if isinstance(d.get(field), (int, float)) and (gt is None or d[field] > gt)
           and (lt is None or d[field] < lt) and (match is None or match(d))]
    out.sort(key=lambda d: (d[field], d.get("id", "")), reverse=not asc)
    return out[:limit]


class LocalBackend:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, col):
        return self.root / f"{col}.json"

    def load(self, col):
        p = self._p(col)
        return json.loads(p.read_text()) if p.exists() else {}

    def _write(self, col, d):
        tmp = self._p(col).with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(self._p(col))

    def save(self, col, id, doc):
        d = self.load(col); d[id] = doc; self._write(col, d)

    def delete(self, col, id):
        d = self.load(col); d.pop(id, None); self._write(col, d)

    def get(self, col, id):
        return self.load(col).get(id)

    def incr(self, col, id, fields):
        d = self.load(col); doc = d.setdefault(id, {})
        for k, v in fields.items():
            doc[k] = doc.get(k, 0) + v
        self._write(col, d)


class FirestoreBackend:
    def __init__(self, project=None):
        from google.cloud import firestore
        self.db = firestore.Client(project=project)

    def load(self, col):
        return {d.id: d.to_dict() for d in self.db.collection(f"hive_{col}").stream()}

    def save(self, col, id, doc):
        self.db.collection(f"hive_{col}").document(id).set(doc)

    def delete(self, col, id):
        self.db.collection(f"hive_{col}").document(id).delete()

    def get(self, col, id):
        d = self.db.collection(f"hive_{col}").document(id).get()
        return d.to_dict() if d.exists else None

    def incr(self, col, id, fields):
        from google.cloud import firestore
        self.db.collection(f"hive_{col}").document(id).set({k: firestore.Increment(v) for k, v in fields.items()}, merge=True)

    def latest(self, col, field, n):
        """The n documents with the highest `field` (single-field index, automatic in Firestore)."""
        from google.cloud import firestore
        q = self.db.collection(f"hive_{col}").order_by(field, direction=firestore.Query.DESCENDING).limit(n)
        return {d.id: d.to_dict() for d in q.stream()}

    def ids(self, col):
        for d in self.db.collection(f"hive_{col}").select(["t"]).stream():
            yield d.id

    def query(self, col, field, gt, lt, asc, limit, match, any_of):
        from google.cloud import firestore
        from google.cloud.firestore_v1.base_query import FieldFilter
        direction = firestore.Query.ASCENDING if asc else firestore.Query.DESCENDING

        def base():
            q = self.db.collection(f"hive_{col}")
            if gt is not None:
                q = q.where(filter=FieldFilter(field, ">", gt))
            if lt is not None:
                q = q.where(filter=FieldFilter(field, "<", lt))
            return q
        if any_of:  # needs a composite index (who asc, seq) on hive_ledger; without one, a bounded scan
            try:
                q = base().where(filter=FieldFilter(any_of[0], "in", list(any_of[1]))).order_by(field, direction=direction)
                return [d for d in (x.to_dict() for x in q.limit(limit).stream()) if match is None or match(d)][:limit]
            except Exception as e:
                log.warning("ledger query without index, scanning: %s", e)
        out, last, scanned = [], None, 0
        while len(out) < limit and scanned < 10_000:  # bounded: create the index (HANDOFF.md)
            q = base().order_by(field, direction=direction)
            if last is not None:
                q = q.start_after({field: last})
            docs = [x.to_dict() for x in q.limit(1000).stream()]
            if not docs:
                break
            scanned += len(docs)
            last = docs[-1][field]
            out += [d for d in docs if match is None or match(d)]
        return out[:limit]

    def commit(self, ops):
        """Write many documents in one RPC (WriteBatch, at most 500 operations)."""
        from google.cloud import firestore
        b = self.db.batch()
        for op, col, id, val in ops:
            ref = self.db.collection(f"hive_{col}").document(id)
            if op == "put":
                b.set(ref, val)
            elif op == "delete":
                b.delete(ref)
            else:
                b.set(ref, {k: firestore.Increment(v) for k, v in val.items()}, merge=True)
        b.commit()


class LocalBlobs:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, name, data: bytes):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, name) -> bytes | None:
        p = self.root / name
        return p.read_bytes() if p.exists() else None

    def list(self, prefix) -> list:
        d = self.root / prefix
        return [f"{prefix}/{n}" for n in os.listdir(d)] if d.is_dir() else []

    def delete(self, name):
        (self.root / name).unlink(missing_ok=True)


class GCSBlobs:
    def __init__(self, bucket):
        from google.cloud import storage
        self.bucket = storage.Client().bucket(bucket)

    def put(self, name, data: bytes):
        self.bucket.blob(name).upload_from_string(data, content_type="application/octet-stream")

    def get(self, name):
        b = self.bucket.blob(name)
        try:
            return b.download_as_bytes()
        except Exception:
            return None

    def list(self, prefix) -> list:
        return [b.name for b in self.bucket.list_blobs(prefix=prefix.rstrip("/") + "/")]

    def signed_url(self, name, ttl=900) -> str:
        """Short-lived V4 GET URL for one object, so workers download straight from GCS.
        On Cloud Run there is no key file: signing goes through IAM signBlob, which needs the
        service account to hold roles/iam.serviceAccountTokenCreator on itself. Raises on failure."""
        import datetime, google.auth
        from google.auth.transport.requests import Request as AuthRequest
        if getattr(self, "_creds", None) is None:
            self._creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds = self._creds
        if not creds.valid:
            creds.refresh(AuthRequest())
        email = getattr(creds, "service_account_email", None)
        kw = {"service_account_email": email, "access_token": creds.token} if email and email != "default" else {}
        return self.bucket.blob(name).generate_signed_url(
            version="v4", expiration=datetime.timedelta(seconds=ttl), method="GET", **kw)

    def delete(self, name):
        try:
            self.bucket.blob(name).delete()
        except Exception:  # already gone
            pass


def from_env():
    if os.environ.get("HIVE_BUCKET"):
        return Store(FirestoreBackend()), GCSBlobs(os.environ["HIVE_BUCKET"])
    root = Path(os.environ.get("HIVE_DATA", Path(__file__).resolve().parents[1] / ".data"))
    return Store(LocalBackend(root / "db")), LocalBlobs(root / "blobs")
