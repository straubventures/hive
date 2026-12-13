"""Persistence. The service runs as a single instance, so state lives in memory
and every write goes through to the backend (Firestore in production, JSON files
locally). Nothing here ever stores an IP address, name, email or device id.

Backends that can batch (`commit`, i.e. Firestore) are written behind: put/delete/incr
change memory at once and a writer thread sends the changes in batches (one RPC for up
to BATCH_MAX documents, each document once with its latest value). Before this every
write was one blocking Firestore RPC, mostly on the event loop and under the store lock,
which capped the whole server at roughly 1 / RPC time writes per second (tools/loadtest.py).
Changes reach the backend within about LINGER_S; flush() waits for them (fresh(),
reload() and shutdown call it)."""
import json, logging, os, threading, time
from pathlib import Path

log = logging.getLogger("hive.store")
LINGER_S = 0.2     # gather writes this long, so a busy document is written a few times a second, not on every change
BATCH_MAX = 400    # Firestore allows 500 writes per batch

COLLECTIONS = ["workers", "ledger", "datasets", "jobs", "requests", "flags", "meta", "events", "idem", "refs", "leases", "incidents"]


class Store:
    def __init__(self, backend, write_behind=None):
        self.b = backend
        self.lock = threading.RLock()
        self.data = {c: backend.load(c) for c in COLLECTIONS}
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
            self.data = {c: self.b.load(c) for c in COLLECTIONS}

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
