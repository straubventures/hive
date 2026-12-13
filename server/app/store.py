"""Persistence. The service runs as a single instance, so state lives in memory
and every write goes through to the backend (Firestore in production, JSON files
locally). Nothing here ever stores an IP address, name, email or device id."""
import json, os, threading
from pathlib import Path

COLLECTIONS = ["workers", "ledger", "datasets", "jobs", "requests", "flags", "meta", "events", "idem", "refs", "leases", "incidents"]


class Store:
    def __init__(self, backend):
        self.b = backend
        self.lock = threading.RLock()
        self.data = {c: backend.load(c) for c in COLLECTIONS}
        self.readonly = False  # set when a newer copy of the server has taken over (during a deploy)

    def reload(self):
        """Re-read everything from the backend (after an older copy of the server has stopped writing)."""
        with self.lock:
            self.data = {c: self.b.load(c) for c in COLLECTIONS}

    def fresh(self, col, id):
        """Read one document straight from the backend, not the in-memory copy."""
        return self.b.get(col, id)

    def incr(self, col, id, fields: dict):
        """Add to counters atomically in the backend, so no copy of the server can overwrite them."""
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            doc = self.data[col].setdefault(id, {})
            for k, v in fields.items():
                doc[k] = doc.get(k, 0) + v
            self.b.incr(col, id, fields)

    def get(self, col, id, default=None):
        return self.data[col].get(id, default)

    def all(self, col):
        return list(self.data[col].values())

    def put(self, col, id, doc):
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            self.data[col][id] = doc
            self.b.save(col, id, doc)
        return doc

    def delete(self, col, id):
        if self.readonly:
            raise RuntimeError("this copy of the server has been replaced; not writing")
        with self.lock:
            self.data[col].pop(id, None)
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
