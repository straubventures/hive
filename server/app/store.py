"""Persistence. The service runs as a single instance, so state lives in memory
and every write goes through to the backend (Firestore in production, JSON files
locally). Nothing here ever stores an IP address, name, email or device id."""
import json, os, threading
from pathlib import Path

COLLECTIONS = ["workers", "ledger", "datasets", "jobs", "requests", "flags", "meta", "events", "idem", "refs", "leases"]


class Store:
    def __init__(self, backend):
        self.b = backend
        self.lock = threading.RLock()
        self.data = {c: backend.load(c) for c in COLLECTIONS}

    def get(self, col, id, default=None):
        return self.data[col].get(id, default)

    def all(self, col):
        return list(self.data[col].values())

    def put(self, col, id, doc):
        with self.lock:
            self.data[col][id] = doc
            self.b.save(col, id, doc)
        return doc

    def delete(self, col, id):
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


def from_env():
    if os.environ.get("HIVE_BUCKET"):
        return Store(FirestoreBackend()), GCSBlobs(os.environ["HIVE_BUCKET"])
    root = Path(os.environ.get("HIVE_DATA", Path(__file__).resolve().parents[1] / ".data"))
    return Store(LocalBackend(root / "db")), LocalBlobs(root / "blobs")
