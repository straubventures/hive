"""Hybrid post-quantum identities.

Every identity is a PAIR of signing keys made on the device:
  * ML-DSA-65 (NIST FIPS 204, post-quantum)
  * Ed25519   (classical, battle-tested)
Every signature contains both, and BOTH must verify. An attacker would have to
break the post-quantum scheme AND the classical one. The member id is a hash of
the two public keys; nothing else identifies anyone."""
import base64, collections, hashlib, os, threading, time
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey, MLDSA65PublicKey
from cryptography.hazmat.primitives import serialization as ser
from cryptography.exceptions import InvalidSignature

ED_PUB, PQ_PUB = 32, 1952
PREFIX = "hv1."


def b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Identity:
    """64 secret bytes: 32-byte Ed25519 key + 32-byte ML-DSA-65 seed."""

    def __init__(self, raw: bytes):
        if len(raw) != 64:
            raise ValueError("identity key must be 64 bytes")
        self.raw = raw
        self.ed = Ed25519PrivateKey.from_private_bytes(raw[:32])
        self.pq = MLDSA65PrivateKey.from_seed_bytes(raw[32:])
        self.bundle = PREFIX + b64e(self.ed.public_key().public_bytes_raw() + self.pq.public_key().public_bytes_raw())
        self.id = key_id(self.bundle)

    @classmethod
    def generate(cls):
        return cls(os.urandom(64))

    def sign(self, msg: bytes) -> str:
        return b64e(self.ed.sign(msg)) + "." + b64e(self.pq.sign(msg))


def key_id(bundle: str) -> str:
    """Member id: SHA-256 of the public key bundle."""
    return b64e(hashlib.sha256(bundle.encode()).digest())


def verify(bundle: str, msg: bytes, sig: str) -> bool:
    try:
        if not bundle.startswith(PREFIX):
            return False
        pub = b64d(bundle[len(PREFIX):])
        if len(pub) != ED_PUB + PQ_PUB:
            return False
        s_ed, s_pq = sig.split(".")
        Ed25519PublicKey.from_public_bytes(pub[:ED_PUB]).verify(b64d(s_ed), msg)
        MLDSA65PublicKey.from_public_bytes(pub[ED_PUB:]).verify(b64d(s_pq), msg)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


_vcache: "collections.OrderedDict[bytes, bool]" = collections.OrderedDict()
_vlock = threading.Lock()
VCACHE_MAX = 2048


def verify_cached(bundle: str, msg: bytes, sig: str) -> bool:
    """verify(), remembering the last few thousand results. The answer depends only on the
    three inputs, so a repeat is answered from memory (keyed by a hash, so the cache stays
    small: ~2k entries of 32 bytes). Request auth rejects replays before verifying, so hits
    there are rare; it helps callers that check the same signed blob again."""
    k = hashlib.sha256(b"%d:%s\0%d:%s\0%s" % (len(bundle), bundle.encode(), len(msg), msg, sig.encode())).digest()
    with _vlock:
        hit = _vcache.get(k)
        if hit is not None:
            _vcache.move_to_end(k)
            return hit
    ok = verify(bundle, msg, sig)
    with _vlock:
        _vcache[k] = ok
        while len(_vcache) > VCACHE_MAX:
            _vcache.popitem(last=False)
    return ok


# ---- request auth: proves you hold the keys, reveals nothing else ----

def auth_message(method: str, path: str, ts: int, body: bytes) -> bytes:
    return f"{method.upper()}\n{path}\n{ts}\n{sha256(body)}".encode()


def auth_headers(ident: Identity, method: str, path: str, body: bytes = b"") -> dict:
    ts = int(time.time())
    return {"X-Hive-Key": ident.bundle, "X-Hive-Ts": str(ts),
            "X-Hive-Sig": ident.sign(auth_message(method, path, ts, body))}


def fingerprint(member_id: str) -> str:
    """Short, friendly label for an anonymous member (64 bits), e.g. 'hx-3f9a-c21b-07de-91aa'."""
    h = sha256(member_id.encode())
    return f"hx-{h[:4]}-{h[4:8]}-{h[8:12]}-{h[12:16]}"


def fingerprint_legacy(member_id: str) -> str:
    """The old 32-bit label ('hx-3f9a-c21b'), still found in older ledger lines and records."""
    return fingerprint(member_id)[:12]


def same_fp(a, b) -> bool:
    """True if two labels name the same member. An old 32-bit label matches the 64-bit label it
    is the start of, so old links and records keep working."""
    if not a or not b:
        return False
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) == 12 and len(long_) == 22 and long_.startswith(short + "-")
