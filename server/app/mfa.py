"""Two-step sign-in for admins: admin token + a 6-digit code from an authenticator app
(TOTP, RFC 6238). A successful sign-in gives a session that lasts SESSION_S; admin API
calls need that session, not the bare token. Only hashes of tokens and sessions are kept."""
import base64, hashlib, hmac, io, secrets, struct, time

SESSION_S = 12 * 3600
MAX_FAILS, LOCK_S = 5, 15 * 60
STEP = 30


def new_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def code_at(secret: str, counter: int) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8))
    h = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = h[-1] & 0x0F
    return f"{(struct.unpack('>I', h[o:o + 4])[0] & 0x7FFFFFFF) % 1_000_000:06d}"


def check(secret: str, code: str, last_counter: int, now: float | None = None) -> int | None:
    """Returns the matched time step (accepting one step of clock drift), or None.
    A step at or before last_counter is refused, so a code can't be used twice."""
    code = "".join(ch for ch in str(code or "") if ch.isdigit())
    if len(code) != 6:
        return None
    t = int((now or time.time()) // STEP)
    for c in (t - 1, t, t + 1):
        if c > last_counter and hmac.compare_digest(code_at(secret, c), code):
            return c
    return None


def otpauth(secret: str, label: str) -> str:
    from urllib.parse import quote
    return f"otpauth://totp/Hive:{quote(label)}?secret={secret}&issuer=Hive&digits=6&period={STEP}"


def qr_svg(uri: str) -> str:
    import segno
    buf = io.BytesIO()
    segno.make(uri, error="m").save(buf, kind="svg", scale=5, border=2, dark="#000", light="#fff", xmldecl=False, svgns=True)
    return buf.getvalue().decode()
