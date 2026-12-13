// Shared browser code: anonymous hybrid post-quantum identity and request signing.
// Needs /vendor/mldsa65.js (noble post-quantum, bundled) loaded first.
const HiveID = (() => {
  const enc = new TextEncoder();
  const b64u = (buf) => btoa(Array.from(new Uint8Array(buf), c => String.fromCharCode(c)).join('')).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  const hex = (buf) => [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
  const sha256 = async (bytes) => hex(await crypto.subtle.digest('SHA-256', bytes));

  function idb() {
    return new Promise((res, rej) => {
      const r = indexedDB.open('hive', 1);
      r.onupgradeneeded = () => r.result.createObjectStore('kv');
      r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
    });
  }
  async function kv(key, val) {
    const db = await idb();
    return new Promise((res, rej) => {
      const tx = db.transaction('kv', val === undefined ? 'readonly' : 'readwrite');
      const st = tx.objectStore('kv');
      const r = val === undefined ? st.get(key) : st.put(val, key);
      r.onsuccess = () => res(val === undefined ? r.result : val); r.onerror = () => rej(r.error);
    });
  }

  // Hybrid post-quantum identity: ML-DSA-65 (FIPS 204) + Ed25519; both sign every request.
  // The Ed25519 key is non-extractable WebCrypto. Browsers can't yet hold ML-DSA keys
  // natively, so its 32-byte seed is kept in this site's IndexedDB, on this device only.
  let ident = null;
  const b64d = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - s.length % 4) % 4)), c => c.charCodeAt(0));
  async function identity() {
    if (ident) return ident;
    let k = await kv('identity2');
    if (!k) {
      let edKey, edPub;
      try { // preferred: non-extractable WebCrypto key
        const pair = await crypto.subtle.generateKey({ name: 'Ed25519' }, false, ['sign', 'verify']);
        edKey = pair.privateKey; edPub = new Uint8Array(await crypto.subtle.exportKey('raw', pair.publicKey));
      } catch (e) { // older browsers: audited pure-JS Ed25519 (noble-curves)
        edKey = crypto.getRandomValues(new Uint8Array(32)); edPub = HivePQ.ed25519.getPublicKey(edKey);
      }
      const pair = { privateKey: edKey };
      const seed = crypto.getRandomValues(new Uint8Array(32));
      const pqPub = HivePQ.ml_dsa65.keygen(seed).publicKey;
      const all = new Uint8Array(edPub.length + pqPub.length); all.set(edPub); all.set(pqPub, edPub.length);
      k = { ed: pair.privateKey, seed, bundle: 'hv1.' + b64u(all) };
      await kv('identity2', k);
    }
    k.pq = HivePQ.ml_dsa65.keygen(k.seed).secretKey;
    k.pub = b64u(await crypto.subtle.digest('SHA-256', enc.encode(k.bundle))); // member id
    k.fp = await fingerprint(k.pub);
    return (ident = k);
  }
  async function fingerprint(id) { const h = await sha256(enc.encode(id)); return `hx-${h.slice(0, 4)}-${h.slice(4, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}`; }
  function supported() { return !!(window.crypto && crypto.subtle && window.indexedDB && window.HivePQ); }
  async function hybridSign(k, bytes) {
    const ed = b64u(k.ed instanceof Uint8Array ? HivePQ.ed25519.sign(bytes, k.ed) : await crypto.subtle.sign({ name: 'Ed25519' }, k.ed, bytes));
    return ed + '.' + b64u(HivePQ.ml_dsa65.sign(bytes, k.pq));
  }
  // Signed POST. Network failures are retried with the SAME body (same idempotency
  // key / task id) and a fresh signature, so a retry can never apply twice.
  // patience: seconds to keep retrying server errors / no connection (honours Retry-After). Default ~7s.
  async function signedFetch(path, body, extraHeaders = {}, patience = 7) {
    const k = await identity();
    const isRaw = body instanceof Uint8Array;
    if (!isRaw) body = { idem: b64u(crypto.getRandomValues(new Uint8Array(16))), ...(body || {}) };
    const bytes = isRaw ? body : enc.encode(JSON.stringify(body));
    const hash = await sha256(bytes);
    const until = Date.now() + patience * 1000;
    let r;
    for (let attempt = 0; ; attempt++) {
      const ts = Math.floor(Date.now() / 1000);
      const sig = await hybridSign(k, enc.encode(`POST\n${path}\n${ts}\n${hash}`));
      let wait = Math.min(1000 * 2 ** attempt, 20000);
      try {
        r = await fetch(path, { method: 'POST', body: bytes, headers: {
          'Content-Type': isRaw ? 'application/octet-stream' : 'application/json',
          'X-Hive-Key': k.bundle, 'X-Hive-Ts': String(ts), 'X-Hive-Sig': sig, ...extraHeaders } });
        if (r.status < 500) break;
        const ra = +r.headers.get('Retry-After'); if (ra > 0) wait = Math.min(ra * 1000, 30000);
      } catch (e) { if (Date.now() + wait > until) throw e; }
      if (Date.now() + wait > until) break;
      await new Promise(res => setTimeout(res, wait));
    }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
    return j;
  }
  // The server signs the exact task text with both keys; we verify both, then parse.
  async function verifyServer(bundle, text, sig) {
    if (!bundle || !bundle.startsWith('hv1.')) return false;
    const pub = b64d(bundle.slice(4)), [sEd, sPq] = sig.split('.'), msg = enc.encode(text);
    let okEd;
    try {
      const key = await crypto.subtle.importKey('raw', pub.slice(0, 32), { name: 'Ed25519' }, false, ['verify']);
      okEd = await crypto.subtle.verify({ name: 'Ed25519' }, key, b64d(sEd), msg);
    } catch (e) { okEd = HivePQ.ed25519.verify(b64d(sEd), msg, pub.slice(0, 32)); }
    return okEd && HivePQ.ml_dsa65.verify(b64d(sPq), msg, pub.slice(32));
  }
  return { identity, signedFetch, verifyServer, sha256, kv, supported, fingerprint };
})();
