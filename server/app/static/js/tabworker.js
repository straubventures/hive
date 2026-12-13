// Hive tab worker: trains one task inside a Web Worker using TensorFlow.js.
// It receives already-verified weights + data from the page, and returns only
// the weight change. It has no network access to anything but this site's own
// TensorFlow.js files, and it builds only the two audited Hive architectures.
// WebGPU is loaded only when it is actually tried (never on phones), so start-up stays light.
importScripts('/vendor/tf.min.js', '/js/hive-nets.js');

let backend = null, initing = null, warming = null, verified = true;
let intensity = 0.6, paused = false, stopped = false;

// Reference results of selfTest() on the plain CPU backend. selfTest is deterministic (fixed
// seed 42), so these were computed once with tf.min.js on the cpu backend instead of on every
// visit. If you change selfTest's sizes or seed, recompute them: load tf.min.js + this file in node, tf.setBackend("cpu"), print selfTest().
const SELF_TEST_REF = [2.309854745864868, 0.8144840002059937, 5.539376258850098, 0.12188297510147095];

async function initBackend(force, small) {
  if (backend) return backend;
  if (initing) return initing;
  return initing = (async () => {
    // Phones: WebGL first, no WebGPU (tfjs's WebGPU path is the one that miscalculates, and
    // loading it costs time on a slow phone).
    const order = force ? [force] : small ? ['webgl', 'cpu'] : ['webgpu', 'webgl', 'cpu'];
    for (const b of order) {
      try {
        if (b === 'webgpu') {
          if (!self.navigator || !navigator.gpu) continue;
          if (!tf.findBackend('webgpu')) importScripts('/vendor/tf-backend-webgpu.min.js');
        }
        if (!await tf.setBackend(b)) continue;
        await tf.ready();
        if (b === 'cpu' || force) { backend = b; break; }
        // Phones: compiling the check's graphics programs takes a minute or more on some phones
        // (iOS especially), so trust WebGL up front. Every real step's numbers are checked for
        // sanity, the server tests every piece, and the page runs the full check (verify) only
        // if something looks wrong.
        if (small) { backend = b; verified = false; break; }
        postMessage({ type: 'stage', message: `checking your graphics chip (${b === 'webgpu' ? 'WebGPU' : 'WebGL'}) calculates correctly · first visit only` });
        // Some graphics drivers compute certain ops wrongly. Check this backend against
        // the plain CPU result on both architectures before trusting it.
        const got = selfTest(), ref = SELF_TEST_REF;
        const ok = got.every((v, i) => Math.abs(v - ref[i]) <= 1e-3 * Math.max(1, Math.abs(ref[i])));
        if (ok) { backend = b; break; }
        postMessage({ type: 'note', message: `skipping ${b}: its results didn't match (${got.map(v => v.toFixed(4))} vs ${ref.map(v => v.toFixed(4))})` });
      } catch (e) { /* try next */ }
    }
    if (backend === 'webgl') watchContext();
    initing = null;
    return backend;
  })();
}

// If the graphics chip resets (phones do this under memory pressure), tell the page so it can
// start a fresh worker instead of carrying on with a broken engine.
function watchContext() {
  try {
    const gl = tf.backend().gpgpu.gl, cv = gl.canvas;
    if (cv && cv.addEventListener) cv.addEventListener('webglcontextlost', () => postMessage({ type: 'lost' }));
  } catch (e) { }
}

// Loss and gradient size for small fixed versions of both architectures. Kept small: what
// matters is that every op runs, not the size.
function selfTest() {
  return tf.tidy(() => {
    const r = rng(42), P = {}, mk = (k, shape) => { const n = shape.reduce((a, b) => a * b, 1), d = new Float32Array(n); for (let i = 0; i < n; i++) d[i] = (r() - 0.5) * 0.2; P[k] = tf.variable(tf.tensor(d, shape), true, 'st_' + k + Math.random()); };
    const out = [];
    const run = (f, keys) => { const { value, grads } = tf.variableGrads(f, keys.map(k => P[k])); out.push(value.dataSync()[0], tf.sqrt(tf.addN(Object.values(grads).map(g => tf.sum(tf.square(g))))).dataSync()[0]); };
    // small CNN (same layers as the real one)
    const w = 8; [['net.0.weight', [w, 1, 3, 3]], ['net.0.bias', [w]], ['net.3.weight', [2 * w, w, 3, 3]], ['net.3.bias', [2 * w]], ['net.7.weight', [32, 2 * w * 49]], ['net.7.bias', [32]], ['net.9.weight', [10, 32]], ['net.9.bias', [10]]].forEach(([k, s]) => mk(k, s));
    const xi = new Float32Array(2 * 784); for (let i = 0; i < xi.length; i++) xi[i] = r();
    run(() => cnnLoss(P, { classes: 10 }, tf.tensor4d(xi, [2, 1, 28, 28]), tf.tensor1d([1, 3], 'int32')), Object.keys(P).filter(k => k.startsWith('net.')));
    // small GPT
    const d = 32, T = 16, c = { n_embd: d, n_head: 4, n_layer: 1 };
    gptShapes(c, T).forEach(([k, s]) => mk(k, s));
    const xs = new Int32Array(2 * T), ys = new Int32Array(2 * T); for (let i = 0; i < xs.length; i++) { xs[i] = Math.floor(r() * 256); ys[i] = Math.floor(r() * 256); }
    run(() => gptLoss(P, c, tf.tensor2d(xs, [2, T], 'int32'), tf.tensor2d(ys, [2, T], 'int32')), Object.keys(P).filter(k => !k.startsWith('net.')));
    Object.values(P).forEach(v => v.dispose());
    return out;
  });
}

// Parameter names and shapes of the two architectures (as in core/hive_core/models.py).
function gptShapes(c, T) {
  const d = c.n_embd ?? 256, L = c.n_layer ?? 4, out = [['tok.weight', [256, d]], ['pos.weight', [T ?? c.block_size ?? 256, d]], ['ln.weight', [d]], ['ln.bias', [d]]];
  for (let i = 0; i < L; i++) {
    const p = `blocks.${i}.`;
    out.push([p + 'ln1.weight', [d]], [p + 'ln1.bias', [d]], [p + 'ln2.weight', [d]], [p + 'ln2.bias', [d]],
      [p + 'attn.in_proj_weight', [3 * d, d]], [p + 'attn.in_proj_bias', [3 * d]], [p + 'attn.out_proj.weight', [d, d]], [p + 'attn.out_proj.bias', [d]],
      [p + 'mlp.0.weight', [4 * d, d]], [p + 'mlp.0.bias', [4 * d]], [p + 'mlp.2.weight', [d, 4 * d]], [p + 'mlp.2.bias', [d]]);
  }
  return out;
}
function cnnShapes(c) {
  const w = c.width ?? 32, C = c.channels ?? 1, S = c.size ?? 28, k = c.classes ?? 10, f = Math.floor(S / 4);
  return [['net.0.weight', [w, C, 3, 3]], ['net.0.bias', [w]], ['net.3.weight', [2 * w, w, 3, 3]], ['net.3.bias', [2 * w]],
    ['net.7.weight', [128, 2 * w * f * f]], ['net.7.bias', [128]], ['net.9.weight', [k, 128]], ['net.9.bias', [k]]];
}

// Warm-up: while the real weights and data are still downloading, run one training step on
// random weights of exactly the task's shapes. The graphics chip compiles its programs for
// those shapes now, so the real first step doesn't have to.
async function warm({ recipe, kind, micro }) {
  if (!await initBackend() || backend === 'cpu') return;
  const c = recipe.config || {}, tr = recipe.train || {};
  const shapes = recipe.arch === 'tiny-gpt' ? gptShapes(c) : cnnShapes(c);
  const P = {}, r = rng(7);
  for (const [k, s] of shapes) {
    const n = s.reduce((a, b) => a * b, 1), d = new Float32Array(n);
    for (let i = 0; i < n; i++) d[i] = (r() - 0.5) * 0.04;
    P[k] = tf.variable(tf.tensor(d, s), true, 'warm_' + k + Math.random());
  }
  const T = c.block_size ?? 256, C = c.channels ?? 1, S = c.size ?? 28;
  const batch = kind === 'text' || recipe.arch === 'tiny-gpt'
    ? (bs, rr) => { const x = new Int32Array(bs * T), y = new Int32Array(bs * T); for (let i = 0; i < x.length; i++) { x[i] = Math.floor(rr() * 128); y[i] = Math.floor(rr() * 128); } return [tf.tensor2d(x, [bs, T], 'int32'), tf.tensor2d(y, [bs, T], 'int32')]; }
    : (bs, rr) => { const x = new Float32Array(bs * C * S * S), y = new Int32Array(bs); for (let i = 0; i < x.length; i++) x[i] = rr(); for (let i = 0; i < bs; i++) y[i] = Math.floor(rr() * (c.classes ?? 10)); return [tf.tensor4d(x, [bs, C, S, S]), tf.tensor1d(y, 'int32')]; };
  const opt = tf.train.adam(tr.lr || 1e-3, 0.9, 0.95, 1e-8);
  try {
    await trainStep(P, Object.values(P), opt, recipe.arch === 'tiny-gpt' ? gptLoss : cnnLoss, c, batch, r, tr, micro, tr.lr || 1e-3, 1);
  } finally { Object.values(P).forEach(v => v.dispose()); opt.dispose(); }
}

// One training step: the batch as `micro`-sized pieces with gradients added up, clipped, Adam,
// decoupled weight decay. maxPieces limits the warm-up to one piece.
async function trainStep(P, vars, opt, lossFn, c, batch, rand, tr, micro, lr, maxPieces) {
  opt.learningRate = lr;
  let pieces = micro ? Math.ceil(tr.batch_size / Math.min(micro, tr.batch_size)) : 1;
  if (maxPieces) pieces = Math.min(pieces, maxPieces);
  let acc = null, lossSum = 0;
  for (let piece = 0; piece < pieces; piece++) {
    const size = !micro ? tr.batch_size : Math.min(micro, tr.batch_size - piece * micro);
    const out = tf.tidy(() => {
      const [x, y] = batch(size, rand);
      const { value, grads } = tf.variableGrads(() => lossFn(P, c, x, y), vars);
      const w = size / tr.batch_size, next = {};
      for (const [k, g] of Object.entries(grads)) next[k] = acc ? tf.add(acc[k], tf.mul(g, w)) : (w === 1 ? g : tf.mul(g, w));
      return { loss: value.dataSync()[0] * w, next };
    });
    if (acc) Object.values(acc).forEach(t => t.dispose());
    acc = out.next; lossSum += out.loss;
    if (pieces > 1) await sleep(0); // let the browser breathe between pieces (and answer pings)
  }
  tf.tidy(() => {
    const gs = Object.values(acc);
    const norm = tf.sqrt(tf.addN(gs.map(g => tf.sum(tf.square(g))))).dataSync()[0];
    const scale = Math.min(1, 1 / (norm + 1e-6));
    const clipped = {};
    for (const [k, g] of Object.entries(acc)) clipped[k] = scale < 1 ? tf.mul(g, scale) : g;
    opt.applyGradients(clipped);
    for (const v of vars) v.assign(tf.mul(v, 1 - lr * 0.01)); // AdamW-style decoupled weight decay
  });
  Object.values(acc).forEach(t => t.dispose());
  return lossSum;
}

// ---------- safetensors ----------
const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer);
function f32ToF16(v) {
  _f[0] = v; const x = _u[0];
  const s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 0xff) - 127 + 15; let m = x & 0x7fffff;
  if (e >= 31) return s | 0x7c00;
  if (e <= 0) { if (e < -10) return s; m = (m | 0x800000) >> (1 - e); return s | ((m + 0x1000) >> 13); }
  return s | Math.min(0x7c00, (e << 10) + ((m + 0x1000) >> 13)); // + so a rounding carry bumps the exponent
}
function stSaveF16(tensors) { // {name: {shape, data: Float32Array}}
  const head = {}; let off = 0;
  const names = Object.keys(tensors);
  for (const k of names) { const len = tensors[k].data.length * 2; head[k] = { dtype: 'F16', shape: tensors[k].shape, data_offsets: [off, off + len] }; off += len; }
  let hj = JSON.stringify(head); while ((8 + hj.length) % 8) hj += ' ';
  const hb = new TextEncoder().encode(hj);
  const out = new Uint8Array(8 + hb.length + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(hb.length), true);
  out.set(hb, 8);
  const u16 = new Uint16Array(out.buffer, 8 + hb.length, off / 2);
  let p = 0;
  for (const k of names) { const d = tensors[k].data; for (let i = 0; i < d.length; i++) u16[p++] = f32ToF16(d[i]); }
  return out;
}

// ---------- compact upload: int8 with per-block scales (same layout as core/hive_core/delta_codec.py) ----------
// About 1/4 of float32 (1/2 of the float16 sent before). Optional top-k keeps only the largest
// values plus a 1-bit mask. What isn't sent (rounding, dropped values) is kept here as "error
// feedback" and added to this project's next upload, so nothing is lost on average.
const Q8_BLOCK = 256;
let efStore = { job: null, data: {} };
function encodeQ8(tensors, ef, topk) { // tensors: {name: {shape, data: Float32Array}}; ef: {name: Float32Array} or null
  const f32 = [], bytes = [], shapes = {}, newEf = ef ? {} : null;
  for (const [k, t] of Object.entries(tensors)) {
    const n = t.data.length, x = new Float32Array(t.data);
    const e = ef && ef[k] && ef[k].length === n ? ef[k] : null;
    if (e) for (let i = 0; i < n; i++) x[i] += e[i];
    shapes[k] = t.shape;
    let vals = x, mask = null;
    if (topk && topk > 0 && topk < 1 && n >= 64) {
      const kk = Math.max(1, Math.round(n * topk)), a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = Math.abs(x[i]);
      a.sort(); const thr = a[n - kk];
      mask = new Uint8Array(Math.ceil(n / 8)); let c = 0;
      for (let i = 0; i < n; i++) if (Math.abs(x[i]) >= thr) { mask[i >> 3] |= 1 << (i & 7); c++; }
      vals = new Float32Array(c); c = 0;
      for (let i = 0; i < n; i++) if (mask[i >> 3] & (1 << (i & 7))) vals[c++] = x[i];
    }
    const m = vals.length, nb = Math.max(1, Math.ceil(m / Q8_BLOCK)), q = new Int8Array(m), sc = new Float32Array(nb);
    for (let b = 0; b < nb; b++) {
      let amax = 0; const end = Math.min(m, (b + 1) * Q8_BLOCK);
      for (let i = b * Q8_BLOCK; i < end; i++) amax = Math.max(amax, Math.abs(vals[i]));
      const s = amax > 0 ? Math.fround(amax / 127) : 1; sc[b] = s;
      for (let i = b * Q8_BLOCK; i < end; i++) q[i] = Math.max(-127, Math.min(127, Math.round(vals[i] / s)));
    }
    if (newEf) { // residual = what we wanted to send minus what the server will decode
      const r = new Float32Array(x);
      if (mask) { let c = 0; for (let i = 0; i < n; i++) if (mask[i >> 3] & (1 << (i & 7))) { r[i] -= q[c] * sc[Math.floor(c / Q8_BLOCK)]; c++; } }
      else for (let i = 0; i < n; i++) r[i] -= q[i] * sc[Math.floor(i / Q8_BLOCK)];
      newEf[k] = r;
    }
    f32.push([k + '#s', sc]); bytes.push([k + '#q', 'I8', q]);
    if (mask) bytes.push([k + '#m', 'U8', mask]);
  }
  // Float32 scales first so they sit on 4-byte boundaries; then the int8 values and masks.
  const head = { __metadata__: { hive_codec: 'q8', block: String(Q8_BLOCK), shapes: JSON.stringify(shapes) } };
  let off = 0;
  for (const [k, a] of f32) { head[k] = { dtype: 'F32', shape: [a.length], data_offsets: [off, off + a.length * 4] }; off += a.length * 4; }
  for (const [k, dt, a] of bytes) { head[k] = { dtype: dt, shape: [a.length], data_offsets: [off, off + a.length] }; off += a.length; }
  let hj = JSON.stringify(head); while ((8 + hj.length) % 8) hj += ' ';
  const hb = new TextEncoder().encode(hj), out = new Uint8Array(8 + hb.length + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(hb.length), true);
  out.set(hb, 8);
  let p = 8 + hb.length;
  for (const [, a] of f32) { out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p); p += a.byteLength; }
  for (const [, , a] of bytes) { out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p); p += a.byteLength; }
  return { bytes: out, ef: newEf };
}

// architectures + stLoad: /js/hive-nets.js
// ---------- data ----------
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function textBatcher(bytes, T) {
  return (bs, r) => {
    const x = new Int32Array(bs * T), y = new Int32Array(bs * T);
    for (let b = 0; b < bs; b++) {
      const i = Math.floor(r() * (bytes.length - T - 1));
      for (let t = 0; t < T; t++) { x[b * T + t] = bytes[i + t]; y[b * T + t] = bytes[i + t + 1]; }
    }
    return [tf.tensor2d(x, [bs, T], 'int32'), tf.tensor2d(y, [bs, T], 'int32')];
  };
}
function imageBatcher(st) {
  const X = st.x, Y = st.y.data, [N, C, H, W] = X.shape, per = C * H * W;
  return (bs, r) => {
    const x = new Float32Array(bs * per), y = new Int32Array(bs);
    for (let b = 0; b < bs; b++) {
      const i = Math.floor(r() * N);
      for (let j = 0; j < per; j++) x[b * per + j] = X.data[i * per + j] / 255;
      y[b] = Y[i];
    }
    return [tf.tensor4d(x, [bs, C, H, W]), tf.tensor1d(y, 'int32')];
  };
}

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

let warmed = false;
async function train({ task, weights, shard, micro }) {
  stopped = false;
  // Phones have little graphics memory: run each step as several small pieces and add up their
  // gradients (same result as one big batch, much lower peak memory), and free GPU memory at once.
  if (micro) { try { tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 0); } catch (e) { } }
  const r = task.recipe, tr = r.train, c = r.config;
  const W = stLoad(weights);
  const P = {}, base = {};
  for (const [k, t] of Object.entries(W)) {
    if (t.dtype === 'I64' || t.dtype === 'U8') continue;
    P[k] = tf.variable(tf.tensor(t.data, t.shape, 'float32'), true, k);
    base[k] = t.data;
  }
  const batch = task.data_kind === 'text' ? textBatcher(new Uint8Array(shard), c.block_size ?? 256) : imageBatcher(stLoad(shard));
  const lossFn = r.arch === 'tiny-gpt' ? gptLoss : cnnLoss;
  const opt = tf.train.adam(tr.lr, 0.9, 0.95, 1e-8);
  const vars = Object.values(P);
  const rand = rng(task.seed);
  const n = task.steps || tr.local_steps, losses = []; // sized to this device by the server
  const t0 = performance.now();
  let busy = 0, winStart = performance.now(), winBusy = 0, held = 0; // held: ms paused (tab in the background etc.)
  for (let step = 0; step < n; step++) {
    if (paused && !stopped) { const p0 = performance.now(); while (paused && !stopped) await sleep(300); held += performance.now() - p0; }
    if (stopped) { cleanup(); throw new Error('stopped'); }
    const s0 = performance.now();
    const lr = tr.lr * Math.min(1, (step + 1) / Math.max(1, Math.floor(n / 10)));
    if (step === 0) postMessage({ type: 'stage', message: warmed ? 'first step · your graphics chip is ready' : 'warming up your graphics chip · the first step is the slowest' });
    const lossVal = await trainStep(P, vars, opt, lossFn, c, batch, rand, tr, micro, lr);
    if (!Number.isFinite(lossVal)) { cleanup(); throw new Error('the graphics chip returned invalid numbers'); }
    losses.push(lossVal);
    const took = performance.now() - s0; busy += took;
    winBusy += took;
    if (performance.now() - winStart >= 10000) { // share of the last ~10s spent computing
      postMessage({ type: 'usage', busy: winBusy / (performance.now() - winStart), backend });
      winStart = performance.now(); winBusy = 0;
    }
    if (step % 2 === 0 || step === n - 1)
      postMessage({ type: 'progress', step: step + 1, of: n, loss: lossVal, elapsed: (performance.now() - t0) / 1000, backend });
    if (intensity < 1) await sleep(took * (1 - intensity) / intensity); // leave the rest of the time free
  }
  const delta = {};
  for (const [k, v] of Object.entries(P)) {
    const now = await v.data(), b = base[k], d = new Float32Array(now.length);
    for (let i = 0; i < d.length; i++) d[i] = now[i] - b[i];
    delta[k] = { shape: v.shape, data: d };
  }
  cleanup();
  const kk = Math.max(1, Math.floor(n / 10)), avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  let upload;
  const up = task.upload || {};
  if (up.codec === 'q8') { // compact int8 (older servers don't ask for it and get float16)
    const useEf = up.error_feedback && !micro; // phones: no extra copy of the model in memory
    const ef = useEf ? (efStore.job === task.job_id ? efStore.data : {}) : null;
    const enc = encodeQ8(delta, ef, up.topk);
    efStore = useEf ? { job: task.job_id, data: enc.ef } : { job: null, data: {} };
    upload = enc.bytes;
  } else upload = stSaveF16(delta);
  return { delta: upload, result: { loss_start: avg(losses.slice(0, kk)), loss_end: avg(losses.slice(-kk)), steps: n,
    seconds: Math.round((performance.now() - t0 - held) / 100) / 10, paused_s: Math.round(held / 100) / 10, device: 'browser-' + backend } };
  function cleanup() { vars.forEach(v => v.dispose()); opt.dispose(); }
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'ping') { postMessage({ type: 'pong' }); return; }
  if (m.type === 'init') { const b = await initBackend(m.backend, m.small); postMessage({ type: 'ready', backend: b, verified }); return; }
  if (m.type === 'verify') { // the full check against the CPU reference, on demand
    let ok = false, got = [];
    try { got = selfTest(); ok = got.every((v, i) => Math.abs(v - SELF_TEST_REF[i]) <= 1e-3 * Math.max(1, Math.abs(SELF_TEST_REF[i]))); } catch (err) { }
    verified = ok;
    postMessage({ type: 'verified', ok, got: got.map(v => +v.toFixed(4)) }); return;
  }
  if (m.type === 'intensity') { intensity = Math.min(1, Math.max(0.1, m.value)); return; }
  if (m.type === 'pause') { paused = m.value; return; }
  if (m.type === 'stop') { stopped = true; paused = false; return; }
  if (m.type === 'warm') {
    if (m.micro) { try { tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 0); } catch (err) { } }
    const t0 = performance.now();
    warming = warm(m).then(() => { warmed = backend !== 'cpu'; postMessage({ type: 'warm', seconds: (performance.now() - t0) / 1000 }); })
      .catch((err) => postMessage({ type: 'note', message: 'warm-up skipped: ' + String(err && err.message || err) }))
      .finally(() => { warming = null; });
    return;
  }
  if (m.type === 'train') {
    try {
      await initBackend();
      if (warming) await warming;
      const out = await train(m);
      postMessage({ type: 'done', ...out }, [out.delta.buffer]);
    } catch (err) { postMessage({ type: 'error', message: String(err && err.message || err) }); }
    warmed = false;
  }
};
