// Hive tab worker: trains one task inside a Web Worker using TensorFlow.js.
// It receives already-verified weights + data from the page, and returns only
// the weight change. It has no network access to anything but this site's own
// TensorFlow.js files, and it builds only the two audited Hive architectures.
importScripts('/vendor/tf.min.js', '/vendor/tf-backend-webgpu.min.js', '/js/hive-nets.js');

let backend = null;
let intensity = 0.6, paused = false, stopped = false;

async function initBackend(force) {
  if (backend) return backend;
  let ref = null;
  for (const b of force ? [force] : ['webgpu', 'webgl', 'cpu']) {
    try {
      if (!await tf.setBackend(b)) continue;
      await tf.ready();
      if (b === 'cpu' || force) { backend = b; break; }
      postMessage({ type: 'stage', message: `checking that your graphics chip (${b === 'webgpu' ? 'WebGPU' : 'WebGL'}) calculates correctly · first visit only, about 15s` });
      // Some graphics drivers compute certain ops wrongly. Check this backend against
      // the plain CPU result on both architectures before trusting it.
      const got = selfTest();
      if (!ref) { await tf.setBackend('cpu'); await tf.ready(); ref = selfTest(); await tf.setBackend(b); await tf.ready(); }
      const ok = got.every((v, i) => Math.abs(v - ref[i]) <= 1e-3 * Math.max(1, Math.abs(ref[i])));
      if (ok) { backend = b; break; }
      postMessage({ type: 'note', message: `skipping ${b}: its results didn't match (${got.map(v => v.toFixed(4))} vs ${ref.map(v => v.toFixed(4))})` });
    } catch (e) { /* try next */ }
  }
  return backend;
}

// Loss and gradient size for small fixed versions of both architectures.
function selfTest() {
  return tf.tidy(() => {
    const r = rng(42), P = {}, mk = (k, shape) => { const n = shape.reduce((a, b) => a * b, 1), d = new Float32Array(n); for (let i = 0; i < n; i++) d[i] = (r() - 0.5) * 0.2; P[k] = tf.variable(tf.tensor(d, shape), true, 'st_' + k + Math.random()); };
    const out = [];
    const run = (f, keys) => { const { value, grads } = tf.variableGrads(f, keys.map(k => P[k])); out.push(value.dataSync()[0], tf.sqrt(tf.addN(Object.values(grads).map(g => tf.sum(tf.square(g))))).dataSync()[0]); };
    // CNN at real launch size
    const w = 32; [['net.0.weight', [w, 1, 3, 3]], ['net.0.bias', [w]], ['net.3.weight', [2 * w, w, 3, 3]], ['net.3.bias', [2 * w]], ['net.7.weight', [128, 2 * w * 49]], ['net.7.bias', [128]], ['net.9.weight', [10, 128]], ['net.9.bias', [10]]].forEach(([k, s]) => mk(k, s));
    const xi = new Float32Array(4 * 784); for (let i = 0; i < xi.length; i++) xi[i] = r();
    run(() => cnnLoss(P, { classes: 10 }, tf.tensor4d(xi, [4, 1, 28, 28]), tf.tensor1d([1, 3, 5, 7], 'int32')), Object.keys(P).filter(k => k.startsWith('net.')));
    // small GPT
    const d = 64, T = 32, c = { n_embd: d, n_head: 4, n_layer: 1 };
    [['tok.weight', [256, d]], ['pos.weight', [T, d]], ['ln.weight', [d]], ['ln.bias', [d]], ['blocks.0.ln1.weight', [d]], ['blocks.0.ln1.bias', [d]], ['blocks.0.ln2.weight', [d]], ['blocks.0.ln2.bias', [d]],
     ['blocks.0.attn.in_proj_weight', [3 * d, d]], ['blocks.0.attn.in_proj_bias', [3 * d]], ['blocks.0.attn.out_proj.weight', [d, d]], ['blocks.0.attn.out_proj.bias', [d]],
     ['blocks.0.mlp.0.weight', [4 * d, d]], ['blocks.0.mlp.0.bias', [4 * d]], ['blocks.0.mlp.2.weight', [d, 4 * d]], ['blocks.0.mlp.2.bias', [d]]].forEach(([k, s]) => mk(k, s));
    const xs = new Int32Array(2 * T), ys = new Int32Array(2 * T); for (let i = 0; i < xs.length; i++) { xs[i] = Math.floor(r() * 256); ys[i] = Math.floor(r() * 256); }
    run(() => gptLoss(P, c, tf.tensor2d(xs, [2, T], 'int32'), tf.tensor2d(ys, [2, T], 'int32')), Object.keys(P).filter(k => !k.startsWith('net.')));
    Object.values(P).forEach(v => v.dispose());
    return out;
  });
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
  const n = tr.local_steps, losses = [];
  const t0 = performance.now();
  let busy = 0, winStart = performance.now(), winBusy = 0;
  for (let step = 0; step < n; step++) {
    while (paused && !stopped) await sleep(300);
    if (stopped) { cleanup(); throw new Error('stopped'); }
    const s0 = performance.now();
    const lr = tr.lr * Math.min(1, (step + 1) / Math.max(1, Math.floor(n / 10)));
    opt.learningRate = lr;
    if (step === 0) postMessage({ type: 'stage', message: 'warming up your graphics chip · the first step is the slowest' });
    const pieces = micro ? Math.ceil(tr.batch_size / Math.min(micro, tr.batch_size)) : 1;
    let acc = null, lossSum = 0;
    for (let piece = 0; piece < pieces; piece++) {
      const size = pieces === 1 ? tr.batch_size : Math.min(micro, tr.batch_size - piece * micro);
      const out = tf.tidy(() => {
        const [x, y] = batch(size, rand);
        const { value, grads } = tf.variableGrads(() => lossFn(P, c, x, y), vars);
        const w = size / tr.batch_size, next = {};
        for (const [k, g] of Object.entries(grads)) next[k] = acc ? tf.add(acc[k], tf.mul(g, w)) : (w === 1 ? g : tf.mul(g, w));
        return { loss: value.dataSync()[0] * w, next };
      });
      if (acc) Object.values(acc).forEach(t => t.dispose());
      acc = out.next; lossSum += out.loss;
      if (pieces > 1) await sleep(0); // let the browser breathe between pieces
    }
    const lossVal = tf.tidy(() => {
      const grads = acc;
      const gs = Object.values(grads);
      const norm = tf.sqrt(tf.addN(gs.map(g => tf.sum(tf.square(g))))).dataSync()[0];
      const scale = Math.min(1, 1 / (norm + 1e-6));
      const clipped = {};
      for (const [k, g] of Object.entries(grads)) clipped[k] = scale < 1 ? tf.mul(g, scale) : g;
      opt.applyGradients(clipped);
      for (const v of vars) v.assign(tf.mul(v, 1 - lr * 0.01)); // AdamW-style decoupled weight decay
      return lossSum;
    });
    Object.values(acc).forEach(t => t.dispose());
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
  return { delta: stSaveF16(delta), result: { loss_start: avg(losses.slice(0, kk)), loss_end: avg(losses.slice(-kk)), steps: n,
    seconds: Math.round((performance.now() - t0) / 100) / 10, device: 'browser-' + backend } };
  function cleanup() { vars.forEach(v => v.dispose()); opt.dispose(); }
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') { postMessage({ type: 'ready', backend: await initBackend(m.backend) }); return; }
  if (m.type === 'intensity') { intensity = Math.min(1, Math.max(0.1, m.value)); return; }
  if (m.type === 'pause') { paused = m.value; return; }
  if (m.type === 'stop') { stopped = true; paused = false; return; }
  if (m.type === 'train') {
    try {
      await initBackend();
      const out = await train(m);
      postMessage({ type: 'done', ...out }, [out.delta.buffer]);
    } catch (err) { postMessage({ type: 'error', message: String(err && err.message || err) }); }
  }
};
