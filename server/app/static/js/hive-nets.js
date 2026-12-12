// The two audited Hive architectures in TensorFlow.js (same names and shapes as
// core/hive_core/models.py) plus a safetensors reader. Shared by the tab worker
// (training) and the model page (trying a model in the browser).

// ---------- safetensors ----------
function f16ToF32(h) {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
function stLoad(buf) {
  const dv = new DataView(buf);
  const n = Number(dv.getBigUint64(0, true));
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const base = 8 + n, out = {};
  for (const [k, m] of Object.entries(head)) {
    if (k === '__metadata__') continue;
    const [a, b] = m.data_offsets, bytes = buf.slice(base + a, base + b);
    let data;
    if (m.dtype === 'F32') data = new Float32Array(bytes);
    else if (m.dtype === 'F16') { const h = new Uint16Array(bytes); data = new Float32Array(h.length); for (let i = 0; i < h.length; i++) data[i] = f16ToF32(h[i]); }
    else if (m.dtype === 'I64') { const big = new BigInt64Array(bytes); data = Int32Array.from(big, Number); }
    else if (m.dtype === 'U8') data = new Uint8Array(bytes);
    else throw new Error('unsupported dtype ' + m.dtype);
    out[k] = { dtype: m.dtype, shape: m.shape, data };
  }
  return out;
}

// ---------- architectures ----------
function lin(x, W, b) { // torch Linear: y = x W^T + b
  const sh = x.shape, inF = sh[sh.length - 1];
  const y = tf.matMul(tf.reshape(x, [-1, inF]), W, false, true);
  return tf.reshape(b ? tf.add(y, b) : y, [...sh.slice(0, -1), W.shape[0]]);
}
function layerNorm(x, w, b) {
  const { mean, variance } = tf.moments(x, -1, true);
  return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, 1e-5))), w), b);
}
const gelu = (x) => tf.mul(tf.mul(x, 0.5), tf.add(1, tf.erf(tf.div(x, Math.SQRT2))));
const masks = {};
function causal(T) {
  if (!masks[T]) masks[T] = tf.keep(tf.tidy(() => tf.mul(tf.sub(1, tf.linalg.bandPart(tf.ones([T, T]), -1, 0)), -1e9))); // keep: built inside a step's tidy
  return masks[T];
}
function gptLogits(P, c, x) {
  const d = c.n_embd ?? 256, h = c.n_head ?? 4, L = c.n_layer ?? 4, dh = d / h;
  const [B, T] = x.shape;
  let z = tf.add(tf.gather(P['tok.weight'], x), tf.slice(P['pos.weight'], [0, 0], [T, d]));
  const heads = (t) => tf.transpose(tf.reshape(t, [B, T, h, dh]), [0, 2, 1, 3]);
  for (let i = 0; i < L; i++) {
    const p = (n) => P[`blocks.${i}.${n}`];
    const a = layerNorm(z, p('ln1.weight'), p('ln1.bias'));
    const [q, k, v] = tf.split(lin(a, p('attn.in_proj_weight'), p('attn.in_proj_bias')), 3, -1);
    let att = tf.add(tf.mul(tf.matMul(heads(q), heads(k), false, true), 1 / Math.sqrt(dh)), causal(T));
    att = tf.softmax(att, -1);
    const o = tf.reshape(tf.transpose(tf.matMul(att, heads(v)), [0, 2, 1, 3]), [B, T, d]);
    z = tf.add(z, lin(o, p('attn.out_proj.weight'), p('attn.out_proj.bias')));
    const m = lin(gelu(lin(layerNorm(z, p('ln2.weight'), p('ln2.bias')), p('mlp.0.weight'), p('mlp.0.bias'))), p('mlp.2.weight'), p('mlp.2.bias'));
    z = tf.add(z, m);
  }
  z = layerNorm(z, P['ln.weight'], P['ln.bias']);
  return tf.matMul(tf.reshape(z, [B * T, d]), P['tok.weight'], false, true); // [B*T, 256]
}
function gptLoss(P, c, x, y) {
  return tf.losses.softmaxCrossEntropy(tf.oneHot(tf.reshape(y, [-1]), 256), gptLogits(P, c, x));
}
function cnnLogits(P, c, x) {
  const conv = (t, W, b) => tf.relu(tf.add(tf.conv2d(t, tf.transpose(W, [2, 3, 1, 0]), 1, 'same'), b));
  let t = tf.transpose(x, [0, 2, 3, 1]); // NCHW -> NHWC
  t = tf.maxPool(conv(t, P['net.0.weight'], P['net.0.bias']), 2, 2, 'valid');
  t = tf.maxPool(conv(t, P['net.3.weight'], P['net.3.bias']), 2, 2, 'valid');
  t = tf.reshape(tf.transpose(t, [0, 3, 1, 2]), [x.shape[0], -1]); // flatten in torch order
  t = tf.relu(lin(t, P['net.7.weight'], P['net.7.bias']));
  return lin(t, P['net.9.weight'], P['net.9.bias']);
}
function cnnLoss(P, c, x, y) {
  return tf.losses.softmaxCrossEntropy(tf.oneHot(y, c.classes ?? 10), cnnLogits(P, c, x));
}

