// "Try it": run a Hive model right in the browser, on phones too. Nothing you type
// or draw leaves your device; the page only downloads the public weights.
(() => {
  const H = window.Hive, esc = (s) => H.esc(s);
  let tfReady = null;
  const script = (src) => new Promise((ok, bad) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => bad(new Error("couldn't load " + src)); document.head.appendChild(s); });

  async function loadTf() {
    if (!tfReady) tfReady = (async () => {
      await script("/vendor/tf.min.js");
      await script("/js/hive-nets.js");
      // WebGL is fast on most phones and laptops; fall back to the CPU. (The tab worker
      // found WebGPU unreliable on some machines, so it isn't used here.)
      const cached = localStorage.getItem("hive_backend_ok");
      for (const b of cached === "cpu" ? ["cpu"] : ["webgl", "cpu"]) {
        try { if (await tf.setBackend(b)) { await tf.ready(); break; } } catch {}
      }
      tf.enableProdMode();
    })();
    return tfReady;
  }

  async function loadWeights(job, onMB) {
    const res = await fetch(job.weights_url);
    if (!res.ok) throw new Error("couldn't download the weights (" + res.status + ")");
    const total = +res.headers.get("content-length") || 0, reader = res.body.getReader(), parts = [];
    let got = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onMB(got, total); }
    const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
    const W = stLoad(buf.buffer), P = {};
    for (const [k, t] of Object.entries(W)) P[k] = tf.tensor(t.data, t.shape, t.dtype === "I64" ? "int32" : "float32");
    return P;
  }

  function sample(logits, temp) { // logits: Float32Array(256)
    if (temp <= 0.01) return logits.indexOf(Math.max(...logits));
    let m = -Infinity; for (const v of logits) m = Math.max(m, v);
    const p = Array.from(logits, (v) => Math.exp((v - m) / temp)), s = p.reduce((a, b) => a + b, 0);
    let r = Math.random() * s; for (let i = 0; i < p.length; i++) { r -= p[i]; if (r <= 0) return i; }
    return p.length - 1;
  }

  function textUI(el, job, P) {
    const c = job.recipe.config || {}, T = c.block_size ?? 256;
    el.innerHTML = `
      <div class="field"><label for="pg-prompt">Start the text</label>
        <textarea id="pg-prompt" rows="3" maxlength="400">Once upon a time</textarea></div>
      <div class="row" style="gap:16px;flex-wrap:wrap;align-items:end">
        <div class="field" style="margin:0"><label for="pg-len">Length</label>
          <select id="pg-len"><option value="100">Short</option><option value="250" selected>Medium</option><option value="600">Long</option></select></div>
        <div class="field" style="margin:0"><label for="pg-temp">Surprise <span class="small mute">(low = safe, high = wild)</span></label>
          <input id="pg-temp" type="range" min="0" max="1.5" step="0.05" value="0.8"></div>
        <button class="btn btn-primary" id="pg-go" type="button">Write</button>
      </div>
      <div class="sample" id="pg-out" aria-live="polite" style="white-space:pre-wrap;margin-top:14px;min-height:5em"></div>`;
    const go = el.querySelector("#pg-go"), out = el.querySelector("#pg-out");
    let running = false;
    go.onclick = async () => {
      if (running) { running = false; return; }
      running = true; go.textContent = "Stop";
      const prompt = el.querySelector("#pg-prompt").value, n = +el.querySelector("#pg-len").value, temp = +el.querySelector("#pg-temp").value;
      const ids = Array.from(new TextEncoder().encode(prompt || "\n"));
      const dec = new TextDecoder();
      out.innerHTML = `<strong>${esc(prompt)}</strong>`;
      const gen = document.createElement("span"); out.appendChild(gen);
      for (let i = 0; i < n && running; i++) {
        // Pad to a few fixed lengths: a new input shape makes WebGL compile new shaders,
        // which would make every word slow. Causal attention ignores the padding after.
        const ctx = ids.slice(-T), L = Math.min(T, Math.ceil(ctx.length / 64) * 64);
        const xin = new Int32Array(L); xin.set(ctx);
        const logits = tf.tidy(() => gptLogits(P, c, tf.tensor2d(xin, [1, L], "int32")).slice([ctx.length - 1, 0], [1, 256]));
        const v = await logits.data(); logits.dispose();
        const b = sample(v, temp); ids.push(b);
        gen.textContent += dec.decode(new Uint8Array([b]), { stream: true });
        if (i % 4 === 3) await new Promise((r) => setTimeout(r));
      }
      running = false; go.textContent = "Write again";
    };
  }

  function imageUI(el, job, P) {
    const c = job.recipe.config || {}, S = c.size ?? 28, C = c.channels ?? 1, K = c.classes ?? 10;
    const digits = /mnist/i.test(job.recipe.dataset || "") && K === 10;
    const labels = job.labels || (digits ? [..."0123456789"] : Array.from({ length: K }, (_, i) => "class " + i));
    const draw = C === 1;
    el.innerHTML = `
      <div class="grid-2" style="align-items:start">
        <div>
          ${draw ? `<p class="small mute">${digits ? "Draw a digit (0 to 9) with your finger or mouse." : "Draw in the box."}</p>
          <canvas id="pg-c" width="280" height="280" style="width:100%;max-width:280px;aspect-ratio:1;background:#000;border-radius:8px;touch-action:none;display:block;cursor:crosshair" aria-label="Drawing area"></canvas>` : ""}
          <div class="row" style="gap:10px;margin-top:10px;flex-wrap:wrap">
            ${draw ? '<button class="btn btn-small" id="pg-clear" type="button">Clear</button>' : ""}
            <label class="btn btn-small" style="cursor:pointer">Use a photo<input id="pg-file" type="file" accept="image/*" hidden></label>
          </div>
        </div>
        <div><h3 style="margin-top:0">It thinks</h3><div id="pg-out" aria-live="polite"><p class="mute">${draw ? "Draw something." : "Pick a photo."}</p></div></div>
      </div>`;
    const out = el.querySelector("#pg-out");
    const off = document.createElement("canvas"); off.width = off.height = S;
    const octx = off.getContext("2d", { willReadFrequently: true });

    async function classify(src, centre) {
      octx.fillStyle = "#000"; octx.fillRect(0, 0, S, S);
      if (centre) { // MNIST style: fit the drawing's bounding box into the middle 20 of 28 pixels
        const g = src.getContext("2d").getImageData(0, 0, src.width, src.height).data;
        let x0 = src.width, y0 = src.height, x1 = -1, y1 = -1;
        for (let y = 0; y < src.height; y++) for (let x = 0; x < src.width; x++) if (g[(y * src.width + x) * 4] > 30) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
        if (x1 < 0) { out.innerHTML = '<p class="mute">Draw something.</p>'; return; }
        const w = x1 - x0 + 1, h = y1 - y0 + 1, k = (S * 20 / 28) / Math.max(w, h);
        octx.imageSmoothingQuality = "high";
        octx.drawImage(src, x0, y0, w, h, (S - w * k) / 2, (S - h * k) / 2, w * k, h * k);
        // then shift so the centre of mass sits in the middle, as MNIST did
        const d = octx.getImageData(0, 0, S, S); let m = 0, mx = 0, my = 0;
        for (let i = 0; i < S * S; i++) { const v = d.data[i * 4]; m += v; mx += v * (i % S); my += v * Math.floor(i / S); }
        if (m) { const tmp = document.createElement("canvas"); tmp.width = tmp.height = S; tmp.getContext("2d").putImageData(d, 0, 0);
          octx.fillRect(0, 0, S, S); octx.drawImage(tmp, Math.round((S - 1) / 2 - mx / m), Math.round((S - 1) / 2 - my / m)); }
      } else octx.drawImage(src, 0, 0, S, S);
      const px = octx.getImageData(0, 0, S, S).data, x = new Float32Array(C * S * S);
      for (let i = 0; i < S * S; i++) {
        if (C === 1) x[i] = (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255;
        else for (let ch = 0; ch < C; ch++) x[ch * S * S + i] = px[i * 4 + ch] / 255;
      }
      const pr = tf.tidy(() => tf.softmax(cnnLogits(P, c, tf.tensor4d(x, [1, C, S, S]))));
      const p = Array.from(await pr.data()); pr.dispose();
      const top = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
      out.innerHTML = `<p style="font-size:48px;font-weight:800;margin:0 0 8px">${esc(labels[top[0][1]] ?? top[0][1])}</p>` +
        top.map(([v, i]) => `<div class="small" style="margin:6px 0">${esc(labels[i] ?? i)} · ${Math.round(v * 100)}%<div style="height:8px;background:var(--soft);border-radius:4px"><div style="height:8px;width:${(v * 100).toFixed(1)}%;background:var(--honey);border-radius:4px"></div></div></div>`).join("");
    }

    if (draw) {
      const cv = el.querySelector("#pg-c"), ctx = cv.getContext("2d");
      const clear = () => { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 280, 280); };
      clear();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 26; ctx.lineCap = ctx.lineJoin = "round";
      let down = false, t = 0;
      const pos = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; };
      const soon = () => { clearTimeout(t); t = setTimeout(() => classify(cv, true), 120); };
      cv.addEventListener("pointerdown", (e) => { down = true; cv.setPointerCapture(e.pointerId); const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 0.1, y); ctx.stroke(); e.preventDefault(); });
      cv.addEventListener("pointermove", (e) => { if (!down) return; const [x, y] = pos(e); ctx.lineTo(x, y); ctx.stroke(); soon(); });
      const up = () => { if (down) { down = false; soon(); } };
      cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
      el.querySelector("#pg-clear").onclick = () => { clear(); out.innerHTML = '<p class="mute">Draw something.</p>'; };
    }
    el.querySelector("#pg-file").onchange = async (e) => {
      const f = e.target.files[0]; if (!f) return;
      try { const img = await createImageBitmap(f); await classify(img, false); }
      catch { out.innerHTML = '<p class="alert">Couldn\'t read that picture.</p>'; }
    };
  }

  H.playground = (el, job) => {
    const mb = job.params ? job.params * 4 / 1e6 : null;
    el.innerHTML = `<p>Runs on your own device, phone included. Nothing you type or draw is sent anywhere.</p>
      <button class="btn btn-honey" type="button" id="pg-load">Try it here${mb ? ` <span class="small">(${mb < 1 ? "<1" : Math.round(mb)} MB download)</span>` : ""}</button>
      <p class="small mute" id="pg-stage" aria-live="polite"></p>`;
    el.querySelector("#pg-load").onclick = async (e) => {
      e.target.disabled = true;
      const stage = el.querySelector("#pg-stage");
      try {
        stage.textContent = "Loading the maths library…";
        await loadTf();
        const P = await loadWeights(job, (got, total) => { stage.textContent = `Downloading the model… ${(got / 1e6).toFixed(1)}${total ? " of " + (total / 1e6).toFixed(1) : ""} MB`; });
        (job.recipe.arch === "tiny-gpt" ? textUI : imageUI)(el, job, P);
      } catch (err) { stage.innerHTML = `<span class="bad">${esc(err.message || err)}</span>`; e.target.disabled = false; }
    };
  };
})();
