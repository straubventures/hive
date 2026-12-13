// "Help in this tab": the page side of the browser worker. Talks to the Hive
// server, verifies everything, and hands verified bytes to the training Web Worker.
{
  const $ = (s) => document.querySelector(s);
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (n, d = 1) => Number(n || 0).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  const PREF = 'hive-tab-prefs';
  const RECOMMENDED = 0.5; // shown to people; the starting level is gentler
  let prefs = { intensity: 0.3, hidden: 'pause', charger: false };
  try { prefs = { ...prefs, ...JSON.parse(localStorage.getItem(PREF) || '{}') }; } catch (e) { }
  const savePrefs = () => { try { localStorage.setItem(PREF, JSON.stringify(prefs)); } catch (e) { } };

  let me = null, serverPub = null, worker = null, backend = null, running = false, current = null, battery = null;
  // contribute.html?start=1 (the home page's "Start training" button) starts right away.
  const params = new URLSearchParams(location.search);
  const AUTO_START = params.get('start') === '1';
  const FORCED = params.get('backend');
  if (AUTO_START) { params.delete('start'); try { history.replaceState(history.state, '', location.pathname + (params.toString() ? '?' + params : '') + location.hash); } catch (e) { } }
  let REMEMBERED = null; try { REMEMBERED = localStorage.getItem('hive_backend_ok'); } catch (e) { }
  const stats = { done: 0, earned: 0 };

  function log(msg, kind = '') {
    const li = document.createElement('li');
    li.className = kind;
    li.innerHTML = `<time>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</time> ${esc(msg)}`;
    const ul = $('#tab-log'); ul.prepend(li); while (ul.children.length > 30) ul.lastChild.remove();
  }
  // When a step is slow (phones can take a minute on the first one), a line under the status
  // changes every few seconds so it's clear the tab is still working.
  const PATIENCE = {
    Asking: ['Still waiting for the server…', 'Hold on, finding a piece of work for you…'],
    Downloading: ['Still downloading…', 'Hold on, this is the slow part on a phone connection…', 'Still going…'],
    Training: ['Yep, still working on it…', 'The first step is the slowest: your browser is preparing the model…', 'Hold on, still getting the first step done…', 'Still going. Later steps are much quicker…', 'Phones take a minute here. Still working…'],
    Checking: ['Still checking your work…', 'Hold on, the server is testing what you trained…'],
  };
  // When a stage stays slow, these take over after the stage's own lines, in a shuffled order.
  const PATIENCE_POOL = [
    'Still working on it…', 'Nothing is stuck. It just takes a moment…', 'Still here, still going…',
    'Your device is doing real work right now…', 'Taking its time, but moving…', 'Hang on a little longer…',
    'Slow and steady…', 'This part is quiet, but busy…', 'Still on it…', 'All good, just a bit slower here…',
    'Working through it…', 'Thanks for waiting…', 'Still crunching numbers…', 'Getting there…',
    'Phones are slower at this than computers. That is fine…', 'The tab is still working, even when it looks still…',
    'No need to do anything. It carries on by itself…', 'Every bit of this counts…', 'Still busy in the background…',
    'One moment more…', 'Doing the careful part…', 'Bear with it…', 'The model is big for a phone. Still going…',
    'Patience pays here: later steps are quicker…', 'Quietly working away…', 'Still making progress…',
    'Nearly through this part…', 'Keeping at it…', 'You can leave this open and do something else…',
    'Still turning over…', 'A little more time…', 'It will move on as soon as this part is done…',
    'Still in progress…', 'Your graphics chip is busy with this…', 'Hold tight, still working…',
    'Not frozen, just thinking…', 'Still adding things up…', 'Slower devices get there too…',
    'Steady progress…', 'Plenty of work happening behind the scenes…', 'Still preparing the next bit…',
    'It is fine to put the phone down for a minute…', 'This is normal for a first run…', 'Still chugging along…',
    'Things are moving, just slowly…', 'Almost through the slow part…', 'Thanks for lending your device…',
    'Still with you…', 'Working, working…', 'Each step teaches the model a little more…',
    'Taking a careful moment…', 'Still calculating…', 'A few more seconds, probably…', 'Going as fast as this device can…',
  ];
  const shuffled = (a) => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  let pool = shuffled(PATIENCE_POOL), poolN = 0;
  let patienceAt = Date.now(), patienceN = 0, curState = '';
  function patience(reset) {
    let el = $('#tab-patience');
    if (!el) { el = document.createElement('p'); el.id = 'tab-patience'; el.className = 'small mute'; el.setAttribute('aria-live', 'polite'); $('#tab-detail').after(el); }
    if (reset) { patienceAt = Date.now(); patienceN = 0; el.textContent = ''; return; }
    const list = PATIENCE[curState] || [];
    if (!running || !['Asking', 'Downloading', 'Training', 'Checking'].includes(curState)) return;
    if (Date.now() - patienceAt < (patienceN ? 4000 : 5000)) return;
    if (patienceN < list.length) el.textContent = list[patienceN];
    else { if (poolN >= pool.length) { pool = shuffled(PATIENCE_POOL); poolN = 0; } el.textContent = pool[poolN++]; }
    patienceN++;
    patienceAt = Date.now();
  }
  setInterval(() => patience(false), 1000);
  function setState(state, detail = '') {
    curState = state; patience(true);
    $('#tab-state').textContent = state; $('#tab-detail').textContent = detail;
    document.body.dataset.state = state.toLowerCase().split(' ')[0];
  }

  async function balance() {
    try {
      const r = await fetch('/api/whoami/' + encodeURIComponent(me.pub));
      const b = r.ok ? (await r.json()).stored_record.credits : 0;
      $('#tab-balance').textContent = fmt(b); return b;
    } catch (e) { return null; }
  }

  // Downloads are content-addressed: the signed task names each file by SHA-256. Order: this
  // browser's Cache Storage (by hash), then the fast link `src` (a storage link or /blobs/<sha>,
  // which the CDN caches), then the old endpoint `url`. Nothing is used unless its hash matches.
  const BLOB_CACHE = 'hive-blobs-v1', BLOB_LRU = 'hive_blob_lru';
  const BLOB_CAP = (document.documentElement.classList.contains('is-mobile') ? 96 : 256) * 1048576;
  const lru = () => { try { return JSON.parse(localStorage.getItem(BLOB_LRU)) || {}; } catch (e) { return {}; } };
  const saveLru = (m) => { try { localStorage.setItem(BLOB_LRU, JSON.stringify(m)); } catch (e) { } };
  async function cacheGet(want) {
    try {
      const c = await caches.open(BLOB_CACHE), hit = await c.match('/blobs/' + want);
      if (!hit) return null;
      const buf = await hit.arrayBuffer();
      if (await HiveID.sha256(buf) !== want) { await c.delete('/blobs/' + want); return null; }
      const m = lru(); m[want] = { t: Date.now(), n: buf.byteLength }; saveLru(m);
      return buf;
    } catch (e) { return null; }
  }
  async function cachePut(want, buf) {
    try {
      const c = await caches.open(BLOB_CACHE);
      await c.put('/blobs/' + want, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
      const m = lru(); m[want] = { t: Date.now(), n: buf.byteLength };
      const keys = Object.keys(m).sort((x, y) => m[x].t - m[y].t);
      let total = keys.reduce((n, k) => n + m[k].n, 0);
      for (const k of keys) { // least recently used first
        if (total <= BLOB_CAP) break;
        if (k === want) continue;
        await c.delete('/blobs/' + k); total -= m[k].n; delete m[k];
      }
      saveLru(m);
    } catch (e) { } // quota or private mode: just no cache
  }
  // One download with a running byte count, so the wait is visible. `dl` is shared by parallel downloads.
  async function download(url, want, dl) {
    const cross = /^https:\/\//.test(url);
    if (!cross && !url.startsWith('/')) throw new Error('unsupported download link');
    let got = 0, total = 0;
    try {
      const r = await fetch(url, cross ? { credentials: 'omit', mode: 'cors', referrerPolicy: 'no-referrer' } : {});
      if (!r.ok) throw new Error('download failed');
      total = Number(r.headers.get('content-length')) || 0;
      dl.total += total;
      const parts = [], rd = r.body.getReader();
      for (;;) {
        const { done, value } = await rd.read(); if (done) break;
        parts.push(value); got += value.length; dl.got += value.length; dl.show();
      }
      const buf = new Uint8Array(got); let o = 0;
      for (const p of parts) { buf.set(p, o); o += p.length; }
      if (await HiveID.sha256(buf.buffer) !== want) throw new Error('download did not match its published fingerprint; refusing it');
      return buf.buffer;
    } catch (e) { dl.got -= got; dl.total -= total; throw e; }
  }
  async function blob(ref, dl) {
    const want = ref.sha256, hit = await cacheGet(want);
    if (hit) return hit;
    let err = null;
    for (const u of [ref.src, ref.url]) {
      if (!u) continue;
      try { const buf = await download(u, want, dl); await cachePut(want, buf); return buf; } catch (e) { err = e; }
    }
    throw err || new Error('download failed');
  }
  const mb = (n) => (n / 1048576).toFixed(n < 10485760 ? 1 : 0) + ' MB';

  function blockedReason() {
    if (prefs.hidden === 'pause' && document.hidden) return 'tab is in the background';
    if (prefs.charger && battery && !battery.charging) return 'on battery';
    return null;
  }

  // Cheap "yes, this is working" feedback: pending credits, a tiny loss line, and the tab title.
  let lossPts = [];
  // Keep training while browsing: during training, links to other Hive pages open in a new
  // tab (leaving this page would stop the trainer), and other pages show a small status badge.
  const chan = ('BroadcastChannel' in self) ? new BroadcastChannel('hive-train') : null;
  const announce = (o) => { try { chan && chan.postMessage(o); } catch (e) { } };
  let lastAnnounce = null, otherTab = false;
  if (chan) chan.onmessage = (e) => {
    const m = e.data || {};
    if (m.ping && running && lastAnnounce) announce(lastAnnounce);
    if (!running && m.state === 'training') { // another tab is already the worker
      otherTab = true;
      $('#tab-detail').textContent = 'Your worker is already training in another tab. Starting here too would split the work.';
    }
  };
  document.addEventListener('click', (e) => {
    if (!running || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
    const a = e.target.closest('a[href]');
    if (!a || a.target || a.hasAttribute('download')) return;
    const u = new URL(a.href, location.href);
    if (u.origin !== location.origin || (u.pathname === location.pathname && u.hash)) return;
    e.preventDefault();
    showPage(u);
  });

  // While this tab trains, other Hive pages open on top of it (same tab, same address bar),
  // so training keeps going underneath. Going back to the Contribute page closes the view.
  const home = location.pathname + location.search;
  let view = null;
  function closeView() {
    if (!view) return;
    view.remove(); view = null;
    document.documentElement.style.overflow = '';
    document.title = homeTitle;
  }
  const homeTitle = document.title;
  function showPage(u, push = true) {
    if (u.pathname === location.pathname && !view) return;
    if (u.pathname === new URL(home, location.href).pathname) { closeView(); if (push) history.pushState({}, '', home); return; }
    if (!view) {
      view = document.createElement('div');
      view.className = 'tab-view';
      view.innerHTML = '<iframe title="Hive page"></iframe><a class="tab-view-pill" href="' + home + '">Training in this tab · back to it</a>';
      view.querySelector('.tab-view-pill').addEventListener('click', (ev) => { ev.preventDefault(); closeView(); history.pushState({}, '', home); });
      const fr = view.querySelector('iframe');
      fr.addEventListener('load', () => {
        let loc; try { loc = fr.contentWindow.location; } catch { return; }
        if (loc.pathname === new URL(home, location.href).pathname) { closeView(); history.replaceState({}, '', home); return; }
        document.title = fr.contentDocument.title;
        if (loc.href !== location.href) history.replaceState({}, '', loc.href);
        fr.contentDocument.addEventListener('click', (ev) => {  // links inside follow the same rule
          const a = ev.target.closest && ev.target.closest('a[href]');
          if (!a || a.target || ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
          const v = new URL(a.href, loc.href);
          if (v.origin !== location.origin) { ev.preventDefault(); window.open(v.href, '_blank', 'noopener'); }
          else if (v.pathname === new URL(home, location.href).pathname) { ev.preventDefault(); closeView(); history.pushState({}, '', home); }
        });
      });
      document.body.appendChild(view);
      document.documentElement.style.overflow = 'hidden';
    }
    view.querySelector('iframe').src = u.href;
    if (push) history.pushState({}, '', u.href);
  }
  window.addEventListener('popstate', () => {
    const u = new URL(location.href);
    if (u.pathname + u.search === home || u.pathname === new URL(home, location.href).pathname) closeView();
    else if (running || view) showPage(u, false);
  });
  window.addEventListener('beforeunload', (e) => { if (running) { e.preventDefault(); e.returnValue = ''; } }); // browser shows its own "Leave site?" warning

  function showEarning(task, f, loss) {
    announce(lastAnnounce = { state: 'training', title: task.title, pct: Math.round(f * 100), pending: task.credits * f });
    $('#tab-earn').hidden = false;
    $('#tab-pending').textContent = '+' + (task.credits * f).toFixed(3);
    $('#tab-pay').textContent = `of ${fmt(task.credits, 2)} for this piece · paid as soon as the server checks it`;
    document.title = `${Math.round(f * 100)}% · earning · Hive`;
    if (Number.isFinite(loss)) lossPts.push(loss);
    const c = $('#tab-spark'), g = c.getContext('2d'), w = c.width, h = c.height;
    g.clearRect(0, 0, w, h);
    if (lossPts.length < 2) return;
    $('#tab-err').textContent = `Model's error: ${lossPts[0].toFixed(2)} → ${lossPts[lossPts.length - 1].toFixed(2)}`;
    const lo = Math.min(...lossPts), hi = Math.max(...lossPts), span = hi - lo || 1;
    g.strokeStyle = getComputedStyle(document.body).getPropertyValue('--honey') || '#e8a317'; g.lineWidth = 2; g.beginPath();
    lossPts.forEach((v, i) => { const x = i / (lossPts.length - 1) * (w - 2) + 1, y = 2 + (hi - v) / span * (h - 4); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  }
  function showUsage(busy, be) {
    const pct = Math.round(Math.min(1, busy) * 100), chip = be === 'cpu' ? 'Processor' : 'Graphics chip';
    $('#tab-use').hidden = false;
    $('#tab-use-bar').style.width = pct + '%';
    $('#tab-use-text').textContent = `${chip}: busy ${pct}% of the time · processor: about 1 core, only between steps`;
  }
  function resetEarning() { lossPts = []; $('#tab-err').textContent = "How wrong the model's guesses are"; document.title = 'Help in this tab · Hive'; }

  // ---------- the training engine (a Web Worker) ----------
  // Loaded in the background as soon as the page is idle, so Start goes straight to work.
  // If it crashes, loses its graphics chip, or stops answering, a fresh one takes over.
  let stopNote = null, engine = null, handler = null, lastHeard = Date.now(), lastTick = Date.now(), restarts = [];
  const RESTART = () => Object.assign(new Error('the training engine restarted'), { restart: true });
  const engineLabel = (b) => ({ webgpu: 'your graphics chip (WebGPU)', webgl: 'your graphics chip (WebGL)', cpu: 'your processor only (slowest; image models only)' }[b] || b || 'not available in this browser');
  function bootEngine() {
    if (engine) return engine.ready;
    const w = new Worker('/js/tabworker.js'), e = { worker: w, backend: null }, t0 = performance.now();
    engine = e; worker = w; lastHeard = Date.now();
    e.ready = new Promise((res) => { e.resolve = res; });
    $('#tab-engine').textContent = 'getting ready in the background…';
    w.onmessage = (ev) => {
      if (engine !== e) return;
      lastHeard = Date.now();
      const m = ev.data;
      if (m.type === 'pong') return;
      if (m.type === 'ready') {
        backend = e.backend = m.backend; e.verified = backend === 'cpu' || (!SMALL && m.verified !== false) || (checkedAfterTrouble && backend === 'webgl'); // phones: checked only if trouble shows up
        try { if (backend && !FORCED) localStorage.setItem('hive_backend_ok', backend); } catch (err) { }
        w.postMessage({ type: 'intensity', value: prefs.intensity });
        if (running && blockedReason()) w.postMessage({ type: 'pause', value: true });
        $('#tab-engine').textContent = engineLabel(backend);
        log(`training engine ready: ${engineLabel(backend)} · ${((performance.now() - t0) / 1000).toFixed(1)}s`);
        e.resolve(backend); return;
      }
      if (m.type === 'note') { log(m.message); return; }
      if (m.type === 'verified') { e.verified = m.ok; if (e.onverified) e.onverified(m); return; }
      if (m.type === 'lost') { restartEngine('Your graphics chip reset'); return; }
      if (m.type === 'warm') { log(`graphics chip prepared for this model while downloading · ${m.seconds.toFixed(1)}s`); return; }
      if (m.type === 'stage' && !e.backend) { $('#tab-engine').textContent = m.message; return; }
      if (handler) handler(m);
    };
    const crashed = (ev) => { if (ev && ev.preventDefault) ev.preventDefault(); restartEngine('The training engine stopped unexpectedly'); };
    w.onerror = crashed; w.onmessageerror = crashed;
    // After a restart, reuse the backend that already passed its check.
    w.postMessage({ type: 'init', backend: FORCED || backend || REMEMBERED, small: SMALL });
    return e.ready;
  }
  function restartEngine(reason) {
    const old = engine; if (!old) return;
    engine = null; worker = null;
    try { old.worker.terminate(); } catch (e) { }
    old.resolve(null);
    const h = handler; handler = null;
    const now = Date.now(); restarts = restarts.filter(t => now - t < 600000); restarts.push(now);
    if (restarts.length >= 4) {
      log(`${reason}. It has restarted several times in a few minutes, so it's taking a break.`, 'bad');
      if (h) h({ type: 'restart' });
      stop(); markLive(false);
      stopNote = 'The training engine kept stopping on this device. Press Start training to try again, maybe with a lower share of time.';
      setState('Stopped', stopNote);
      return;
    }
    if (micro !== 1) micro = micro ? Math.max(1, micro >> 1) : 4; // smaller pieces use less memory
    log(`${reason}, so a fresh one started by itself and carries on (pieces of ${micro}).`);
    if (h) h({ type: 'restart' });
    if (running) bootEngine();
  }
  // Watchdog: ping the engine; if it hasn't said anything for minutes while it should be
  // working, replace it. (A frozen background page doesn't count: timers stop there too.)
  setInterval(() => {
    const now = Date.now();
    if (now - lastTick > 30000) lastHeard = now; // the page itself was asleep
    lastTick = now;
    if (!engine || !running) { lastHeard = now; return; }
    engine.worker.postMessage({ type: 'ping' });
    if (now - lastHeard > (SMALL ? 300000 : 180000)) restartEngine('The training engine stopped answering');
  }, 15000);

  // Phones skip the up-front graphics check (it takes minutes on some). If a piece then comes
  // back wrong, run the check once; if the chip really miscalculates, use the processor instead.
  let checkedAfterTrouble = false;
  async function checkEngineAfterTrouble() {
    const e = engine;
    if (!e || e.verified || checkedAfterTrouble || backend === 'cpu') return;
    checkedAfterTrouble = true;
    setState('Checking', 'making sure your graphics chip calculates correctly');
    const m = await new Promise((res) => { e.onverified = res; e.worker.postMessage({ type: 'verify' }); });
    if (m.ok) { log('Your graphics chip checked out fine.'); e.verified = true; return; }
    log(`Your graphics chip's results didn't match the expected ones (${m.got}), so this tab uses your processor from now on.`, 'bad');
    try { localStorage.setItem('hive_backend_ok', 'cpu'); } catch (err) { }
    engine = null; worker = null; try { e.worker.terminate(); } catch (err) { }
    backend = 'cpu';
    if (running) bootEngine();
  }

  if (params.has('debug')) window.__hiveTab = { crash: () => engine && engine.worker.onerror(new Event('error')), hang: () => { lastHeard = 0; } };

  // The server sizes each piece to this device (its measured speed from earlier pieces), so the
  // estimate comes from the server until this piece's own steps give a better one.
  function pieceSize(task) {
    if (!task.steps) return '';
    return ` · ${task.steps} steps, ` + (task.speed_measured && task.eta_s ? `about ${fmtSecs(task.eta_s)} on this device` : 'first piece here: measuring this device\'s speed');
  }
  function fmtSecs(s) { return s >= 90 ? `${Math.round(s / 60)} min` : `${Math.max(1, Math.round(s))}s`; }
  function secsToGo(task, f, elapsed) {
    const measured = elapsed / f - elapsed;  // from this piece's steps so far
    if (f >= 0.15 || !task.speed_measured || !task.eta_s) return measured;
    return Math.max(1, task.eta_s * (1 - f) * (1 - f / 0.15) + measured * (f / 0.15));  // early steps are noisy: lean on the server's estimate
  }

  function trainInWorker(task, weights, shard) {
    return new Promise((resolve, reject) => {
      handler = (m) => {
        if (m.type === 'restart') { handler = null; reject(RESTART()); return; }
        if (m.type === 'stage') { $('#tab-detail').textContent = m.message; patience(true); return; }
        if (m.type === 'usage') { showUsage(m.busy, m.backend); return; }
        if (m.type === 'progress') {
          if (m.step <= 2) $('#tab-detail').textContent = task.title;
          patience(true);
          const f = m.step / m.of;
          $('#tab-bar').style.width = (100 * f) + '%';
          $('#tab-progress').textContent = `step ${m.step} of ${m.of} · ${Math.round(m.elapsed)}s` + (f < 1 ? ` · about ${fmtSecs(secsToGo(task, f, m.elapsed))} to go` : '');
          showEarning(task, f, m.loss);
        } else if (m.type === 'done') { handler = null; resolve(m); }
        else if (m.type === 'error') {
          handler = null;
          if (/context|lost|webgl|gpu|memory/i.test(m.message) && m.message !== 'stopped') { restartEngine('Your graphics chip ran into trouble'); reject(RESTART()); }
          else reject(new Error(m.message));
        }
      };
      engine.worker.postMessage({ type: 'train', task, weights, shard, micro }, [weights, shard]);
    });
  }

  async function loop() {
    let backoff = 5;
    while (running) {
      try {
        const why = blockedReason();
        if (why) { setState('Waiting', why); if (worker) worker.postMessage({ type: 'pause', value: true }); await sleep(2000); continue; }
        setState('Asking', 'asking the server for a piece of work');
        // The engine keeps getting ready (if it isn't yet) while we ask for work and download.
        const ready = bootEngine(), eng = engine;
        const be = backend || FORCED || REMEMBERED || 'webgl';
        const hi = await HiveID.signedFetch('/api/worker/hello', { offer: { cores: Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)), ram_gb: 1, gpu: be !== 'cpu', client: 'tab' }, ref: localStorage.getItem('hive_ref') || undefined });
        showInvites(hi);
        const r = await HiveID.signedFetch('/api/worker/task', { ram_gb: 1.5, archs: be === 'cpu' ? ['small-cnn'] : [], sizing: 1 }); // we run task.steps
        if (!r.task) { setState('Waiting', r.reason || 'no work right now'); await sleep((r.retry_in || 60) * 1000); continue; }
        if (!await HiveID.verifyServer(serverPub, r.task, r.sig)) throw new Error('task signature invalid; refusing it');
        const task = JSON.parse(r.task);
        current = task;
        $('#tab-job').innerHTML = `<a href="/model.html?id=${encodeURIComponent(task.job_id)}">${esc(task.title)}</a> · round ${task.round} · worth ${fmt(task.credits, 2)} credits` + pieceSize(task);
        setState('Downloading', task.title);
        const dl = { got: 0, total: 0, show() { setState('Downloading', `the model and a slice of its data · ${mb(this.got)}${this.total ? ' of ' + mb(this.total) : ''}`); if (this.total) $('#tab-bar').style.width = (100 * this.got / this.total) + '%'; } };
        const t0 = performance.now();
        const files = Promise.all([blob(task.weights, dl), blob(task.shard, dl)]);
        files.catch(() => { });
        // While the files download, the engine prepares the graphics chip for this exact model.
        ready.then((b) => { if (running && engine === eng && b && b !== 'cpu') eng.worker.postMessage({ type: 'warm', recipe: task.recipe, kind: task.data_kind, micro }); });
        const [w, s] = await files;
        log(`downloaded ${mb(dl.got)} and checked both fingerprints · ${((performance.now() - t0) / 1000).toFixed(1)}s`);
        if (!engine || !engine.backend) { setState('Training', 'getting started · the training engine is almost ready'); }
        await ready;
        if (!running) continue;
        if (engine !== eng || !engine.backend) throw RESTART();
        $('#tab-bar').style.width = '0';
        setState('Training', 'getting started');
        log(`training ${task.title}, round ${task.round}`);
        engine.worker.postMessage({ type: 'pause', value: false });
        resetEarning();
        const out = await trainInWorker(task, w, s);
        setState('Checking', 'the server is checking your work');
        document.title = 'Checking · Hive';
        const res = await HiveID.signedFetch('/api/worker/submit/' + task.task_id, new Uint8Array(out.delta), { 'X-Hive-Meta': JSON.stringify(out.result) }, 180); // keep finished work through a server restart
        $('#tab-balance').textContent = fmt(res.balance);
        if (res.skipped) {  // the round finished (or the project paused) first: no penalty, just take a new piece
          log(res.reason); $('#tab-pending').textContent = ''; $('#tab-pay').textContent = '';
        } else if (res.accepted) {
          announce({ state: 'paid', credits: res.credits });
          stats.done++; stats.earned += res.credits; log(`+${fmt(res.credits, 2)} credits · ${res.reason}`, 'ok');
          // A few clean pieces in a row: forget an old crash so the tab goes back to full-size pieces.
          if (crashes && stats.done % 3 === 0) { crashes--; micro = crashes >= 2 ? 1 : crashes === 1 ? 2 : SMALL ? 4 : 0; try { localStorage.setItem('hive_tab_crashes', crashes); } catch (e) { } }
          for (const id of ['#tab-balance', '#tab-earned']) { const el = $(id); el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop'); }
          $('#tab-pending').textContent = '+' + fmt(res.credits, 2) + ' paid'; $('#tab-pay').textContent = 'added to your credits';
          appNudge();
        } else { log(`not accepted: ${res.reason}`, 'bad'); $('#tab-pending').textContent = 'not paid'; $('#tab-pay').textContent = res.reason; await checkEngineAfterTrouble(); }
        resetEarning();
        $('#tab-done').textContent = stats.done; $('#tab-earned').textContent = fmt(stats.earned, 2);
        $('#tab-bar').style.width = '0'; $('#tab-progress').textContent = '';
        backoff = 5;
      } catch (e) {
        if (!running) break;
        if (e.restart) { setState('Starting', 'a fresh training engine is taking over'); await sleep(1000); continue; }
        log('problem: ' + e.message, 'bad'); setState('Problem', e.message);
        if (/invalid numbers/.test(e.message)) { await checkEngineAfterTrouble(); continue; }
        await sleep(backoff * 1000); backoff = Math.min(backoff * 2, 300);
      }
    }
    current = null;
    markLive(false);
    setState('Stopped', stopNote || 'press Start training to begin'); stopNote = null; announce({ state: 'stopped' }); resetEarning(); $('#tab-earn').hidden = true; $('#tab-use').hidden = true;
  }

  // Phones: smaller pieces per step. If the tab vanished mid-training last time (the browser
  // usually does that when it runs out of memory), go smaller still.
  const SMALL = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform))
    || (navigator.deviceMemory && navigator.deviceMemory <= 4);
  let crashes = 0, crashedLastTime = false, crashTimes = [];
  try {
    crashes = +localStorage.getItem('hive_tab_crashes') || 0;
    crashTimes = JSON.parse(localStorage.getItem('hive_tab_crash_times') || '[]').filter(t => Date.now() - t < 600000);
    if (localStorage.getItem('hive_tab_live')) {
      crashedLastTime = true; crashes++; crashTimes.push(Date.now());
      localStorage.setItem('hive_tab_crashes', crashes); localStorage.removeItem('hive_tab_live');
    }
    localStorage.setItem('hive_tab_crash_times', JSON.stringify(crashTimes));
  } catch (e) { }
  // Restart by itself after a crash, unless it keeps crashing (4 times in 10 minutes).
  const crashLoop = crashTimes.length >= 4;
  if (!SMALL) crashes = Math.min(crashes, 1); // computers rarely need this; don't slow them down for good
  let micro = crashes >= 2 ? 1 : crashes === 1 ? 2 : SMALL ? 4 : 0;
  const markLive = (on) => { try { on ? localStorage.setItem('hive_tab_live', Date.now()) : localStorage.removeItem('hive_tab_live'); } catch (e) { } };
  window.addEventListener('pagehide', () => markLive(false));

  // After this tab has done some real work, and only on a computer (phones have no app),
  // mention that the app is quicker. Once, and it can be dismissed.
  function appNudge() {
    if (SMALL || document.documentElement.classList.contains('is-mobile') || $('#app-nudge')) return;
    try { if (localStorage.getItem('hive_app_nudge') === 'no') return; } catch (e) { }
    const el = document.createElement('div');
    el.id = 'app-nudge'; el.className = 'card app-nudge';
    el.innerHTML = '<h3 style="margin-top:0">Nice, that\'s your first piece of work done.</h3><p>If you want to help more: the app does the same work several times faster, because it can use your graphics chip, and it keeps going when this tab is closed. It only uses what you allow and pauses when you need the computer.</p>'
      + '<div class="actions"><a class="btn btn-primary" href="/download.html" target="_blank" rel="noopener">Get the app</a> <button class="btn" type="button">Keep using this tab</button></div>';
    el.querySelector('button').onclick = () => { el.remove(); try { localStorage.setItem('hive_app_nudge', 'no'); } catch (e) { } };
    $('.engine').after(el);
  }

  async function start() {
    if (running) return;
    running = true; restarts = [];
    markLive(true);
    if (crashedLastTime && crashes) log(`This tab closed by itself last time (usually the browser running out of memory), so it now trains in smaller pieces (${micro} at a time).`);
    $('#tab-start').textContent = 'Stop'; $('#tab-start').classList.add('on');
    bootEngine(); // usually already loaded in the background
    loop();
  }
  function stop() {
    running = false;
    $('#tab-start').textContent = 'Start training'; $('#tab-start').classList.remove('on');
    if (worker) worker.postMessage({ type: 'stop' });
  }

  // ---------- credits: donate + train your own ----------
  const PRESETS = {
    'story-small': { label: 'Story writer, small (3M parameters)', recipe: { arch: 'tiny-gpt', config: { n_layer: 4, n_head: 4, n_embd: 256, block_size: 256 }, train: { lr: 1e-3, batch_size: 16, local_steps: 100, rounds: 100, updates_per_round: 4 } }, kind: 'text' },
    'story-medium': { label: 'Story writer, medium (10M parameters)', recipe: { arch: 'tiny-gpt', config: { n_layer: 6, n_head: 6, n_embd: 384, block_size: 256 }, train: { lr: 6e-4, batch_size: 16, local_steps: 100, rounds: 200, updates_per_round: 6 } }, kind: 'text' },
    'image-small': { label: 'Image classifier (0.4M parameters)', recipe: { arch: 'small-cnn', config: { channels: 1, size: 28, classes: 10, width: 32 }, train: { lr: 1e-3, batch_size: 64, local_steps: 60, rounds: 40, updates_per_round: 3 } }, kind: 'image' },
  };
  let catalog = null;
  async function setupVotes(jobs) {
    const cs = jobs.filter(j => j.kind !== 'ops' && ['running', 'review', 'paused'].includes(j.status));
    $('#vote-list').innerHTML = cs.length ? cs.map(j => `<li><span><a href="/model.html?id=${encodeURIComponent(j.id)}">${esc(j.title)}</a><br><span class="small mute">${j.credits_left > 0 ? `${fmt(j.credits_left)} credits left · trains first` : `<span data-votes="${esc(j.id)}">${j.votes || 0}</span> votes${j.share != null ? ` · ${Math.round(j.share * 100)}% of vote-shared computers` : ""}`}</span></span><button class="btn btn-small" type="button" data-vote="${esc(j.id)}">Vote</button></li>`).join('') : '<li class="mute">No projects right now.</li>';
    const vote = async (id, msgEl) => {
      try {
        const r = await HiveID.signedFetch('/api/vote', { job: id });
        document.querySelectorAll(`[data-votes="${CSS.escape(id)}"]`).forEach(x => x.textContent = r.votes);
        document.querySelectorAll(`[data-vote="${CSS.escape(id)}"]`).forEach(x => x.textContent = r.voted ? 'Voted' : 'Vote');
        msgEl.textContent = '';
      } catch (err) { msgEl.textContent = err.message; }
    };
    const dlg = $('#vote-dlg');
    $('#vote-list').onclick = async (e) => {
      const a = e.target.closest('a[href^="/model.html"]');
      if (a && dlg && dlg.showModal) { // quick look first; "Full details" goes to the model page
        e.preventDefault();
        const j = cs.find(x => '/model.html?id=' + encodeURIComponent(x.id) === a.getAttribute('href'));
        if (!j) return;
        const p = Hive.progress(j), r = j.recipe || {};
        $('#vd-title').textContent = j.title;
        $('#vd-purpose').textContent = j.purpose || '';
        $('#vd-facts').innerHTML = [
          ['Status', j.status], ['Progress', `round ${p.round} of ${p.total}`], ['Dataset', r.dataset],
          ['Size', j.params ? Hive.compact(j.params) + ' parameters' : r.arch], ['Votes', `<span data-votes="${esc(j.id)}">${j.votes || 0}</span>`]
        ].map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${k === 'Votes' ? v : esc(v)}</dd></div>`).join('');
        $('#vd-vote').dataset.vote = j.id; $('#vd-vote').textContent = document.querySelector(`#vote-list [data-vote="${CSS.escape(j.id)}"]`).textContent;
        $('#vd-full').href = a.getAttribute('href');
        $('#vd-msg').textContent = '';
        dlg.showModal();
        return;
      }
      const b = e.target.closest('[data-vote]'); if (b) vote(b.dataset.vote, $('#vote-msg'));
    };
    if (dlg) {
      $('#vd-vote').onclick = () => vote($('#vd-vote').dataset.vote, $('#vd-msg'));
      $('#vd-close').onclick = () => dlg.close();
      dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); }); // click outside closes
    }
  }
  async function setupMoney() {
    try {
      const c = await (await fetch('/api/config')).json();
      if (c && c.support_url && /^https:\/\//.test(c.support_url)) {
        const a = document.createElement('a');
        a.className = 'btn btn-small'; a.href = c.support_url; a.rel = 'noopener noreferrer'; a.target = '_blank'; a.textContent = 'Support Hive';
        $('#don-money-text').textContent = "Helps pay for the server. The payment processor handles it; Hive never sees your payment details. Money doesn't buy credits.";
        $('#don-money').appendChild(a);
      }
    } catch (e) { /* stays "coming soon" */ }
  }

  async function setupCredits() {
    setupMoney();
    catalog = await (await fetch('/api/catalog')).json();
    const jobs = await (await fetch('/api/jobs')).json();
    setupVotes(jobs);
    $('#don-target').innerHTML = jobs.filter(j => j.status === 'running' && j.kind !== 'ops').map(j => `<option value="${esc(j.id)}">${esc(j.title)}</option>`).join('');
    $('#own-preset').innerHTML = Object.entries(PRESETS).map(([k, p]) => `<option value="${k}">${esc(p.label)}</option>`).join('');
    const fillDatasets = () => {
      const kind = PRESETS[$('#own-preset').value].kind;
      $('#own-dataset').innerHTML = catalog.datasets.filter(d => d.kind === kind).map(d => `<option value="${esc(d.id)}">${esc(d.name)}</option>`).join('');
      estimate();
    };
    $('#own-preset').onchange = fillDatasets; $('#own-dataset').onchange = estimate;
    fillDatasets();
  }
  function ownRecipe() { const p = PRESETS[$('#own-preset').value]; return { ...structuredClone(p.recipe), dataset: $('#own-dataset').value }; }
  async function estimate() {
    const r = await fetch('/api/estimate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ownRecipe()) });
    const e = await r.json();
    $('#own-cost').textContent = r.ok ? `Costs ${fmt(e.cost)} credits · needs ${fmt(e.memory_mb / 1024)} GB per helper` : (e.detail || 'not valid');
  }
  async function propose(ev) {
    ev.preventDefault();
    const msg = $('#own-msg'); msg.textContent = 'Sending…';
    try {
      const j = await HiveID.signedFetch('/api/propose/model', { title: $('#own-title').value, purpose: $('#own-purpose').value, recipe: ownRecipe() });
      let job = j;
      // The automated checks run in the background (usually under a minute): follow them.
      if (job.status === 'checking') {
        msg.textContent = 'Running the automated checks…';
        for (let i = 0; i < 60 && job.status === 'checking'; i++) {
          await sleep(3000);
          try { const r = await fetch('/api/jobs/' + encodeURIComponent(j.id)); if (r.ok) job = { ...job, ...(await r.json()) }; } catch (e) { }
        }
      }
      showProposal(msg, { ...job, id: job.id || j.id });
      balance();
    } catch (e) { msg.textContent = e.message; }
  }
  function showProposal(msg, j) {
    const page = `<a href="/model.html?id=${encodeURIComponent(j.id)}">its public page</a>`;
    const checks = Array.isArray(j.checks) ? j.checks : [];
    const list = checks.length ? '<ul class="small own-checks">' + checks.map(c => `<li>${esc(c.name)}: ${c.ok ? 'passed' : 'did not pass'}${c.detail ? ' · ' + esc(c.detail) : ''}</li>`).join('') + '</ul>' : '';
    if (j.status === 'running') msg.innerHTML = `All checks passed — it's training now. You can follow it on ${page}.` + list;
    else if (j.status === 'rejected') {
      const bad = checks.filter(c => !c.ok);
      const why = bad.length ? bad.map(c => esc(c.name) + (c.detail ? ` (${esc(c.detail)})` : '')).join(', ') : 'one of the automated checks';
      msg.innerHTML = `It didn't start: ${why} didn't pass. Your credits were refunded, so you can adjust it and try again.` + list;
    } else if (j.status === 'checking') msg.innerHTML = `The automated checks are taking longer than usual. They carry on without this page; see ${page} for the result.` + list;
    else msg.innerHTML = `A person will take a quick look (one of the automated checks couldn't finish). Your credits are held until then and refunded if it isn't approved. It's on ${page}.` + list;
  }
  async function donate(ev) {
    ev.preventDefault();
    const msg = $('#don-msg'); msg.textContent = 'Sending…';
    try {
      const r = await HiveID.signedFetch('/api/donate', { target: $('#don-target').value, amount: Number($('#don-amount').value) });
      msg.textContent = 'Thank you. Donated.'; $('#tab-balance').textContent = fmt(r.balance);
    } catch (e) { msg.textContent = e.message; }
  }

  function showInvites(hi) {
    if (!hi || hi.referrals == null) return;
    const left = hi.referral_cap - hi.referrals;
    $('#inv-count').textContent = hi.referrals
      ? `${hi.referrals} friend${hi.referrals === 1 ? '' : 's'} joined through you so far` + (left > 0 ? '.' : ' (that\'s the most that earn a bonus — thank you!).')
      : '';
    if (hi.invited_progress != null)
      $('#inv-mine').textContent = `You joined through a friend: ${Math.round(hi.invited_progress * 100)}% of the way to your ${fmt(hi.referral_bonus)}-credit bonus (and theirs).`;
  }

  async function init() {
    // Load the training engine in the background now, so pressing Start goes straight to work.
    if (!crashLoop) (window.requestIdleCallback || ((f) => setTimeout(f, 300)))(() => { try { bootEngine(); } catch (e) { } }, { timeout: 1500 });
    else $('#tab-engine').textContent = 'starts when you press Start training';
    try {
      if (!HiveID.supported()) throw new Error('unsupported');
      me = await HiveID.identity();
    } catch (e) {
      console.error('hive identity', e);
      setState('Not supported', 'This browser cannot store keys for this site (private browsing may block it). Try a normal window in a current browser, or download the app.');
      $('#tab-start').disabled = true; return;
    }
    $('#tab-fp').textContent = me.fp;
    $('#tab-pub').textContent = me.pub;
    let site = 'https://thehivenet.web.app';
    try { site = (await (await fetch('/api/config')).json()).public_url || site; } catch (e) { }
    const link = site + '/?ref=' + await Hive.refCode(me.pub);
    $('#inv-link').value = link;
    $('#inv-copy').onclick = async () => { try { await navigator.clipboard.writeText(link); $('#inv-copy').textContent = 'Copied'; } catch (e) { $('#inv-link').select(); } };
    serverPub = await HiveID.kv('server_pub');
    const st = await (await fetch('/api/stats')).json();
    if (!serverPub) serverPub = await HiveID.kv('server_pub', st.server_key); // trust on first use, then pinned
    balance();
    setupCredits().catch(() => { });
    const inten = $('#tab-intensity');
    inten.value = Math.round(prefs.intensity * 100); $('#tab-intensity-v').textContent = inten.value + '%';
    $('#tab-rec').onclick = () => { inten.value = RECOMMENDED * 100; inten.oninput(); };
    inten.oninput = () => { prefs.intensity = inten.value / 100; $('#tab-intensity-v').textContent = inten.value + '%'; savePrefs(); worker && worker.postMessage({ type: 'intensity', value: prefs.intensity }); };
    $('#tab-hidden').checked = prefs.hidden === 'pause';
    $('#tab-hidden').onchange = (e) => { prefs.hidden = e.target.checked ? 'pause' : 'run'; savePrefs(); };
    if (navigator.getBattery) { battery = await navigator.getBattery().catch(() => null); }
    if (battery) { $('#tab-charger-row').hidden = false; $('#tab-charger').checked = prefs.charger; $('#tab-charger').onchange = (e) => { prefs.charger = e.target.checked; savePrefs(); }; }
    $('#tab-start').onclick = () => running ? stop() : start();
    $('#own-form').onsubmit = propose; $('#don-form').onsubmit = donate;
    $('#don-max').onclick = async () => {
      try {
        const r = (await (await fetch('/api/whoami/' + encodeURIComponent(me.pub))).json()).stored_record;
        const free = Math.floor(Math.max(0, r.credits - (r.bonus_locked || 0)) * 10) / 10;
        $('#don-amount').value = free;
        $('#don-msg').textContent = free > 0 ? `${free} credits is everything you can donate (the starting bonus stays for your own model).` : 'Nothing to donate yet: earned credits show up after accepted work.';
      } catch (e) { $('#don-msg').textContent = 'Nothing to donate yet.'; }
    };
    document.addEventListener('visibilitychange', () => { if (worker && running) worker.postMessage({ type: 'pause', value: !!blockedReason() }); });
    setState('Stopped', 'press Start training to begin');
    if (crashedLastTime && crashLoop) {
      setState('Stopped', 'This tab closed by itself a few times in the last few minutes, so it is waiting for you. Press Start training to try again; a lower share of time can help.');
    } else if (crashedLastTime || AUTO_START) {
      announce({ ping: true }); await sleep(400); // don't start a second worker if another tab is training
      if (otherTab) return;
      if (crashedLastTime) log('This tab closed by itself while training, so it started again on its own.');
      start();
    }
  }
  init();
}
