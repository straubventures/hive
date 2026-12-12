/* Hive site helpers: nav, fetch, escaping, formatting. No tracking, no cookies. */
(function () {
  "use strict";
  const H = (window.Hive = {});

  H.esc = (v) =>
    String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  H.$ = (s, el) => (el || document).querySelector(s);

  // Invite links (?ref=code): remembered in this browser only, sent once when you start helping.
  try {
    const ref = new URLSearchParams(location.search).get("ref");
    if (ref && /^[0-9a-f]{10}$/.test(ref) && !localStorage.getItem("hive_ref")) localStorage.setItem("hive_ref", ref);
  } catch (e) { /* storage blocked */ }
  // Small badge on other Hive pages while a Hive tab is training.
  if ("BroadcastChannel" in window && !/\/contribute\.html$/.test(location.pathname)) {
    const ch = new BroadcastChannel("hive-train");
    let el = null, timer = null;
    ch.onmessage = (e) => {
      const m = e.data || {};
      if (!el) {
        el = document.createElement("a");
        el.href = "/contribute.html"; el.target = "_blank"; el.setAttribute("aria-live", "polite");
        el.style.cssText = "position:fixed;right:14px;bottom:14px;z-index:50;padding:9px 14px;border-radius:99px;background:#16130c;color:#ffd23f;font:600 14px/1.2 system-ui,sans-serif;text-decoration:none;box-shadow:0 6px 20px rgba(0,0,0,.35)";
        document.body.appendChild(el);
      }
      if (m.state === "stopped") { el.remove(); el = null; return; }
      el.textContent = m.state === "paid" ? `Your Hive tab just earned +${(+m.credits).toFixed(2)} credits` : `Training in your Hive tab · ${m.pct}% · +${(+m.pending).toFixed(3)} credits`;
      clearTimeout(timer); timer = setTimeout(() => { if (el) { el.remove(); el = null; } }, 120000); // hide if that tab goes quiet
    };
  }
  H.refCode = async (pub) => {
    const h = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode("ref:" + pub)));
    return Array.from(h, (b) => b.toString(16).padStart(2, "0")).join("").slice(0, 10);
  };

  H.api = async (path, opts = {}) => {
    const o = Object.assign({ headers: {} }, opts);
    if (o.json !== undefined) {
      o.method = o.method || "POST";
      o.headers["Content-Type"] = "application/json";
      o.body = JSON.stringify(o.json);
      delete o.json;
    }
    const r = await fetch(path, o);
    let data = null;
    try { data = await r.json(); } catch (e) { /* empty body */ }
    if (!r.ok) {
      const msg = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : r.status + " " + r.statusText;
      const err = new Error(msg);
      err.status = r.status;
      throw err;
    }
    return data;
  };

  const nf = new Intl.NumberFormat("en-US");
  H.num = (n) => (n == null || isNaN(n) ? "–" : nf.format(Math.round(n)));
  H.credits = (n) => (n == null || isNaN(n) ? "–" : new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(n));
  H.pflops = (flops) => {
    const p = (flops || 0) / 1e15;
    if (p === 0) return "0";
    if (p < 0.01) return "<0.01";
    return p < 10 ? p.toFixed(2) : nf.format(Math.round(p));
  };
  H.compact = (n) => {
    if (n == null) return "–";
    if (n >= 1e9) return (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + "K";
    return String(n);
  };
  H.bytes = (b) => {
    if (b == null) return "–";
    const u = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (b >= 1000 && i < u.length - 1) { b /= 1000; i++; }
    return (i ? b.toFixed(b < 10 ? 1 : 0) : b) + " " + u[i];
  };
  H.mb = (m) => (m == null ? "–" : m >= 1024 ? (m / 1024).toFixed(1) + " GB" : Math.round(m) + " MB");
  H.loss = (v) => (v == null ? "–" : Number(v).toFixed(3));
  H.ago = (t) => {
    if (!t) return "–";
    const s = Math.round(Date.now() / 1000 - t);
    const fut = s < 0, a = Math.abs(s);
    let out;
    if (a < 45) out = "just now";
    else if (a < 3600) out = Math.round(a / 60) + " min";
    else if (a < 86400) out = Math.round(a / 3600) + " h";
    else if (a < 86400 * 30) out = Math.round(a / 86400) + (Math.round(a / 86400) === 1 ? " day" : " days");
    else return new Date(t * 1000).toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
    if (out === "just now") return out;
    return fut ? "in " + out : out + " ago";
  };
  H.date = (t) => (t ? new Date(t * 1000).toLocaleString("en-US", { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "–");

  const STATUS = { running: "Training", review: "In review", paused: "Paused", done: "Finished", flagged: "Paused by flags",
    rejected: "Rejected", approved: "Approved", notice: "Public notice", accepted: "Accepted", blocked: "Blocked", open: "Open", resolved: "Resolved" };
  H.statusLabel = (s) => STATUS[s] || s || "–";
  H.tag = (s) => `<span class="tag st-${H.esc(s)}">${H.esc(H.statusLabel(s))}</span>`;

  H.progress = (j) => {
    const total = (j.recipe && j.recipe.train && j.recipe.train.rounds) || 0;
    const r = j.round || 0;
    return { round: r, total, pct: total ? Math.min(100, (r / total) * 100) : 0 };
  };
  H.bar = (j) => {
    const p = H.progress(j);
    return `<div class="bar-label"><span>Round ${H.num(p.round)} of ${H.num(p.total)}</span><span>${p.pct.toFixed(p.pct < 10 ? 1 : 0)}%</span></div>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="${p.total}" aria-valuenow="${p.round}" aria-label="Training progress"><i style="width:${p.pct}%"></i></div>`;
  };
  H.proposer = (p, kind) => (kind === "ops" ? "Network operations" : !p || p === "Hive Commons" ? "Hive Commons" : p);
  H.kindLabel = (k) => ({ ops: "Network operations", commons: "Hive Commons", member: "Member model" }[k] || k || "");
  H.votes = (n) => `${H.num(n || 0)} vote${n === 1 ? "" : "s"}`;
  // Model card used on the home page and the registry.
  H.card = (j) => `
      <a class="model" href="/model.html?id=${encodeURIComponent(j.id)}">
        <div class="top"><h3>${H.esc(j.title)}</h3>${H.tag(j.status)}</div>
        <p>${H.esc(j.purpose)}</p>
        <div class="meta">
          <span><b>${H.esc(j.recipe && j.recipe.arch)}</b></span>
          <span><b>${H.compact(j.params)}</b> params</span>
          <span>loss <b>${H.loss(j.val_loss)}</b></span>
          <span><b>${H.num(j.contributors)}</b> contributors</span>
        </div>
        <div class="meta"><span>by <b>${H.esc(H.proposer(j.proposer, j.kind))}</b></span>${j.kind === "commons" ? `<span><b>${H.votes(j.votes)}</b></span>` : ""}<span>${H.esc(H.ago(j.created))}</span></div>
        ${H.bar(j)}
      </a>`;

  H.fail = (el, err) => {
    if (el) el.innerHTML = `<p class="alert">Couldn't load this: ${H.esc(err && err.message ? err.message : err)}</p>`;
  };

  H.copy = async (text, btn) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const t = document.createElement("textarea");
      t.value = text; document.body.appendChild(t); t.select();
      try { document.execCommand("copy"); } catch (e2) { /* ignore */ }
      t.remove();
    }
    if (btn) { const o = btn.textContent; btn.textContent = "Copied"; setTimeout(() => (btn.textContent = o), 1500); }
  };

  // Nav: mobile toggle, current page, host-aware commands.
  document.addEventListener("DOMContentLoaded", () => {
    const btn = H.$(".nav-toggle"), nav = H.$(".site-nav");
    if (btn && nav) {
      btn.addEventListener("click", () => {
        const open = nav.classList.toggle("open");
        btn.setAttribute("aria-expanded", open ? "true" : "false");
        btn.textContent = open ? "Close" : "Menu";
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && nav.classList.contains("open")) { nav.classList.remove("open"); btn.setAttribute("aria-expanded", "false"); btn.textContent = "Menu"; btn.focus(); }
      });
    }
    const here = location.pathname.replace(/\/$/, "/index.html").split("/").pop();
    const alias = { "model.html": "models.html" };
    document.querySelectorAll(".site-nav a").forEach((a) => {
      if (a.getAttribute("href").replace(/^\//, "") === (alias[here] || here)) a.setAttribute("aria-current", "page");
    });
    document.querySelectorAll("[data-origin]").forEach((el) => {
      el.textContent = el.textContent.replace(/https:\/\/hive\.web\.app/g, location.origin);
    });
    document.querySelectorAll("[data-copy]").forEach((b) => {
      b.addEventListener("click", () => H.copy(H.$(b.dataset.copy).textContent, b));
    });
  });
})();
