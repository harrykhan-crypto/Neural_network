/* Shared UI helpers: element builder, icons, formatting, logging, storage, toasts. */
(function (NC) {
  "use strict";

  /** h("div.card#id", {attrs, on: {click}}, ...children) */
  function h(tag, props, ...children) {
    if (props == null || typeof props !== "object" || props instanceof Node || Array.isArray(props)) {
      children.unshift(props); props = {};
    }
    const m = tag.match(/^([a-z0-9]+)?((?:[.#][\w-]+)*)$/i);
    const el = document.createElement(m[1] || "div");
    (m[2].match(/[.#][\w-]+/g) || []).forEach(t => (t[0] === "." ? el.classList.add(t.slice(1)) : (el.id = t.slice(1))));
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === "on") for (const [ev, fn] of Object.entries(v)) el.addEventListener(ev, fn);
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
      else if (k === "class") String(v).split(/\s+/).filter(Boolean).forEach(c => el.classList.add(c));
      else if (k === "html") el.innerHTML = v;
      else if (k in el && k !== "list" && typeof v !== "string") el[k] = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    append(el, children);
    return el;
  }
  function append(el, children) {
    for (const c of children.flat(Infinity)) {
      if (c == null || c === false) continue;
      el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return el;
  }

  /** replaceChildren that skips null/false (the DOM method would print "null"). */
  function set(el, ...children) { el.textContent = ""; return append(el, children); }

  /* Icons: 24x24 stroke paths, drawn for this project. */
  const ICONS = {
    logo: '<circle cx="5" cy="7" r="2"/><circle cx="5" cy="17" r="2"/><circle cx="12" cy="12" r="2.2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="M7 7.6l3.2 3M7 16.4l3.2-3M13.9 11l3.3-3.6M13.9 13l3.3 3.6"/>',
    overview: '<rect x="3" y="3" width="7.5" height="7.5" rx="2"/><rect x="13.5" y="3" width="7.5" height="4.5" rx="2"/><rect x="13.5" y="10.5" width="7.5" height="10.5" rx="2"/><rect x="3" y="13.5" width="7.5" height="7.5" rx="2"/>',
    network: '<circle cx="4.5" cy="6" r="1.8"/><circle cx="4.5" cy="18" r="1.8"/><circle cx="12" cy="4.5" r="1.8"/><circle cx="12" cy="12" r="1.8"/><circle cx="12" cy="19.5" r="1.8"/><circle cx="19.5" cy="12" r="1.8"/><path d="M6.2 6.4l4 -1.5M6.2 6.8l4 4.4M6.2 17.2l4-4.4M6.2 17.6l4 1.5M13.8 5.2l4.3 5.6M13.8 12h3.9M13.8 18.8l4.3-5.6"/>',
    training: '<path d="M3 12h3.5l2.5-7 4 14 2.5-7H21"/>',
    playground: '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="0.8" fill="currentColor"/>',
    dataset: '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v13c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-13M4.5 12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>',
    analytics: '<path d="M4 20V10M10 20V4M16 20v-7M21 20H3"/>',
    experiments: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.2 2"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4M5.5 5.5l1.7 1.7M16.8 16.8l1.7 1.7M5.5 18.5l1.7-1.7M16.8 7.2l1.7-1.7"/>',
    play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none"/>',
    pause: '<rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/>',
    stop: '<rect x="5.5" y="5.5" width="13" height="13" rx="2" fill="currentColor" stroke="none"/>',
    step: '<path d="M5 5v14l9-7zM17 5v14"/>',
    reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7M4 4v4.5h4.5"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
    upload: '<path d="M12 16V4M7 9l5-5 5 5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    download: '<path d="M12 4v12M7 11l5 5 5-5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    check: '<path d="M4.5 12.5l5 5L19.5 7"/>',
    alert: '<path d="M12 3.5L2.5 20h19z"/><path d="M12 10v4.5M12 17.3v.2"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.2"/>',
    spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
    shuffle: '<path d="M3 7h4l10 10h4M3 17h4l3-3M14 10l3-3h4M18 4l3 3-3 3M18 14l3 3-3 3"/>',
    layers: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2.5v3.5M15 2.5v3.5M9 18v3.5M15 18v3.5M2.5 9h3.5M2.5 15h3.5M18 9h3.5M18 15h3.5"/>',
    target: '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v4M12 16.5v4M3.5 12h4M16.5 12h4"/>',
    clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3 2"/>',
    restore: '<path d="M3 12a9 9 0 1 0 3-6.7M3 3.5V9h5.5"/><path d="M12 8v4l2.5 2.5"/>',
    brain: '<path d="M9 4.5a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5.5a3 3 0 0 0-3-1zM15 4.5a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/>',
    eraser: '<path d="M8.5 19.5h11M4.5 15l9-9.5 6 6-8 8H8z"/>',
  };
  function icon(name, cls) {
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("fill", "none");
    s.setAttribute("stroke", "currentColor");
    s.setAttribute("stroke-width", "1.7");
    s.setAttribute("stroke-linecap", "round");
    s.setAttribute("stroke-linejoin", "round");
    s.setAttribute("aria-hidden", "true");
    if (cls) s.setAttribute("class", cls);
    s.innerHTML = ICONS[name] || ICONS.info;
    return s;
  }

  /* Class colours: distinct, readable on navy. */
  const PALETTE = ["#38d9f5", "#ffa45c", "#9d8cff", "#3ddc97", "#ff6fae", "#5b9dff", "#e8d55a", "#57e0c9", "#ff7b6b", "#c58cff"];
  const classColor = i => PALETTE[i % PALETTE.length];
  function hexToRgb(hex) { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }

  const fmt = {
    pct: (v, d = 1) => (Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : "–"),
    num: (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : "–"),
    auto: v => {
      if (!Number.isFinite(v)) return "–";
      const a = Math.abs(v);
      return a >= 1000 ? v.toFixed(0) : a >= 10 ? v.toFixed(2) : a >= 0.01 || a === 0 ? v.toFixed(3) : v.toExponential(2);
    },
    int: v => Number(v).toLocaleString("en-US"),
    ms: v => (v < 1000 ? `${v.toFixed(0)} ms` : v < 60000 ? `${(v / 1000).toFixed(1)} s` : `${Math.floor(v / 60000)}m ${Math.round((v % 60000) / 1000)}s`),
    date: ts => new Date(ts).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }),
    time: ts => new Date(ts).toLocaleTimeString(undefined, { hour12: false }),
  };

  /* Logger: ring buffer + console mirror; the UI subscribes to it. */
  const logBuf = [], logSubs = new Set();
  function log(level, msg) {
    const e = { ts: Date.now(), level, msg };
    logBuf.push(e);
    if (logBuf.length > 300) logBuf.shift();
    (console[level === "ok" ? "info" : level] || console.log)(`[NeuroCore] ${msg}`);
    logSubs.forEach(fn => fn(e));
  }
  log.entries = () => logBuf.slice();
  log.subscribe = fn => (logSubs.add(fn), () => logSubs.delete(fn));

  /* localStorage with quota / privacy-mode handling. */
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem(`neurocore.${key}`); return v == null ? fallback : JSON.parse(v); }
      catch (e) { log("warn", `Could not read saved ${key}: ${e.message}`); return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(`neurocore.${key}`, JSON.stringify(value)); return true; }
      catch (e) { log("error", `Could not save ${key} (browser storage full or disabled).`); return false; }
    },
    remove(key) { try { localStorage.removeItem(`neurocore.${key}`); } catch (_) { /* ignore */ } },
  };

  function toast(msg, kind = "info", ms = 4200) {
    let box = document.querySelector(".toasts");
    if (!box) box = document.body.appendChild(h("div.toasts", { role: "status", "aria-live": "polite" }));
    const t = h("div.toast." + kind, icon(kind === "ok" ? "check" : kind === "info" ? "info" : "alert"), h("div", msg));
    box.appendChild(t);
    setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .3s"; setTimeout(() => t.remove(), 320); }, ms);
  }

  function download(filename, text, type = "application/json") {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const a = h("a", { href: url, download: filename });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function readFile(file, maxBytes) {
    return new Promise((resolve, reject) => {
      if (!file) return reject(new Error("No file selected."));
      if (file.size > maxBytes) return reject(new Error(`File is too large (${(file.size / 1e6).toFixed(1)} MB; limit ${(maxBytes / 1e6).toFixed(0)} MB).`));
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(new Error("Could not read the file."));
      r.readAsText(file);
    });
  }

  /** Canvas sized to its CSS box at device pixel ratio; returns ctx and size. */
  function fitCanvas(canvas) {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width)), hgt = Math.max(1, Math.round(r.height));
    if (canvas.width !== w * dpr || canvas.height !== hgt * dpr) { canvas.width = w * dpr; canvas.height = hgt * dpr; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h: hgt };
  }

  function kpi(label, value, foot, opts = {}) {
    return h("div.card.kpi",
      h("div.kpi-label", opts.icon ? icon(opts.icon) : null, label),
      h("div.kpi-value" + (opts.tone ? "." + opts.tone : ""), value),
      foot ? h("div.kpi-foot", foot) : null);
  }

  function empty(iconName, title, text, action) {
    return h("div.empty", icon(iconName), h("h4", title), h("div.small", text), action || null);
  }

  NC.ui = { h, append, set, icon, classColor, hexToRgb, fmt, log, store, toast, download, readFile, fitCanvas, kpi, empty, PALETTE };
})(window.NC = window.NC || {});
