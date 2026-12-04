/* Datasets, CSV parsing and preprocessing. Mirrors neurocore/data.py. */
(function (NC) {
  "use strict";

  const MISSING = new Set(["", "na", "n/a", "nan", "null", "none", "?"]);
  const MAX_CLASSES = 50, MAX_CATEGORIES = 30, MAX_ROWS = 20000, MAX_FEATURES = 256;

  const isNum = s => s !== "" && Number.isFinite(Number(s));
  const isMissing = s => MISSING.has(String(s).trim().toLowerCase());

  /** RFC-4180-ish CSV parser: quotes, escaped quotes, CRLF, comma/semicolon/tab. */
  function parseCSV(text) {
    if (typeof text !== "string" || !text.trim()) throw new Error("The file is empty.");
    text = text.replace(/^﻿/, "");
    const firstLine = text.slice(0, text.indexOf("\n") >>> 0);
    const delim = [",", ";", "\t"].map(d => [d, firstLine.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
    const rows = [];
    let row = [], field = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
        else field += c;
      } else if (c === '"') q = true;
      else if (c === delim) { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(field); field = "";
        if (row.some(v => v.trim() !== "")) rows.push(row);
        row = [];
      } else field += c;
    }
    row.push(field);
    if (row.some(v => v.trim() !== "")) rows.push(row);
    if (rows.length < 3) throw new Error("CSV needs a header row and at least two data rows.");
    const header = rows[0].map(h => h.trim());
    if (new Set(header).size !== header.length) throw new Error("CSV header has duplicate column names.");
    const body = rows.slice(1);
    const bad = [];
    body.forEach((r, i) => { if (r.length !== header.length) bad.push(i + 2); });
    if (bad.length) throw new Error(`Rows with the wrong number of columns (line ${bad.slice(0, 5).join(", ")}${bad.length > 5 ? "…" : ""}).`);
    if (body.length > MAX_ROWS) throw new Error(`Too many rows (${body.length}). The browser limit is ${MAX_ROWS}; use the Python CLI for larger files.`);
    return { header, rows: body.map(r => r.map(v => v.trim())) };
  }

  /** Turn a parsed table into a dataset. options: {target, missing: 'drop'|'mean'} */
  function tableToDataset(table, options = {}) {
    const { header } = table;
    const target = options.target ?? header[header.length - 1];
    const t = header.indexOf(target);
    if (t < 0) throw new Error(`Target column '${target}' not found.`);
    const rows = table.rows.filter(r => !isMissing(r[t]));
    const labels = rows.map(r => r[t]);
    const classes = [...new Set(labels)].sort((a, b) =>
      isNum(a) && isNum(b) ? Number(a) - Number(b) : a.localeCompare(b));
    if (classes.length < 2) throw new Error("The target column needs at least 2 different classes.");
    if (classes.length > MAX_CLASSES) throw new Error(`The target has ${classes.length} distinct values (max ${MAX_CLASSES}). This platform does classification; pick a categorical target.`);

    const cols = [], names = [], notes = [];
    header.forEach((h, j) => {
      if (j === t) return;
      const raw = rows.map(r => r[j]);
      const present = raw.filter(v => !isMissing(v));
      if (present.every(isNum)) {
        cols.push(raw.map(v => (isMissing(v) ? NaN : Number(v))));
        names.push(h);
      } else {
        const cats = [...new Set(present)].sort();
        if (cats.length > MAX_CATEGORIES) { notes.push(`Dropped text column "${h}" (${cats.length} unique values).`); return; }
        cats.forEach(c => { cols.push(raw.map(v => (isMissing(v) ? NaN : v === c ? 1 : 0))); names.push(`${h}=${c}`); });
        notes.push(`One-hot encoded "${h}" into ${cats.length} columns.`);
      }
    });
    if (!cols.length) throw new Error("No usable feature columns.");
    if (cols.length > MAX_FEATURES) throw new Error(`Too many features after encoding (${cols.length}, max ${MAX_FEATURES}).`);

    let X = rows.map((_, i) => Float64Array.from(cols, c => c[i]));
    let y = labels.map(l => classes.indexOf(l));
    const nanRows = X.reduce((n, x) => n + (x.some(Number.isNaN) ? 1 : 0), 0);
    if (nanRows) {
      if ((options.missing || "drop") === "drop") {
        const keep = X.map(x => !x.some(Number.isNaN));
        X = X.filter((_, i) => keep[i]); y = y.filter((_, i) => keep[i]);
        notes.push(`Dropped ${nanRows} rows with missing values.`);
      } else {
        const means = names.map((_, j) => {
          let s = 0, n = 0; for (const x of X) if (!Number.isNaN(x[j])) { s += x[j]; n++; } return n ? s / n : 0;
        });
        X.forEach(x => names.forEach((_, j) => { if (Number.isNaN(x[j])) x[j] = means[j]; }));
        notes.push(`Imputed missing values with column means in ${nanRows} rows.`);
      }
    }
    const dropped = table.rows.length - rows.length;
    if (dropped) notes.push(`Skipped ${dropped} rows with no target value.`);
    if (X.length < 10) throw new Error("Fewer than 10 usable rows; not enough to train and test.");
    return { X, y, featureNames: names, classNames: classes, notes };
  }

  /* ---------------------------------------------------------- synthetic 2-D */
  function synthetic(kind, n = 400, noise = 0.1, seed = 0) {
    const r = NC.rng(seed + 11);
    const X = [], y = [];
    const push = (a, b, c) => { X.push(Float64Array.of(a, b)); y.push(c); };
    let classNames;
    if (kind === "circle") {
      for (let i = 0; i < n; i++) {
        const a = r() * 2 - 1, b = r() * 2 - 1;
        push(a, b, Math.hypot(a, b) + r.normal() * noise * 0.3 < 0.6 ? 1 : 0);
      }
      classNames = ["outside", "inside"];
    } else if (kind === "xor") {
      for (let i = 0; i < n; i++) {
        const a = r() * 2 - 1, b = r() * 2 - 1;
        push(a, b, (a + r.normal() * noise * 0.3) * (b + r.normal() * noise * 0.3) > 0 ? 1 : 0);
      }
      classNames = ["different sign", "same sign"];
    } else if (kind === "moons") {
      for (let i = 0; i < n; i++) {
        const c = i < n / 2 ? 0 : 1, t = r() * Math.PI;
        const a = c ? 1 - Math.cos(t) : Math.cos(t), b = c ? 0.5 - Math.sin(t) : Math.sin(t);
        push((a - 0.5) / 1.4 + r.normal() * noise * 0.6, (b - 0.25) / 1.4 + r.normal() * noise * 0.6, c);
      }
      classNames = ["upper moon", "lower moon"];
    } else if (kind === "spiral") {
      const per = Math.floor(n / 3);
      for (let c = 0; c < 3; c++) for (let i = 0; i < per; i++) {
        const rad = 0.05 + 0.95 * i / (per - 1);
        const t = c * 2 * Math.PI / 3 + 3.2 * i / (per - 1) + r.normal() * noise * 1.5;
        push(rad * Math.sin(t), rad * Math.cos(t), c);
      }
      classNames = ["arm A", "arm B", "arm C"];
    } else if (kind === "blobs") {
      const C = [[-0.55, -0.45], [0.55, -0.4], [0, 0.6]];
      for (let i = 0; i < n; i++) {
        const c = r.int(3);
        push(C[c][0] + r.normal() * (0.18 + noise), C[c][1] + r.normal() * (0.18 + noise), c);
      }
      classNames = ["cluster 1", "cluster 2", "cluster 3"];
    } else throw new Error(`Unknown synthetic dataset '${kind}'.`);
    return { X, y, featureNames: ["x1", "x2"], classNames, notes: [] };
  }

  /* ---------------------------------------------------- split and scaling */
  function stratifiedSplit(y, val, test, seed) {
    if (!(val >= 0 && test >= 0 && val + test < 0.9)) throw new Error("Validation + test must be below 90%.");
    const r = NC.rng(seed + 7);
    const byClass = new Map();
    y.forEach((c, i) => { if (!byClass.has(c)) byClass.set(c, []); byClass.get(c).push(i); });
    const train = [], valid = [], tst = [];
    for (const idx of byClass.values()) {
      r.shuffle(idx);
      const nt = Math.round(idx.length * test), nv = Math.round(idx.length * val);
      tst.push(...idx.slice(0, nt)); valid.push(...idx.slice(nt, nt + nv)); train.push(...idx.slice(nt + nv));
    }
    if (train.length < 2) throw new Error("Training split is empty; lower the validation/test percentages.");
    return { train: r.shuffle(train), val: r.shuffle(valid), test: r.shuffle(tst) };
  }

  class Scaler {
    constructor(method = "standard") {
      if (!["standard", "minmax", "none"].includes(method)) throw new Error(`Unknown scaling '${method}'.`);
      this.method = method; this.offset = null; this.scale = null;
    }
    fit(X, idx) {
      const d = X[0].length, n = idx.length;
      const off = new Float64Array(d), sc = new Float64Array(d).fill(1);
      if (this.method === "standard") {
        for (const i of idx) for (let j = 0; j < d; j++) off[j] += X[i][j] / n;
        const v = new Float64Array(d);
        for (const i of idx) for (let j = 0; j < d; j++) v[j] += (X[i][j] - off[j]) ** 2 / n;
        for (let j = 0; j < d; j++) sc[j] = Math.sqrt(v[j]);
      } else if (this.method === "minmax") {
        off.fill(Infinity); const mx = new Float64Array(d).fill(-Infinity);
        for (const i of idx) for (let j = 0; j < d; j++) { off[j] = Math.min(off[j], X[i][j]); mx[j] = Math.max(mx[j], X[i][j]); }
        for (let j = 0; j < d; j++) sc[j] = mx[j] - off[j];
      }
      for (let j = 0; j < d; j++) if (!(sc[j] > 1e-12)) sc[j] = 1;
      this.offset = off; this.scale = sc;
      return this;
    }
    transform(x) { return Float64Array.from(x, (v, j) => (v - this.offset[j]) / this.scale[j]); }
    inverse(x) { return Float64Array.from(x, (v, j) => v * this.scale[j] + this.offset[j]); }
    toJSON() { return { method: this.method, offset: Array.from(this.offset), scale: Array.from(this.scale) }; }
    static fromJSON(d) {
      const s = new Scaler(d.method);
      s.offset = Float64Array.from(d.offset); s.scale = Float64Array.from(d.scale);
      return s;
    }
  }

  /** Per-feature summary statistics on raw values. */
  function featureStats(X, j) {
    const v = X.map(x => x[j]).sort((a, b) => a - b), n = v.length;
    const mean = v.reduce((s, a) => s + a, 0) / n;
    const std = Math.sqrt(v.reduce((s, a) => s + (a - mean) ** 2, 0) / n);
    const q = p => v[Math.min(n - 1, Math.floor(p * (n - 1)))];
    return { mean, std, min: v[0], max: v[n - 1], median: q(0.5), q1: q(0.25), q3: q(0.75) };
  }

  NC.Data = { parseCSV, tableToDataset, synthetic, stratifiedSplit, Scaler, featureStats, isNum };
})(typeof window !== "undefined" ? (window.NC = window.NC || {}) : (globalThis.NC = globalThis.NC || {}));
