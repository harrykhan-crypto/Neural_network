/* Canvas charts: LineChart (with hover) and PlaneMap (scatter + decision regions). */
(function (NC) {
  "use strict";
  const { h, fitCanvas, hexToRgb, fmt } = NC.ui;

  function niceTicks(min, max, n = 5) {
    if (!(max > min)) { max = min + 1; }
    const span = max - min, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  }

  class LineChart {
    /** opts: {yLabel, xLabel, yMin, yMax, yFormat, xFormat, diagonal, emptyText} */
    constructor(canvas, opts = {}) {
      this.canvas = canvas; this.opts = opts; this.series = [];
      const box = canvas.parentElement;
      box.classList.add("canvas-box");
      this.tip = box.appendChild(h("div.tooltip"));
      this.hoverX = null;
      this._move = e => { const r = canvas.getBoundingClientRect(); this.hoverX = e.clientX - r.left; this.hoverY = e.clientY - r.top; this.draw(); };
      this._leave = () => { this.hoverX = null; this.tip.style.display = "none"; this.draw(); };
      canvas.addEventListener("mousemove", this._move);
      canvas.addEventListener("mouseleave", this._leave);
      this.ro = new ResizeObserver(() => this.draw());
      this.ro.observe(canvas);
    }
    setData(series) { this.series = series; this.draw(); }
    destroy() { this.ro.disconnect(); this.canvas.removeEventListener("mousemove", this._move); this.canvas.removeEventListener("mouseleave", this._leave); }

    _points(s) { return s.points || s.data.map((v, i) => [i + 1, v]); }

    draw() {
      const { ctx, w, h: H } = fitCanvas(this.canvas);
      ctx.clearRect(0, 0, w, H);
      const o = this.opts, pad = { l: 46, r: 14, t: 12, b: o.xLabel ? 34 : 24 };
      const all = this.series.flatMap(s => this._points(s).filter(p => Number.isFinite(p[1])));
      ctx.font = "11px Inter, system-ui, sans-serif";
      if (!all.length) {
        ctx.fillStyle = "#6c7893"; ctx.textAlign = "center";
        ctx.fillText(o.emptyText || "No data yet", w / 2, H / 2);
        return;
      }
      let xMin = o.xMin ?? Math.min(...all.map(p => p[0])), xMax = o.xMax ?? Math.max(...all.map(p => p[0]));
      if (xMax === xMin) xMax = xMin + 1;
      let yMin = o.yMin ?? Math.min(...all.map(p => p[1])), yMax = o.yMax ?? Math.max(...all.map(p => p[1]));
      if (o.yMin == null) yMin = Math.min(yMin, 0);
      if (yMax === yMin) yMax = yMin + 1;
      if (o.yMax == null) yMax += (yMax - yMin) * 0.06;
      const X = x => pad.l + (x - xMin) / (xMax - xMin) * (w - pad.l - pad.r);
      const Y = y => H - pad.b - (y - yMin) / (yMax - yMin) * (H - pad.t - pad.b);
      const yf = o.yFormat || fmt.auto, xf = o.xFormat || (v => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : String(+v.toFixed(2))));

      ctx.strokeStyle = "rgba(148,170,220,0.09)"; ctx.lineWidth = 1; ctx.fillStyle = "#6c7893";
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const t of niceTicks(yMin, yMax, 4)) {
        ctx.beginPath(); ctx.moveTo(pad.l, Y(t)); ctx.lineTo(w - pad.r, Y(t)); ctx.stroke();
        ctx.fillText(yf(t), pad.l - 8, Y(t));
      }
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const t of niceTicks(xMin, xMax, Math.max(2, Math.floor(w / 90)))) ctx.fillText(xf(t), X(t), H - pad.b + 7);
      if (o.xLabel) ctx.fillText(o.xLabel, (pad.l + w - pad.r) / 2, H - 14);
      if (o.diagonal) {
        ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(148,170,220,0.3)";
        ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
      }

      for (const s of this.series) {
        const pts = this._points(s).filter(p => Number.isFinite(p[1]));
        if (!pts.length) continue;
        const [r, g, b] = hexToRgb(s.color);
        if (s.fill) {
          const grad = ctx.createLinearGradient(0, pad.t, 0, H - pad.b);
          grad.addColorStop(0, `rgba(${r},${g},${b},0.22)`); grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
          ctx.beginPath(); ctx.moveTo(X(pts[0][0]), Y(yMin));
          pts.forEach(p => ctx.lineTo(X(p[0]), Y(p[1])));
          ctx.lineTo(X(pts[pts.length - 1][0]), Y(yMin)); ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
        }
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
        ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dashed ? [5, 4] : []);
        ctx.stroke(); ctx.setLineDash([]);
        if (s.marker != null && pts[s.marker - 1]) {
          const p = pts[s.marker - 1]; ctx.fillStyle = s.color;
          ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 4, 0, 7); ctx.fill();
        }
      }

      if (this.hoverX != null && this.hoverX > pad.l && this.hoverX < w - pad.r) {
        const xv = xMin + (this.hoverX - pad.l) / (w - pad.l - pad.r) * (xMax - xMin);
        const lines = [`${o.xLabel || "x"} ${xf(Math.round(xv * 100) / 100)}`];
        ctx.strokeStyle = "rgba(230,236,247,0.25)"; ctx.beginPath(); ctx.moveTo(this.hoverX, pad.t); ctx.lineTo(this.hoverX, H - pad.b); ctx.stroke();
        for (const s of this.series) {
          const pts = this._points(s);
          let best = null;
          for (const p of pts) if (Number.isFinite(p[1]) && (!best || Math.abs(p[0] - xv) < Math.abs(best[0] - xv))) best = p;
          if (!best) continue;
          ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(best[0]), Y(best[1]), 3.5, 0, 7); ctx.fill();
          lines.push(`${s.label}: ${yf(best[1])}`);
        }
        this.tip.textContent = lines.join("\n");
        this.tip.style.display = "block";
        const left = this.hoverX + 14 + 170 > w ? this.hoverX - 180 : this.hoverX + 14;
        this.tip.style.left = `${Math.max(0, left)}px`; this.tip.style.top = `${Math.max(0, (this.hoverY || 0) - 20)}px`;
      }
    }
  }

  /**
   * PlaneMap: 2-D view of raw feature space. Shows points coloured by class and,
   * optionally, the model's decision regions (probability-weighted class colours).
   */
  class PlaneMap {
    constructor(canvas, opts = {}) {
      this.canvas = canvas; this.opts = opts;
      this.points = []; this.colors = []; this.marker = null; this.field = null;
      this.ro = new ResizeObserver(() => this.draw());
      this.ro.observe(canvas);
      if (opts.onClick) {
        this._click = e => {
          const r = canvas.getBoundingClientRect();
          const [x, y] = this.toData(e.clientX - r.left, e.clientY - r.top);
          opts.onClick(x, y);
        };
        canvas.addEventListener("click", this._click);
        canvas.style.cursor = "crosshair";
      }
    }
    destroy() { this.ro.disconnect(); if (this._click) this.canvas.removeEventListener("click", this._click); }

    /** points: [[x, y, classIdx]], colors: per-class hex */
    setPoints(points, colors) {
      this.points = points; this.colors = colors;
      const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
      const px = (Math.max(...xs) - Math.min(...xs)) * 0.08 || 1, py = (Math.max(...ys) - Math.min(...ys)) * 0.08 || 1;
      this.bounds = [Math.min(...xs) - px, Math.max(...xs) + px, Math.min(...ys) - py, Math.max(...ys) + py];
      this.draw();
    }
    /** predict(x, y) -> probability vector; computed on a coarse grid then smoothed by the browser. */
    setField(predict, res = 72) {
      if (!predict || !this.bounds) { this.field = null; this.draw(); return; }
      const [x0, x1, y0, y1] = this.bounds;
      const img = new ImageData(res, res), rgb = this.colors.map(hexToRgb);
      for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
        const p = predict(x0 + (i + 0.5) / res * (x1 - x0), y1 - (j + 0.5) / res * (y1 - y0));
        let r = 0, g = 0, b = 0, mx = 0;
        for (let k = 0; k < p.length; k++) { r += p[k] * rgb[k][0]; g += p[k] * rgb[k][1]; b += p[k] * rgb[k][2]; mx = Math.max(mx, p[k]); }
        const dim = 0.16 + 0.34 * (mx - 1 / p.length) / (1 - 1 / p.length);   // confident = brighter
        const o = (j * res + i) * 4;
        img.data[o] = 8 + r * dim; img.data[o + 1] = 12 + g * dim; img.data[o + 2] = 24 + b * dim; img.data[o + 3] = 255;
      }
      const off = document.createElement("canvas"); off.width = off.height = res;
      off.getContext("2d").putImageData(img, 0, 0);
      this.field = off;
      this.draw();
    }
    setMarker(m) { this.marker = m; this.draw(); }

    _frame() { const r = this.canvas.getBoundingClientRect(); return { w: r.width, h: r.height }; }
    toPx(x, y) {
      const { w, h: H } = this._frame(), [x0, x1, y0, y1] = this.bounds;
      return [(x - x0) / (x1 - x0) * w, (1 - (y - y0) / (y1 - y0)) * H];
    }
    toData(px, py) {
      const { w, h: H } = this._frame(), [x0, x1, y0, y1] = this.bounds;
      return [x0 + px / w * (x1 - x0), y1 - py / H * (y1 - y0)];
    }

    draw() {
      const { ctx, w, h: H } = fitCanvas(this.canvas);
      ctx.fillStyle = "#070b16"; ctx.fillRect(0, 0, w, H);
      if (!this.bounds) return;
      if (this.field) { ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(this.field, 0, 0, w, H); }
      ctx.strokeStyle = "rgba(148,170,220,0.08)";
      for (let i = 1; i < 6; i++) {
        ctx.beginPath(); ctx.moveTo(i * w / 6, 0); ctx.lineTo(i * w / 6, H); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, i * H / 6); ctx.lineTo(w, i * H / 6); ctx.stroke();
      }
      const r = this.points.length > 600 ? 2.2 : 3.2;
      for (const [x, y, c] of this.points) {
        const [px, py] = this.toPx(x, y);
        ctx.fillStyle = this.colors[c]; ctx.globalAlpha = 0.92;
        ctx.beginPath(); ctx.arc(px, py, r, 0, 7); ctx.fill();
        ctx.globalAlpha = 1; ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.lineWidth = 0.8; ctx.stroke();
      }
      if (this.marker) {
        const [px, py] = this.toPx(this.marker[0], this.marker[1]);
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px, py, 8, 0, 7); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(px - 13, py); ctx.lineTo(px - 4, py); ctx.moveTo(px + 4, py); ctx.lineTo(px + 13, py);
        ctx.moveTo(px, py - 13); ctx.lineTo(px, py - 4); ctx.moveTo(px, py + 4); ctx.lineTo(px, py + 13); ctx.stroke();
      }
      if (this.opts.xLabel) {
        ctx.fillStyle = "rgba(165,177,200,0.8)"; ctx.font = "11px Inter, system-ui, sans-serif";
        ctx.textAlign = "right"; ctx.fillText(this.opts.xLabel(), w - 8, H - 8);
        ctx.save(); ctx.translate(14, 8); ctx.rotate(Math.PI / 2); ctx.textAlign = "left"; ctx.fillText(this.opts.yLabel(), 0, 0); ctx.restore();
      }
    }
  }

  NC.charts = { LineChart, PlaneMap, niceTicks };
})(window.NC);
