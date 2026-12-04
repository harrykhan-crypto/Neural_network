/* Neural network diagram with animated forward propagation.
 * Everything drawn comes from the live model: line width = |weight|,
 * colour = sign, neuron glow = activation for the current sample.
 */
(function (NC) {
  "use strict";
  const { h, fitCanvas, fmt } = NC.ui;
  const POS = [56, 217, 245], NEG = [255, 159, 90];

  class NetViz {
    /** opts: {compact, maxShow, labels} */
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.opts = { maxShow: opts.compact ? 8 : 12, labels: !opts.compact, ...opts };
      this.model = null; this.acts = null; this.wave = null; this.dirty = true;
      this.hover = null; this.pulse = false;
      const box = canvas.parentElement;
      box.classList.add("canvas-box");
      this.tip = box.appendChild(h("div.tooltip"));
      this._move = e => this._onMove(e);
      this._leave = () => { this.hover = null; this.tip.style.display = "none"; this.dirty = true; };
      canvas.addEventListener("mousemove", this._move);
      canvas.addEventListener("mouseleave", this._leave);
      this.ro = new ResizeObserver(() => { this.dirty = true; this.draw(performance.now()); });
      this.ro.observe(canvas);
    }
    destroy() { this.ro.disconnect(); this.canvas.removeEventListener("mousemove", this._move); this.canvas.removeEventListener("mouseleave", this._leave); this.tip.remove(); }

    setModel(model, meta = {}) { this.model = model; this.meta = meta; this.acts = null; this.wave = null; this.dirty = true; }
    refresh() { this.dirty = true; }

    /** Show activations for one (scaled) input; animate the forward pass unless disabled. */
    setInput(x, animate = true) {
      if (!this.model) return;
      this.acts = this.model.forward(x).a;
      this.wave = animate && !NC.prefs.reducedMotion ? { t0: performance.now(), dur: 380 * this.model.nLayers + 350 } : null;
      this.dirty = true;
    }

    /** Which neurons to draw for a layer of n units: indices, with -1 as an ellipsis slot. */
    _shown(n) {
      const m = this.opts.maxShow;
      if (n <= m) return [...Array(n).keys()];
      return [...[...Array(m - 2).keys()], -1, n - 1];
    }

    _layout(w, H) {
      const sizes = this.model.sizes, L = sizes.length;
      let padL = 26, padR = 26;
      if (this.opts.labels) {
        // Leave room for the longest input / output label so nothing is clipped.
        const ctx = this.canvas.getContext("2d");
        ctx.font = "11.5px 'JetBrains Mono', ui-monospace, monospace";
        const names = this.meta.featureNames || [], classes = this.meta.classNames || [];
        const inW = Math.max(40, ...this._shown(sizes[0]).filter(i => i >= 0).map(i => ctx.measureText(`${String(names[i] || "x").slice(0, 16)} -0.00`).width));
        const outW = Math.max(40, ...this._shown(sizes[L - 1]).filter(i => i >= 0).map(i => ctx.measureText(`${String(classes[i] ?? "c").slice(0, 14)} 100.0%`).width));
        padL = Math.min(w * 0.3, inW + 34); padR = Math.min(w * 0.3, outW + 34);
      }
      const top = this.opts.labels ? 52 : 18, bottom = 18;
      return sizes.map((n, l) => {
        const shown = this._shown(n);
        const x = L === 1 ? w / 2 : padL + (w - padL - padR) * l / (L - 1);
        const gap = Math.min(46, (H - top - bottom) / shown.length);
        const y0 = top + (H - top - bottom - gap * (shown.length - 1)) / 2;
        return shown.map((idx, k) => ({ l, idx, x, y: y0 + k * gap }));
      });
    }

    frame(now) {
      if (this.wave && now - this.wave.t0 > this.wave.dur) { this.wave = null; this.dirty = true; }
      if (this.dirty || this.wave || this.pulse) this.draw(now);
    }

    draw(now) {
      const { ctx, w, h: H } = fitCanvas(this.canvas);
      ctx.clearRect(0, 0, w, H);
      this.dirty = false;
      if (!this.model) return;
      const m = this.model, nodes = this._layout(w, H);
      this.nodes = nodes;
      const L = m.W.length;
      const wave = this.wave ? Math.min(1, (now - this.wave.t0) / this.wave.dur) * (L + 0.6) : Infinity;
      const acts = this.acts;
      const r = this.opts.compact ? 5.5 : Math.max(6, Math.min(12, (nodes[0][1]?.y - nodes[0][0]?.y || 30) * 0.28));

      // Per-layer normalisation so every layer stays readable.
      const wMax = m.W.map(W => { let s = 0; for (let i = 0; i < W.length; i++) s = Math.max(s, Math.abs(W[i])); return s || 1; });
      const aMax = acts ? acts.map(a => { let s = 0; for (const v of a) s = Math.max(s, Math.abs(v)); return s || 1; }) : null;

      // ---- connections
      ctx.lineCap = "round";
      for (let l = 0; l < L; l++) {
        const nOut = m.sizes[l + 1], W = m.W[l];
        let cMax = 1e-9;
        if (acts) for (const a of nodes[l]) for (const b of nodes[l + 1]) if (a.idx >= 0 && b.idx >= 0) cMax = Math.max(cMax, Math.abs(acts[l][a.idx] * W[a.idx * nOut + b.idx]));
        const phase = wave - l;    // 0..1 while the signal travels this layer
        for (const a of nodes[l]) {
          if (a.idx < 0) continue;
          for (const b of nodes[l + 1]) {
            if (b.idx < 0) continue;
            const wv = W[a.idx * nOut + b.idx], s = Math.abs(wv) / wMax[l];
            const col = wv >= 0 ? POS : NEG;
            let alpha = 0.05 + 0.4 * s, width = 0.4 + 2.6 * s;
            if (acts) {
              const c = Math.abs(acts[l][a.idx] * wv) / cMax;
              if (phase < 0) { alpha *= 0.35; }
              else { alpha = 0.04 + 0.75 * c * Math.min(1, phase * 1.4); width = 0.4 + 3.2 * c; }
            }
            if (this.hover) {
              const hit = (this.hover.l === l && this.hover.idx === a.idx) || (this.hover.l === l + 1 && this.hover.idx === b.idx);
              alpha = hit ? Math.max(0.55, alpha) : alpha * 0.18;
            }
            const mx = (a.x + b.x) / 2;
            ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${alpha})`;
            ctx.lineWidth = width;
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.bezierCurveTo(mx, a.y, mx, b.y, b.x, b.y); ctx.stroke();
            // travelling signal
            const travelling = acts && phase > 0 && phase < 1;
            const idle = this.pulse && !acts && s > 0.35;
            if (travelling || idle) {
              const p = travelling ? phase : ((now / 1400 + (a.idx * 7 + b.idx * 13) / 41) % 1);
              const q = 1 - p;
              const px = q * q * q * a.x + 3 * q * q * p * mx + 3 * q * p * p * mx + p * p * p * b.x;
              const py = q * q * q * a.y + 3 * q * q * p * a.y + 3 * q * p * p * b.y + p * p * p * b.y;
              const strength = travelling ? Math.abs(acts[l][a.idx] * wv) / cMax : 0.7;
              if (strength > 0.12) {
                ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${0.35 + 0.65 * strength})`;
                ctx.beginPath(); ctx.arc(px, py, 1.2 + 1.8 * strength, 0, 7); ctx.fill();
              }
            }
          }
        }
      }

      // ---- neurons and labels
      const names = this.meta.featureNames || [], classes = this.meta.classNames || [];
      ctx.textBaseline = "middle";
      nodes.forEach((layer, l) => {
        const isOut = l === nodes.length - 1, isIn = l === 0;
        const lit = acts ? Math.max(0, Math.min(1, (wave - l + 0.15) * 2.2)) : 0;
        let topOut = -1;
        if (acts && isOut) topOut = NC.argmax(acts[l]);
        for (const n of layer) {
          if (n.idx < 0) {
            ctx.fillStyle = "#6c7893"; ctx.font = "600 13px Inter, system-ui, sans-serif"; ctx.textAlign = "center";
            ctx.fillText("⋮", n.x, n.y);
            if (this.opts.labels) { ctx.font = "10.5px Inter, system-ui, sans-serif"; ctx.fillText(`+${m.sizes[l] - this.opts.maxShow + 1}`, n.x + 22, n.y); }
            continue;
          }
          const v = acts ? acts[l][n.idx] : 0;
          const level = acts ? Math.min(1, Math.abs(v) / aMax[l]) * lit : 0;
          const hov = this.hover && this.hover.l === l && this.hover.idx === n.idx;
          if (level > 0.05) {
            const g = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, r * 2.6);
            g.addColorStop(0, `rgba(56,217,245,${0.45 * level})`); g.addColorStop(1, "rgba(56,217,245,0)");
            ctx.fillStyle = g; ctx.beginPath(); ctx.arc(n.x, n.y, r * 2.6, 0, 7); ctx.fill();
          }
          ctx.fillStyle = "#070b16"; ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7); ctx.fill();
          ctx.fillStyle = v >= 0 ? `rgba(56,217,245,${0.15 + 0.85 * level})` : `rgba(255,159,90,${0.15 + 0.85 * level})`;
          ctx.beginPath(); ctx.arc(n.x, n.y, r - 2, 0, 7); ctx.fill();
          ctx.lineWidth = isOut && n.idx === topOut && lit > 0.9 ? 2.4 : 1.3;
          ctx.strokeStyle = hov ? "#fff" : isOut && n.idx === topOut && lit > 0.9 ? "#3ddc97" : "rgba(230,236,247,0.75)";
          ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7); ctx.stroke();

          if (!this.opts.labels) continue;
          ctx.font = "11.5px 'JetBrains Mono', ui-monospace, monospace";
          if (isIn) {
            ctx.textAlign = "right"; ctx.fillStyle = "#a5b1c8";
            const nm = (names[n.idx] || `x${n.idx + 1}`).slice(0, 16);
            ctx.fillText(acts ? `${nm} ${fmt.num(v, 2)}` : nm, n.x - r - 8, n.y);
          } else if (isOut) {
            ctx.textAlign = "left"; ctx.fillStyle = acts && lit > 0.9 ? (n.idx === topOut ? "#3ddc97" : "#38d9f5") : "#a5b1c8";
            const nm = String(classes[n.idx] ?? `class ${n.idx}`).slice(0, 14);
            ctx.fillText(acts && lit > 0.9 ? `${nm} ${fmt.pct(v)}` : nm, n.x + r + 8, n.y);
          } else if (acts && lit > 0.6 && layer.length > 1 && layer[1].y - layer[0].y >= 34) {
            ctx.textAlign = "center"; ctx.fillStyle = "#38d9f5"; ctx.font = "10px 'JetBrains Mono', ui-monospace, monospace";
            ctx.fillText(fmt.num(v, 2), n.x, n.y - r - 7);
          }
        }
        if (this.opts.labels) {
          const x = layer[0].x;
          ctx.textAlign = "center"; ctx.fillStyle = "#e6ecf7"; ctx.font = "600 11px Inter, system-ui, sans-serif";
          ctx.fillText(isIn ? "INPUT" : isOut ? "OUTPUT" : `HIDDEN ${l}`, x, 16);
          ctx.fillStyle = "#6c7893"; ctx.font = "11px Inter, system-ui, sans-serif";
          ctx.fillText(`${m.sizes[l]} · ${isIn ? "features" : isOut ? "softmax" : m.activations[l - 1]}`, x, 32);
        }
      });
    }

    _onMove(e) {
      if (!this.nodes) return;
      const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bd = 14 * 14;
      for (const layer of this.nodes) for (const n of layer) {
        if (n.idx < 0) continue;
        const d = (n.x - x) ** 2 + (n.y - y) ** 2;
        if (d < bd) { bd = d; best = n; }
      }
      const changed = (best && best.l) !== (this.hover && this.hover.l) || (best && best.idx) !== (this.hover && this.hover.idx);
      this.hover = best;
      if (changed) this.dirty = true;
      if (!best) { this.tip.style.display = "none"; return; }
      const m = this.model, l = best.l, i = best.idx;
      const lines = [];
      if (l === 0) lines.push(`Input ${i + 1}: ${(this.meta.featureNames || [])[i] || "feature"}`);
      else if (l === m.sizes.length - 1) lines.push(`Output: ${(this.meta.classNames || [])[i] ?? i}`, "activation softmax");
      else lines.push(`Hidden layer ${l}, neuron ${i + 1}`, `activation ${m.activations[l - 1]}`);
      if (this.acts) lines.push(`value      ${fmt.num(this.acts[l][i], 4)}`);
      if (l > 0) {
        const nOut = m.sizes[l], W = m.W[l - 1];
        lines.push(`bias       ${fmt.num(m.b[l - 1][i], 4)}`);
        const inc = [...Array(m.sizes[l - 1]).keys()].map(k => [k, W[k * nOut + i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
        lines.push(`strongest inputs:`);
        inc.forEach(([k, wv]) => lines.push(`  ${String(l === 1 ? ((this.meta.featureNames || [])[k] || `x${k + 1}`) : `n${k + 1}`).slice(0, 14).padEnd(14)} ${wv >= 0 ? "+" : ""}${fmt.num(wv, 3)}`));
      }
      this.tip.textContent = lines.join("\n");
      this.tip.style.display = "block";
      this.tip.style.left = `${Math.min(x + 16, r.width - 230)}px`;
      this.tip.style.top = `${Math.min(y + 12, r.height - 20 - 18 * lines.length)}px`;
    }
  }

  NC.NetViz = NetViz;
})(window.NC);
