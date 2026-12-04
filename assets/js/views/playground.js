/* Prediction Playground: user inputs → live prediction + explanation */
(function (NC) {
  "use strict";
  const { h, icon, fmt, classColor } = NC.ui;

  NC.views.playground = function (app) {
    const s = app.state, d = s.data;
    const nF = d.featureNames.length;
    const isImage = !!(d.image && d.image[0] * d.image[1] === nF);
    const is2D = nF === 2;
    let x = new Float64Array(nF);            // raw input values
    let truth = null;                        // actual label when loaded from the dataset
    let pending = 0, lastRun = 0;

    const inputBox = h("div");
    const predBox = h("div.stack");
    const explainBox = h("div.stack");
    const netCanvas = h("canvas.net-canvas.sm");
    const actions = h("div.row");

    const el = h("div.stack",
      s.modelInfo.trained ? null : h("div.note.warn", "This model has not been trained yet, so its predictions are close to random. Train it in the ", h("a", { href: "#/training" }, "Training Studio"), " or load a pre-trained model in ", h("a", { href: "#/settings" }, "Model Settings"), "."),
      h("div.grid.g-main.align-start",
        h("div.card", h("div.card-head", icon("playground"), h("h3", isImage ? "Draw a digit" : is2D ? "Pick a point" : "Set feature values"),
          h("span.hint", isImage ? "hold the mouse button (or finger) and draw" : is2D ? "click anywhere on the plane" : `${nF} inputs, raw units`)),
        inputBox, actions),
        h("div.stack",
          h("div.card", h("div.card-head", icon("target"), h("h3", "Prediction")), predBox),
          h("div.card", h("div.card-head", icon("spark"), h("h3", "Why this prediction?")), explainBox))),
      h("div.card", h("div.card-head", icon("network"), h("h3", "Forward pass"), h("span.hint", "your input flowing through the trained weights")), netCanvas));

    const viz = new NC.NetViz(netCanvas, { maxShow: 10 });
    viz.setModel(s.model, { featureNames: d.featureNames, classNames: d.classNames });
    const disposers = [() => viz.destroy()];

    const randomSample = () => {
      const pool = s.split.test.length ? s.split.test : s.split.train;
      const i = pool[Math.floor(Math.random() * pool.length)];
      x = Float64Array.from(d.X[i]); truth = d.y[i];
      syncInputs(); schedule(true);
    };
    const meanX = () => {
      const m = new Float64Array(nF);
      for (const i of s.split.train) for (let j = 0; j < nF; j++) m[j] += d.X[i][j] / s.split.train.length;
      return m;
    };

    /* ---------------------------------------------------------- inputs */
    let syncInputs = () => {};
    if (isImage) {
      const [gw, gh, max] = d.image;
      const pad = h("canvas.digit-pad", { width: 280, height: 280 });
      const ctx = pad.getContext("2d");
      const drawPad = () => {
        const c = pad.width / gw;
        ctx.fillStyle = "#000"; ctx.fillRect(0, 0, pad.width, pad.height);
        for (let r = 0; r < gh; r++) for (let q = 0; q < gw; q++) {
          const v = x[r * gw + q] / max;
          ctx.fillStyle = `rgba(230,240,255,${v})`; ctx.fillRect(q * c, r * c, c, c);
        }
        ctx.strokeStyle = "rgba(148,170,220,0.12)";
        for (let k = 1; k < gw; k++) { ctx.beginPath(); ctx.moveTo(k * c, 0); ctx.lineTo(k * c, pad.height); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, k * c); ctx.lineTo(pad.width, k * c); ctx.stroke(); }
      };
      let drawing = false;
      const paint = e => {
        const r = pad.getBoundingClientRect();
        const gx = (e.clientX - r.left) / r.width * gw, gy = (e.clientY - r.top) / r.height * gh;
        for (let rr = 0; rr < gh; rr++) for (let q = 0; q < gw; q++) {
          const dd = (q + 0.5 - gx) ** 2 + (rr + 0.5 - gy) ** 2;
          const add = max * 0.55 * Math.exp(-dd / 0.45);
          if (add > 0.2) x[rr * gw + q] = Math.min(max, x[rr * gw + q] + add);
        }
        truth = null; drawPad(); schedule(false);
      };
      pad.addEventListener("pointerdown", e => { drawing = true; pad.setPointerCapture(e.pointerId); paint(e); });
      pad.addEventListener("pointermove", e => { if (drawing) paint(e); });
      pad.addEventListener("pointerup", () => { drawing = false; schedule(true); });
      pad.addEventListener("pointercancel", () => { drawing = false; });
      inputBox.append(h("div.row", { style: { justifyContent: "center" } }, pad),
        h("div.small.muted", { style: { textAlign: "center", marginTop: "8px" } }, `The model sees an ${gw}×${gh} grid with values 0–${max}, exactly like the UCI training images.`));
      actions.append(
        h("button.btn", { on: { click: () => { x.fill(0); truth = null; drawPad(); schedule(true); } } }, icon("eraser"), "Clear"),
        h("button.btn", { on: { click: randomSample } }, icon("shuffle"), "Random test digit"));
      actions.style.marginTop = "14px"; actions.style.justifyContent = "center";
      syncInputs = drawPad;
    } else if (is2D) {
      const c = h("canvas.chart.lg");
      inputBox.append(c);
      const map = new NC.charts.PlaneMap(c, { onClick: (a, b) => { x = Float64Array.of(a, b); truth = null; syncInputs(); schedule(true); }, xLabel: () => d.featureNames[0], yLabel: () => d.featureNames[1] });
      map.setPoints(d.X.map((v, i) => [v[0], v[1], d.y[i]]), d.classNames.map((_, i) => classColor(i)));
      map.setField((a, b) => s.model.predictProba(s.scaler.transform([a, b])));
      disposers.push(() => map.destroy());
      const nums = [0, 1].map(j => {
        const inp = h("input", { type: "number", step: 0.01 });
        inp.addEventListener("input", () => { const v = Number(inp.value); if (inp.value !== "" && Number.isFinite(v)) { x[j] = v; truth = null; inp.classList.remove("invalid"); map.setMarker([x[0], x[1]]); schedule(true); } else inp.classList.add("invalid"); });
        return inp;
      });
      actions.append(...nums.map((n, j) => h("label.field", { style: { width: "130px" } }, h("span", d.featureNames[j]), n)), h("div.grow"),
        h("button.btn", { on: { click: randomSample } }, icon("shuffle"), "Random test point"));
      actions.style.marginTop = "12px"; actions.style.alignItems = "flex-end";
      syncInputs = () => { nums.forEach((n, j) => { n.value = x[j].toFixed(3); n.classList.remove("invalid"); }); map.setMarker([x[0], x[1]]); };
    } else {
      const stats = d.featureNames.map((_, j) => NC.Data.featureStats(d.X, j));
      const rows = d.featureNames.map((name, j) => {
        const st = stats[j], span = st.max - st.min || 1;
        const step = span / 200;
        const range = h("input", { type: "range", min: st.min - span * 0.1, max: st.max + span * 0.1, step, "aria-label": name });
        const num = h("input", { type: "number", step: "any", style: { width: "110px" }, "aria-label": `${name} value` });
        range.addEventListener("input", () => { x[j] = Number(range.value); num.value = fmt.auto(x[j]); num.classList.remove("invalid"); truth = null; schedule(false); });
        range.addEventListener("change", () => schedule(true));
        num.addEventListener("input", () => {
          const v = Number(num.value);
          if (num.value === "" || !Number.isFinite(v)) { num.classList.add("invalid"); return; }
          num.classList.remove("invalid"); x[j] = v; range.value = v; truth = null; schedule(true);
        });
        return { el: h("div.field", h("span", name, h("em", `${fmt.auto(st.min)} – ${fmt.auto(st.max)}`)), h("div.row", { style: { flexWrap: "nowrap" } }, range, num)), range, num };
      });
      inputBox.append(h("div.feature-inputs", rows.map(r => r.el)));
      actions.append(
        h("button.btn", { on: { click: randomSample } }, icon("shuffle"), "Random test sample"),
        h("button.btn", { on: { click: () => { x = meanX(); truth = null; syncInputs(); schedule(true); } } }, icon("reset"), "Training average"));
      actions.style.marginTop = "14px";
      syncInputs = () => rows.forEach((r, j) => { r.range.value = x[j]; r.num.value = fmt.auto(x[j]); r.num.classList.remove("invalid"); });
    }

    /* ------------------------------------------------------- prediction */
    function schedule(animate) { pending = animate ? 2 : Math.max(pending, 1); }

    function run(animate) {
      let res;
      try { res = app.predictRaw(Array.from(x)); }
      catch (e) { NC.ui.set(predBox, h("div.note.bad", e.message)); return; }
      const { probs, cls, xs } = res;
      const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
      NC.ui.set(predBox, 
        h("div.row.between",
          h("div", h("div.small.muted", "Predicted class"), h("div", { style: { fontSize: "28px", fontWeight: 700, color: classColor(cls) } }, String(d.classNames[cls]))),
          h("div", { style: { textAlign: "right" } }, h("div.small.muted", "Confidence"), h("div.kpi-value", fmt.pct(probs[cls])))),
        truth != null ? h("div.small", "Actual label: ", h("b", String(d.classNames[truth])), " ", truth === cls ? h("span.pill.ok", "correct") : h("span.pill.bad", "wrong")) : null,
        h("div.bars", order.slice(0, 10).map((k, r) => h("div.bar-row" + (r === 0 ? ".top" : ""),
          h("span.label", String(d.classNames[k])),
          h("div.bar-track", h("div.bar-fill", { style: { width: `${(probs[k] * 100).toFixed(1)}%`, background: classColor(k) } })),
          h("span.val", fmt.pct(probs[k]))))));

      const attr = app.explain(xs, cls);
      renderExplanation(attr, probs, cls, order);
      viz.setInput(xs, animate);
    }

    function renderExplanation(attr, probs, cls, order) {
      const name = String(d.classNames[cls]);
      const parts = [h("b", name), ` with ${fmt.pct(probs[cls])} confidence`];
      const second = order[1];
      const lines = [h("div.explain", "The model predicts ", ...parts, ". ",
        probs[cls] < 0.6 ? h("span", "It is ", h("b", "uncertain"), `: the runner-up is "${d.classNames[second]}" at ${fmt.pct(probs[second])}.`) :
          probs[cls] > 0.97 ? "It is very confident." : `Runner-up: "${d.classNames[second]}" at ${fmt.pct(probs[second])}.`)];
      const mean = meanX();

      if (isImage) {
        const [gw, gh] = d.image;
        const heat = h("canvas", { width: gw, height: gh, style: { width: "100%", maxWidth: "220px", aspectRatio: "1", imageRendering: "pixelated", borderRadius: "10px", border: "1px solid var(--border-strong)" } });
        const c = heat.getContext("2d"), img = c.createImageData(gw, gh);
        const mx = Math.max(...attr.map(Math.abs)) || 1;
        attr.forEach((v, i) => {
          const a = Math.abs(v) / mx, base = x[i] / d.image[2] * 40;
          const col = v >= 0 ? [56, 217, 245] : [255, 159, 90];
          img.data.set([base + col[0] * a, base + col[1] * a, base + col[2] * a, 255], i * 4);
        });
        c.putImageData(img, 0, 0);
        const total = attr.reduce((a, b) => a + Math.abs(b), 0) || 1;
        const posShare = attr.filter(v => v > 0).reduce((a, b) => a + b, 0) / total;
        lines.push(h("div.row", { style: { alignItems: "flex-start", flexWrap: "nowrap" } }, heat,
          h("div.explain.small", h("div", h("span", { style: { color: "var(--pos)" } }, "Cyan pixels"), ` pushed the model towards "${name}"; `, h("span", { style: { color: "var(--neg)" } }, "orange pixels"), " pushed against it."),
            h("div", { style: { marginTop: "6px" } }, `${fmt.pct(posShare, 0)} of the total attribution supports the prediction.`))));
      } else {
        const ranked = attr.map((v, j) => [j, v]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const mx = Math.abs(ranked[0][1]) || 1;
        const pos = ranked.filter(r => r[1] > 0).slice(0, 2), neg = ranked.filter(r => r[1] < 0).slice(0, 1);
        const describe = ([j]) => `${d.featureNames[j]} (${fmt.auto(x[j])}, ${x[j] >= mean[j] ? "above" : "below"} the training average of ${fmt.auto(mean[j])})`;
        if (pos.length) lines.push(h("div.explain", "Strongest evidence for it: ", h("b", pos.map(describe).join("; ")), "."));
        if (neg.length) lines.push(h("div.explain", "Main evidence against: ", h("b", describe(neg[0])), "."));
        lines.push(h("div.stack", { style: { gap: "7px" } }, ranked.slice(0, 10).map(([j, v]) => {
          const w = Math.abs(v) / mx * 50;
          return h("div.attr-row", h("span.label.small", { style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", color: "var(--text-2)" } }, d.featureNames[j]),
            h("div.attr-track", h("div.attr-fill", { style: { left: v >= 0 ? "50%" : `${50 - w}%`, width: `${w}%`, background: v >= 0 ? "var(--pos)" : "var(--neg)" } })),
            h("span.mono.small", { style: { textAlign: "right" } }, (v >= 0 ? "+" : "") + fmt.num(v, 3)));
        })));
      }
      lines.push(h("div.small.muted", "Method: gradient × (input − training mean) on the predicted class probability. It is a first-order, local explanation of this one prediction, not of the model as a whole."));
      NC.ui.set(explainBox, ...lines);
    }

    if (isImage) x.fill(0), randomSample();
    else { randomSample(); }

    return {
      el,
      update(ev) {
        if (["model", "dataset", "prep"].includes(ev)) { const fresh = NC.views.playground(app); this._replace(fresh); }
        else if (ev === "trained" || ev === "eval") { viz.setModel(s.model, { featureNames: d.featureNames, classNames: d.classNames }); schedule(false); }
      },
      _replace(fresh) { this.destroy(); el.replaceWith(fresh.el); Object.assign(this, fresh); },
      frame(now) {
        if (pending && now - lastRun > 60) { const anim = pending === 2; pending = 0; lastRun = now; run(anim); }
        viz.frame(now);
      },
      destroy() { disposers.forEach(f => f()); },
    };
  };
})(window.NC);
