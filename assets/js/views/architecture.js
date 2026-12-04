/* Architecture: network diagram with forward propagation + layer designer */
(function (NC) {
  "use strict";
  const { h, icon, fmt, toast } = NC.ui;

  const ACT_INFO = {
    relu: "max(0, z). Fast, sparse; the default for deep nets.",
    leaky_relu: "z if z > 0 else 0.01·z. Avoids 'dead' ReLU neurons.",
    tanh: "Squashes to (−1, 1), zero-centred. Good for small nets.",
    sigmoid: "Squashes to (0, 1). Saturates; slower to train when deep.",
  };
  const actFn = { relu: z => Math.max(0, z), leaky_relu: z => (z > 0 ? z : 0.01 * z), tanh: Math.tanh, sigmoid: z => 1 / (1 + Math.exp(-z)) };
  const ACT_COLORS = { relu: "#38d9f5", leaky_relu: "#3ddc97", tanh: "#9d8cff", sigmoid: "#ffa45c" };

  NC.views.architecture = function (app) {
    const s = app.state;
    let draft = s.arch.map(a => ({ ...a }));
    let autoplay = false, lastAuto = 0, sampleIdx = null;

    const netCanvas = h("canvas.net-canvas");
    const sampleInfo = h("div.small.muted");
    const editor = h("div.layer-list");
    const summary = h("div.table-wrap");
    const applyBtn = h("button.btn.primary", { on: { click: apply } }, icon("check"), "Apply architecture");
    const draftNote = h("div.small.muted");
    const actCanvas = h("canvas.chart.sm");
    const autoBtn = h("button.btn", { on: { click: () => { autoplay = !autoplay; autoBtn.classList.toggle("primary", autoplay); autoBtn.lastChild.textContent = autoplay ? "Stop auto-play" : "Auto-play"; } } }, icon("play"), h("span", "Auto-play"));

    const el = h("div.stack",
      h("div.card",
        h("div.card-head", icon("network"), h("h3", "Network graph"), h("span.hint", "line width = |weight| · cyan = positive · orange = negative · hover a neuron"),
          h("div.actions",
            h("button.btn", { on: { click: () => propagate() } }, icon("spark"), "Propagate a test sample"),
            autoBtn)),
        netCanvas, sampleInfo),
      h("div.grid.g-main",
        h("div.card",
          h("div.card-head", icon("layers"), h("h3", "Layer designer"), h("span.hint", "changes take effect when applied; weights are re-initialised")),
          editor,
          h("div.row", { style: { marginTop: "12px" } },
            h("button.btn", { on: { click: addLayer } }, icon("plus"), "Add hidden layer"),
            h("div.grow"), draftNote, applyBtn)),
        h("div.stack",
          h("div.card", h("div.card-head", icon("cpu"), h("h3", "Parameters by layer")), summary),
          h("div.card", h("div.card-head", icon("training"), h("h3", "Activation functions"), h("span.hint", "f(z) for z in [−3, 3]")), actCanvas,
            h("div.stack.small", { style: { marginTop: "10px", gap: "6px" } },
              Object.entries(ACT_INFO).map(([k, v]) => h("div", h("span.tag", { style: { color: ACT_COLORS[k] } }, k), " ", h("span.muted", v))))))));

    const viz = new NC.NetViz(netCanvas, { maxShow: 12 });
    const actChart = new NC.charts.LineChart(actCanvas, { yMin: -1.1, yMax: 3, xFormat: v => v.toFixed(0) });
    actChart.setData(Object.keys(actFn).map(k => ({ label: k, color: ACT_COLORS[k], points: Array.from({ length: 61 }, (_, i) => { const z = -3 + i * 0.1; return [z, actFn[k](z)]; }) })));

    function propagate(i) {
      const pool = s.split.test.length ? s.split.test : s.split.train;
      sampleIdx = i ?? pool[Math.floor(Math.random() * pool.length)];
      viz.setInput(s.Xs[sampleIdx]);
      const p = s.model.predictProba(s.Xs[sampleIdx]), k = NC.argmax(p);
      NC.ui.set(sampleInfo, `Row #${sampleIdx} · actual `, h("b", String(s.data.classNames[s.data.y[sampleIdx]])), " · predicted ", h("b", { style: { color: k === s.data.y[sampleIdx] ? "var(--ok)" : "var(--bad)" } }, `${s.data.classNames[k]} (${fmt.pct(p[k])})`),
        s.modelInfo.trained ? "" : " · model is untrained, so outputs are near random");
    }

    function addLayer() {
      if (draft.length >= app.MAX_HIDDEN_LAYERS) return toast(`At most ${app.MAX_HIDDEN_LAYERS} hidden layers.`, "warn");
      draft.push({ units: draft.length ? draft[draft.length - 1].units : 16, activation: draft.length ? draft[draft.length - 1].activation : "relu" });
      renderEditor();
    }

    function apply() {
      try {
        app.setArch(draft);
        toast(`Architecture applied: ${app.sizes().join(" → ")}. Train it in the Training Studio.`, "ok");
      } catch (e) { toast(e.message, "error"); }
    }

    function renderEditor() {
      const d = s.data, locked = app.isTraining;
      const fixed = (idx, name, sub, right) => h("div.layer-item.fixed", h("span.idx", idx), h("div.name", name, h("small", sub)), h("span.mono.small", right), h("span.small.muted", ""), h("span"));
      NC.ui.set(editor, 
        fixed("in", "Input layer", `${d.featureNames.length} features from ${d.title}`, `${d.featureNames.length}`),
        ...draft.map((layer, i) => {
          const units = h("input", { type: "number", min: 1, max: app.MAX_UNITS, step: 1, value: layer.units, disabled: locked, "aria-label": `Neurons in hidden layer ${i + 1}` });
          units.addEventListener("input", () => {
            const v = Number(units.value);
            const ok = Number.isInteger(v) && v >= 1 && v <= app.MAX_UNITS;
            units.classList.toggle("invalid", !ok);
            if (ok) { layer.units = v; renderDraftNote(); }
          });
          const act = h("select", { disabled: locked, "aria-label": `Activation for hidden layer ${i + 1}` }, NC.ACTIVATIONS.map(a => h("option", { value: a, selected: a === layer.activation }, a)));
          act.addEventListener("change", () => { layer.activation = act.value; renderDraftNote(); });
          return h("div.layer-item",
            h("span.idx", i + 1), h("div.name", `Hidden ${i + 1}`, h("small", ACT_INFO[layer.activation].split(".")[0])),
            units, act,
            h("button.icon-btn", { title: "Remove layer", disabled: locked, on: { click: () => { draft.splice(i, 1); renderEditor(); } } }, icon("trash")));
        }),
        fixed("out", "Output layer", `softmax over ${d.classNames.length} classes`, `${d.classNames.length}`));
      applyBtn.disabled = locked;
      renderDraftNote();
    }

    function renderDraftNote() {
      const sizes = [s.data.featureNames.length, ...draft.map(a => a.units), s.data.classNames.length];
      let params = 0;
      for (let l = 0; l < sizes.length - 1; l++) params += sizes[l] * sizes[l + 1] + sizes[l + 1];
      const changed = JSON.stringify(draft) !== JSON.stringify(s.arch);
      draftNote.textContent = app.isTraining ? "Pause or stop training to edit." : changed ? `Draft: ${sizes.join(" → ")} · ${fmt.int(params)} params` : "No pending changes";
      applyBtn.disabled = app.isTraining || !changed;
    }

    function renderSummary() {
      const m = s.model;
      const rows = m.W.map((W, l) => {
        const isOut = l === m.W.length - 1;
        return h("tr", h("td", isOut ? "Output" : `Hidden ${l + 1}`), h("td.num", m.sizes[l + 1]), h("td", isOut ? "softmax" : m.activations[l]),
          h("td.num", `${m.sizes[l]}×${m.sizes[l + 1]}`), h("td.num", fmt.int(W.length + m.b[l].length)));
      });
      NC.ui.set(summary, h("table",
        h("thead", h("tr", h("th", "Layer"), h("th.num", "Units"), h("th", "Activation"), h("th.num", "Weights"), h("th.num", "Params"))),
        h("tbody", rows, h("tr", h("td", h("b", "Total")), h("td"), h("td"), h("td"), h("td.num", h("b", fmt.int(m.nParams)))))));
    }

    function all() {
      viz.setModel(s.model, { featureNames: s.data.featureNames, classNames: s.data.classNames });
      viz.pulse = app.isTraining;
      propagate(sampleIdx != null && sampleIdx < s.Xs.length ? sampleIdx : undefined);
      renderSummary();
      renderEditor();
    }
    all();

    return {
      el,
      update(ev) {
        if (ev === "model" || ev === "dataset" || ev === "prep") { draft = s.arch.map(a => ({ ...a })); all(); }
        else if (ev === "train-state") { viz.pulse = app.isTraining; renderEditor(); }
        else if (ev === "tick") { if (sampleIdx != null) viz.acts = s.model.forward(s.Xs[sampleIdx]).a; viz.refresh(); }
      },
      frame(now) {
        if (autoplay && now - lastAuto > 2600) { lastAuto = now; propagate(); }
        viz.frame(now);
      },
      destroy() { viz.destroy(); actChart.destroy(); },
    };
  };
})(window.NC);
