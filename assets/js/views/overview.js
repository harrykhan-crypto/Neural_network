/* Overview dashboard */
(function (NC) {
  "use strict";
  const { h, icon, fmt, kpi } = NC.ui;

  /** Shared: loss series for a history object. */
  NC.lossSeries = hist => hist ? [
    { label: "train loss", color: "#38d9f5", data: hist.trainLoss, fill: true },
    { label: "val loss", color: "#9d8cff", data: hist.valLoss, dashed: true },
  ] : [];
  NC.accSeries = hist => hist ? [
    { label: "train acc", color: "#3ddc97", data: hist.trainAcc },
    { label: "val acc", color: "#ffa45c", data: hist.valAcc, dashed: true },
  ] : [];

  /** Shared: render a log list into an element and keep it updated. */
  NC.logPanel = () => {
    const box = h("div.log");
    const row = e => h("div", h("span.t", fmt.time(e.ts)), h("span." + e.level, e.level.toUpperCase()), h("span", e.msg));
    NC.ui.log.entries().slice(-80).reverse().forEach(e => box.appendChild(row(e)));
    const off = NC.ui.log.subscribe(e => { box.prepend(row(e)); while (box.children.length > 120) box.lastChild.remove(); });
    return { el: box, destroy: off };
  };

  NC.views.overview = function (app) {
    const s = app.state;
    const netCanvas = h("canvas.net-canvas.sm");
    const lossCanvas = h("canvas.chart");
    const kpis = h("div.grid.g-4");
    const pipeline = h("div.pipeline");
    const logp = NC.logPanel();
    const sampleNote = h("div.small.muted");

    const el = h("div.stack",
      h("div.hero",
        h("div",
          h("div.eyebrow", "Neural Network Intelligence Platform"),
          h("h2", "NEUROCORE ", h("span", "AI")),
          h("p", "Design, train and interrogate neural networks on real data, entirely in your browser. Every number on this dashboard comes from the model actually running: nothing is simulated."),
          h("div.row",
            h("a.btn.primary", { href: "#/training" }, icon("play"), "Open Training Studio"),
            h("button.btn", { on: { click: () => { try { app.loadPretrained("digits"); location.hash = "#/playground"; } catch (e) { NC.ui.toast(e.message, "error"); } } } }, icon("brain"), "Try the digit recognizer"),
            h("a.btn.ghost", { href: "#/architecture" }, icon("network"), "Explore architecture"))),
        h("div.stack", { style: { minWidth: "210px" } },
          h("div.small.muted", "ENGINE"),
          h("div.mono", "NumPy (Python) · JavaScript"),
          h("div.small.muted", "SHARED FORMAT"),
          h("div.mono", "neurocore-model v1 JSON"))),
      kpis,
      h("div.grid.g-main",
        h("div.card",
          h("div.card-head", icon("network"), h("h3", "Live network"), h("span.hint", "forward pass on held-out samples"),
            h("div.actions", h("a.btn.sm", { href: "#/architecture" }, "Open"))),
          netCanvas, sampleNote),
        h("div.card",
          h("div.card-head", icon("training"), h("h3", "Learning curve"), h("div.actions", h("div.legend", h("span", h("i", { style: { background: "#38d9f5" } }), "train"), h("span", h("i", { style: { background: "#9d8cff" } }), "validation")))),
          lossCanvas)),
      h("div.card", h("div.card-head", icon("layers"), h("h3", "Pipeline")), pipeline),
      h("div.card", h("div.card-head", icon("info"), h("h3", "Activity log"), h("span.hint", "everything the platform did this session")), logp.el));

    const viz = new NC.NetViz(netCanvas, { compact: false, maxShow: 9 });
    const chart = new NC.charts.LineChart(lossCanvas, { xLabel: "epoch", emptyText: "Train a model to see its learning curve" });
    let lastSample = 0;

    function sample() {
      const idx = s.split.test.length ? s.split.test : s.split.train;
      const i = idx[Math.floor(Math.random() * idx.length)];
      viz.setInput(s.Xs[i]);
      const p = s.model.predict(s.Xs[i]);
      sampleNote.textContent = `Sample #${i}: actual "${s.data.classNames[s.data.y[i]]}", model says "${s.data.classNames[p]}" ${p === s.data.y[i] ? "✓" : "✗"}`;
    }

    function renderKpis() {
      const ev = s.eval && s.eval.test, m = s.model;
      NC.ui.set(kpis, 
        kpi("Model", h("span", fmt.int(m.nParams), h("small", "params")), `${m.sizes.join(" → ")} · ${s.modelInfo.trained ? "trained" : "untrained"}`, { icon: "cpu" }),
        kpi("Dataset", h("span", fmt.int(s.data.X.length), h("small", "rows")), `${s.data.featureNames.length} features · ${s.data.classNames.length} classes · ${s.data.title}`, { icon: "dataset" }),
        kpi("Test accuracy", ev && s.modelInfo.trained ? fmt.pct(ev.report.accuracy) : "–", ev && s.modelInfo.trained ? `${ev.idx.length} held-out samples` : "Train or load a model to evaluate", { icon: "target", tone: ev && s.modelInfo.trained ? "ok" : "" }),
        kpi(app.isBinary ? "ROC AUC" : "Macro F1", ev && s.modelInfo.trained ? fmt.num(app.isBinary ? ev.roc.auc : ev.report.macro.f1, 3) : "–",
          ev && s.modelInfo.trained ? `precision ${fmt.num(ev.report.macro.precision, 3)} · recall ${fmt.num(ev.report.macro.recall, 3)}` : "Computed on the test split", { icon: "analytics", tone: ev && s.modelInfo.trained ? "accent" : "" }));
    }

    function renderPipeline() {
      const t = s.trainer, ev = s.eval && s.eval.test, trained = s.modelInfo.trained;
      const step = (ic, title, sub, state) => h("div.step" + (state ? "." + state : ""), h("div.ic", icon(state === "done" ? "check" : ic)), h("div", h("b", title), h("span", sub)));
      NC.ui.set(pipeline, 
        step("dataset", "Data", `${s.data.title}`, "done"),
        step("shuffle", "Preprocess", `${s.prep.scaling} · ${s.split.train.length}/${s.split.val.length}/${s.split.test.length}`, "done"),
        step("network", "Model", `${s.model.sizes.length - 2} hidden layers`, "done"),
        step("training", "Train", s.running ? `epoch ${t.epoch}` : trained ? (s.modelInfo.source === "python" ? "pre-trained (Python)" : `${t ? t.epoch : ""} epochs`) : "not started", s.running ? "active" : trained ? "done" : ""),
        step("analytics", "Evaluate", trained && ev ? `test acc ${fmt.pct(ev.report.accuracy)}` : "waiting", trained && ev ? "done" : ""));
    }

    function all() {
      viz.setModel(s.model, { featureNames: s.data.featureNames, classNames: s.data.classNames });
      viz.pulse = app.isTraining;
      sample(); lastSample = performance.now();
      renderKpis(); renderPipeline();
      chart.setData(NC.lossSeries(app.history()));
    }
    all();

    return {
      el,
      update(ev) {
        if (["model", "dataset", "prep", "trained"].includes(ev)) all();
        else if (ev === "tick") { chart.setData(NC.lossSeries(app.history())); renderPipeline(); viz.refresh(); }
        else if (ev === "train-state" || ev === "eval") { renderKpis(); renderPipeline(); viz.pulse = app.isTraining; }
      },
      frame(now) {
        if (NC.prefs.autoPropagate && !NC.prefs.reducedMotion && now - lastSample > 3800) { lastSample = now; sample(); }
        viz.frame(now);
      },
      destroy() { viz.destroy(); chart.destroy(); logp.destroy(); },
    };
  };

})(window.NC);
