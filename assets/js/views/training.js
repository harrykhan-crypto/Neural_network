/* Training Studio */
(function (NC) {
  "use strict";
  const { h, icon, fmt, toast } = NC.ui;

  const FIELDS = [
    ["optimizer", "Optimizer", "select", NC.OPTIMIZERS, "Adam adapts the step size per weight; SGD is plain gradient descent."],
    ["learningRate", "Learning rate", "number", { min: 0.0001, max: 10, step: 0.001 }, "Step size of each update. Too high diverges, too low crawls."],
    ["batchSize", "Batch size", "number", { min: 1, max: 4096, step: 1 }, "Samples per weight update."],
    ["epochs", "Max epochs", "number", { min: 1, max: 20000, step: 1 }, "Full passes over the training split."],
    ["l2", "L2 weight decay", "number", { min: 0, max: 1, step: 0.0001 }, "Penalises large weights to reduce overfitting."],
    ["patience", "Early stopping", "number", { min: 0, max: 5000, step: 1 }, "Stop after this many epochs without validation improvement (0 = off)."],
    ["seed", "Random seed", "number", { min: 0, max: 99999, step: 1 }, "Controls weight init and shuffling, for reproducible runs."],
  ];

  NC.views.training = function (app) {
    const s = app.state;
    const inputs = {};
    const formErr = h("div.note.bad", { style: { display: "none" } });
    const form = h("div.form-grid", FIELDS.map(([key, label, type, opt, help]) => {
      const inp = type === "select"
        ? h("select", opt.map(o => h("option", { value: o }, o)))
        : h("input", { type: "number", ...opt });
      inp.title = help;
      inp.addEventListener("change", () => commit(key, inp));
      inputs[key] = inp;
      return h("label.field", h("span", label), inp);
    }));

    const btnTrain = h("button.btn.primary", { on: { click: onTrain } }, icon("play"), h("span", "Train"));
    const btnStep = h("button.btn", { title: "Run exactly one epoch", on: { click: () => app.stepEpoch() } }, icon("step"), "Step");
    const btnStop = h("button.btn.danger", { on: { click: () => app.stopTraining() } }, icon("stop"), "Stop");
    const bar = h("div");
    const statusMsg = h("div.small.muted");
    const stats = h("div.grid.g-4");
    const lossCanvas = h("canvas.chart"), accCanvas = h("canvas.chart");
    const sideCanvas = h("canvas", { class: "net-canvas sm" });
    const sideTitle = h("h3");
    const sideHint = h("span.hint");
    const logTable = h("div.table-wrap", { style: { maxHeight: "300px" } });

    const el = h("div.stack",
      h("div.grid.g-side",
        h("div.stack",
          h("div.card", h("div.card-head", icon("settings"), h("h3", "Hyperparameters")), form, formErr,
            h("div.small.muted", { style: { marginTop: "10px" } }, "Architecture is edited in ", h("a", { href: "#/architecture" }, "Architecture"), "; splits and scaling in ", h("a", { href: "#/dataset" }, "Dataset Explorer"), ".")),
          h("div.card",
            h("div.card-head", icon("training"), h("h3", "Run control")),
            h("div.row", { style: { flexWrap: "nowrap" } }, btnTrain, btnStep, btnStop),
            h("div.progress", { style: { margin: "16px 0 8px" } }, bar),
            statusMsg)),
        h("div.stack",
          stats,
          h("div.grid.g-2",
            h("div.card", h("div.card-head", h("h3", "Loss"), h("span.hint", "cross-entropy, lower is better")), lossCanvas),
            h("div.card", h("div.card-head", h("h3", "Accuracy")), accCanvas)),
          h("div.card", h("div.card-head", icon("target"), sideTitle, sideHint), sideCanvas))),
      h("div.card", h("div.card-head", icon("clock"), h("h3", "Epoch log"), h("span.hint", "most recent first")), logTable));

    const lossChart = new NC.charts.LineChart(lossCanvas, { xLabel: "epoch", emptyText: "Press Train to start" });
    const accChart = new NC.charts.LineChart(accCanvas, { xLabel: "epoch", yMin: 0, yMax: 1, yFormat: v => `${Math.round(v * 100)}%`, emptyText: "Press Train to start" });
    let side = null, lastSide = 0;

    function commit(key, inp) {
      const raw = inp.value;
      const v = key === "optimizer" ? raw : Number(raw);
      try {
        if (key !== "optimizer" && (raw === "" || !Number.isFinite(v))) throw new Error(`${key} must be a number.`);
        app.setConfig({ [key]: ["batchSize", "epochs", "patience", "seed"].includes(key) ? Math.round(v) : v });
        inp.classList.remove("invalid"); formErr.style.display = "none";
      } catch (e) {
        inp.classList.add("invalid"); formErr.textContent = e.message; formErr.style.display = "block";
      }
    }

    function onTrain() {
      try {
        if (app.isTraining) app.pauseTraining();
        else app.startTraining();
      } catch (e) { toast(e.message, "error"); }
    }

    function buildSide() {
      if (side) side.destroy();
      if (s.data.featureNames.length === 2) {
        sideCanvas.className = "chart lg";
        sideTitle.textContent = "Decision boundary";
        sideHint.textContent = "background = model's prediction over the input plane, updated live";
        side = new NC.charts.PlaneMap(sideCanvas, { xLabel: () => s.data.featureNames[0], yLabel: () => s.data.featureNames[1] });
        side.setPoints(s.data.X.map((x, i) => [x[0], x[1], s.data.y[i]]), s.data.classNames.map((_, i) => NC.ui.classColor(i)));
        side.kind = "plane";
      } else {
        sideCanvas.className = "net-canvas sm";
        sideTitle.textContent = "Network weights";
        sideHint.textContent = "the boundary view needs 2 features; showing live weights instead";
        side = new NC.NetViz(sideCanvas, { compact: false, maxShow: 8 });
        side.setModel(s.model, { featureNames: s.data.featureNames, classNames: s.data.classNames });
        side.kind = "net";
      }
      refreshSide();
    }
    function refreshSide() {
      if (!side) return;
      if (side.kind === "plane") side.setField((a, b) => s.model.predictProba(s.scaler.transform([a, b])));
      else { side.setModel(s.model, { featureNames: s.data.featureNames, classNames: s.data.classNames }); side.pulse = app.isTraining; }
    }

    function syncForm() {
      for (const [key] of FIELDS) {
        inputs[key].value = s.config[key];
        inputs[key].disabled = app.isTraining;
        inputs[key].classList.remove("invalid");
      }
    }

    function renderControls() {
      const t = s.trainer;
      const paused = t && t.status === "paused";
      NC.ui.set(btnTrain, icon(app.isTraining ? "pause" : "play"), h("span", app.isTraining ? "Pause" : paused ? "Resume" : t && t.done ? "Retrain" : "Train"));
      btnStep.disabled = app.isTraining;
      btnStop.disabled = !(app.isTraining || paused);
      const p = t ? t.progress : 0;
      bar.style.width = `${(p * 100).toFixed(1)}%`;
      if (!t) statusMsg.textContent = s.modelInfo.trained && s.modelInfo.source === "python"
        ? "Showing a model pre-trained with the Python CLI. Train to replace it with a fresh run."
        : "Ready. Training starts from freshly initialised weights.";
      else if (app.isTraining) statusMsg.textContent = `Training… epoch ${t.epoch} of ${t.config.epochs}`;
      else if (paused) statusMsg.textContent = `Paused at epoch ${t.epoch}. Resume, step, or stop.`;
      else statusMsg.textContent = t.stopReason;
    }

    function renderStats() {
      const hist = app.history(), t = s.trainer;
      const last = a => (a && a.length ? a[a.length - 1] : NaN);
      const ms = t && t.history.ms.length ? t.history.ms.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, t.history.ms.length) : NaN;
      const remaining = t && !t.done ? (t.config.epochs - t.epoch) * ms : 0;
      NC.ui.set(stats, 
        NC.ui.kpi("Epoch", h("span", hist ? hist.trainLoss.length : 0, h("small", `/ ${s.config.epochs}`)), t && t.best.epoch ? `best val loss at epoch ${t.best.epoch}` : "", { icon: "clock" }),
        NC.ui.kpi("Train loss", fmt.num(last(hist && hist.trainLoss), 4), `accuracy ${fmt.pct(last(hist && hist.trainAcc))}`, { icon: "training" }),
        NC.ui.kpi("Validation loss", fmt.num(last(hist && hist.valLoss), 4), `accuracy ${fmt.pct(last(hist && hist.valAcc))}`, { icon: "target", tone: "accent" }),
        NC.ui.kpi("Speed", Number.isFinite(ms) ? h("span", ms.toFixed(1), h("small", "ms/epoch")) : "–", t ? (t.done ? `total ${fmt.ms(t.elapsed)}` : `ETA ${fmt.ms(remaining)}`) : "", { icon: "cpu" }));
    }

    function renderLog() {
      const hist = app.history();
      if (!hist || !hist.trainLoss.length) { NC.ui.set(logTable, NC.ui.empty("clock", "No epochs yet", "Metrics for every epoch appear here once training starts.")); return; }
      const n = hist.trainLoss.length, rows = [];
      for (let i = n - 1; i >= Math.max(0, n - 60); i--) {
        rows.push(h("tr", h("td.num", i + 1), h("td.num", fmt.num(hist.trainLoss[i], 4)), h("td.num", fmt.pct(hist.trainAcc[i])),
          h("td.num", fmt.num(hist.valLoss[i], 4)), h("td.num", fmt.pct(hist.valAcc[i])),
          h("td.num", i > 0 && Number.isFinite(hist.valLoss[i]) ? (hist.valLoss[i] < hist.valLoss[i - 1] ? "▼" : "▲") : "")));
      }
      NC.ui.set(logTable, h("table", h("thead", h("tr", ["Epoch", "Train loss", "Train acc", "Val loss", "Val acc", "Δ val"].map(c => h("th.num", c)))), h("tbody", rows)));
    }

    function charts() {
      const hist = app.history();
      lossChart.setData(NC.lossSeries(hist));
      accChart.setData(NC.accSeries(hist));
    }

    function all() { syncForm(); renderControls(); renderStats(); charts(); renderLog(); buildSide(); }
    all();

    return {
      el,
      update(ev) {
        if (ev === "tick") {
          renderControls(); renderStats(); charts();
          const now = performance.now();
          if (now - lastSide > 220) { lastSide = now; refreshSide(); renderLog(); }
        } else if (ev === "train-state" || ev === "trained") { syncForm(); renderControls(); renderStats(); charts(); renderLog(); refreshSide(); }
        else if (ev === "config") syncForm();
        else if (["model", "dataset", "prep"].includes(ev)) all();
      },
      frame(now) { if (side && side.kind === "net") side.frame(now); },
      destroy() { lossChart.destroy(); accChart.destroy(); if (side) side.destroy(); },
    };
  };
})(window.NC);
