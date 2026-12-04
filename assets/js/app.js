/* NeuroCore AI application core: state, actions, evaluation, routing. */
(function (NC) {
  "use strict";
  const { h, icon, log, store, toast, fmt } = NC.ui;

  NC.prefs = Object.assign(
    { reducedMotion: matchMedia("(prefers-reduced-motion: reduce)").matches, budgetMs: 14, autoPropagate: true },
    store.get("prefs", {}));
  const savePrefs = () => store.set("prefs", NC.prefs);

  const SYNTHETIC = {
    circle: { title: "Circle", description: "Is the point inside the circle? Needs a curved boundary." },
    xor: { title: "XOR quadrants", description: "Same sign vs different sign: the classic non-linear problem." },
    moons: { title: "Two moons", description: "Interleaving half circles with noise." },
    spiral: { title: "Three spirals", description: "Hard: three interleaved spiral arms." },
    blobs: { title: "Gaussian blobs", description: "Three overlapping clusters, near-linear." },
  };
  const MAX_HIDDEN_LAYERS = 6, MAX_UNITS = 256;

  const app = {
    state: {
      data: null, prep: { scaling: "standard", val: 0.15, test: 0.15, seed: 0, missing: "drop" },
      split: null, scaler: null, Xs: null,
      arch: [{ units: 16, activation: "relu" }, { units: 16, activation: "relu" }],
      config: { ...NC.TRAIN_DEFAULTS, epochs: 150 },
      model: null, modelInfo: null, trainer: null, running: false, eval: null,
      loadedHistory: null, splitNote: "",
      experiments: store.get("experiments", []),
    },
    SYNTHETIC, MAX_HIDDEN_LAYERS, MAX_UNITS,
    _subs: new Map(),

    on(ev, fn) { if (!this._subs.has(ev)) this._subs.set(ev, new Set()); this._subs.get(ev).add(fn); return () => this._subs.get(ev).delete(fn); },
    emit(ev, data) { (this._subs.get(ev) || []).forEach(fn => { try { fn(data); } catch (e) { console.error(e); log("error", `UI update failed: ${e.message}`); } }); (this._subs.get("*") || []).forEach(fn => fn(ev, data)); },

    get isTraining() { return this.state.running; },
    get isBinary() { return this.state.data && this.state.data.classNames.length === 2; },
    history() {
      const t = this.state.trainer;
      return t && t.history.trainLoss.length ? t.history : this.state.loadedHistory;
    },

    /* ------------------------------------------------------------ datasets */
    datasetCatalog() {
      const real = Object.entries(NC.BUNDLE.datasets).map(([key, d]) => ({ key, kind: "builtin", ...d }));
      const syn = Object.entries(SYNTHETIC).map(([key, d]) => ({ key, kind: "synthetic", domain: "Synthetic 2-D", ...d }));
      return [...real, ...syn];
    },

    loadDataset(key, { keepModel = false, quiet = false } = {}) {
      let ds, meta;
      if (NC.BUNDLE.datasets[key]) {
        const b = NC.BUNDLE.datasets[key];
        ds = NC.Data.tableToDataset(NC.Data.parseCSV(b.csv), { target: b.target });
        meta = { key, kind: "builtin", title: b.title, description: b.description, source: b.source, domain: b.domain, image: b.image || null };
      } else if (SYNTHETIC[key]) {
        ds = NC.Data.synthetic(key, 400, 0.1, this.state.prep.seed);
        meta = { key, kind: "synthetic", ...SYNTHETIC[key], source: "Generated in the browser (seeded)", domain: "Synthetic 2-D", image: null };
      } else throw new Error(`Unknown dataset '${key}'.`);
      this._setData({ ...ds, ...meta }, { keepModel, quiet });
    },

    loadTable(table, name, opts) {
      const ds = NC.Data.tableToDataset(table, opts);
      this._setData({ ...ds, key: name, kind: "upload", title: name, description: `Uploaded CSV, target column "${opts.target}".`, source: "Your upload (stays in this browser)", domain: "Custom", image: null, table, target: opts.target });
    },

    _setData(data, { keepModel = false, quiet = false } = {}) {
      this.stopTraining(true);
      this.state.data = data;
      this.state.prep.missing = this.state.prep.missing || "drop";
      if (!quiet) log("info", `Dataset "${data.title}": ${data.X.length} rows, ${data.featureNames.length} features, ${data.classNames.length} classes.`);
      data.notes.forEach(n => log("info", n));
      this.applyPrep(this.state.prep, { keepModel, quiet: true });
      this.emit("dataset");
    },

    /** Split + scale. The scaler is fitted on the training rows only. */
    applyPrep(prep, { keepModel = false, quiet = false } = {}) {
      const p = { ...this.state.prep, ...prep };
      const d = this.state.data;
      const split = NC.Data.stratifiedSplit(d.y, p.val, p.test, p.seed);
      this.state.prep = p;
      this.state.split = split;
      this.state.scaler = new NC.Data.Scaler(p.scaling).fit(d.X, split.train);
      this.state.Xs = d.X.map(x => this.state.scaler.transform(x));
      this.state.splitNote = "";
      if (!quiet) log("info", `Preprocessing: ${p.scaling} scaling, split ${split.train.length}/${split.val.length}/${split.test.length} (train/val/test).`);
      if (!keepModel) this.buildModel();
      this.emit("prep");
    },

    /* --------------------------------------------------------------- model */
    sizes() { const d = this.state.data; return [d.featureNames.length, ...this.state.arch.map(a => a.units), d.classNames.length]; },

    validateArch(arch) {
      if (arch.length > MAX_HIDDEN_LAYERS) throw new Error(`At most ${MAX_HIDDEN_LAYERS} hidden layers.`);
      arch.forEach((a, i) => {
        if (!Number.isInteger(a.units) || a.units < 1 || a.units > MAX_UNITS) throw new Error(`Hidden layer ${i + 1}: neurons must be a whole number from 1 to ${MAX_UNITS}.`);
        if (!NC.ACTIVATIONS.includes(a.activation)) throw new Error(`Hidden layer ${i + 1}: unknown activation.`);
      });
      return arch;
    },

    setArch(arch) {
      this.validateArch(arch);
      this.stopTraining(true);
      this.state.arch = arch.map(a => ({ ...a }));
      this.buildModel();
    },

    buildModel() {
      const sizes = this.sizes();
      this.state.model = new NC.MLP(sizes, this.state.arch.map(a => a.activation), this.state.config.seed);
      this.state.modelInfo = { name: `${this.state.data.title} MLP`, source: "browser", trained: false, createdAt: Date.now() };
      this.state.trainer = null; this.state.eval = null; this.state.loadedHistory = null;
      log("info", `Model initialised: ${sizes.join(" → ")} (${fmt.int(this.state.model.nParams)} parameters).`);
      this.emit("model");
    },

    /* ------------------------------------------------------------ training */
    setConfig(cfg) {
      const next = NC.validateConfig({ ...this.state.config, ...cfg });
      this.state.config = next;
      this.emit("config");
    },

    startTraining() {
      const s = this.state;
      if (s.running) return;
      if (s.trainer && s.trainer.status === "paused") { s.running = true; s.trainer.status = "running"; log("info", "Training resumed."); this.emit("train-state"); return; }
      NC.validateConfig(s.config);
      this.buildModel();
      s.trainer = new NC.Trainer(s.model, s.Xs, s.data.y, s.split, s.config);
      s.running = true;
      const c = s.config;
      log("info", `Training started: ${c.optimizer}, lr ${c.learningRate}, batch ${c.batchSize}, ${c.epochs} epochs${c.l2 ? `, L2 ${c.l2}` : ""}${c.patience ? `, early stopping ${c.patience}` : ""}.`);
      this.emit("train-state");
    },
    pauseTraining() {
      const t = this.state.trainer;
      if (!this.state.running || !t) return;
      this.state.running = false; t.status = "paused";
      log("info", `Training paused at epoch ${t.epoch}.`);
      this.evaluate();
      this.emit("train-state");
    },
    stopTraining(silent = false) {
      const t = this.state.trainer;
      if (!t || t.done || (!this.state.running && t.status !== "paused")) return;
      this.state.running = false;
      t.status = "stopped"; t.stopReason = `Stopped by user at epoch ${t.epoch}.`;
      if (!silent) this._onTrainingEnd();
    },
    stepEpoch() {
      const s = this.state;
      if (s.running) return;
      if (!s.trainer || s.trainer.done) {
        this.buildModel();
        s.trainer = new NC.Trainer(s.model, s.Xs, s.data.y, s.split, s.config);
      }
      s.trainer.runEpoch();
      if (!s.trainer.done) s.trainer.status = "paused";
      this.evaluate();
      this.emit("tick");
      if (s.trainer.done) this._onTrainingEnd();
      else this.emit("train-state");
    },

    _frame(now) {
      const s = this.state;
      if (s.running && s.trainer) {
        try { s.trainer.runFor(NC.prefs.budgetMs); }
        catch (e) { s.trainer.status = "error"; s.trainer.stopReason = `Training error: ${e.message}`; }
        if (!this._lastTick || now - this._lastTick > 90 || s.trainer.done) { this._lastTick = now; this.emit("tick"); }
        if (s.trainer.done) { s.running = false; this._onTrainingEnd(); }
      }
    },

    _onTrainingEnd() {
      const t = this.state.trainer;
      const kind = t.status === "error" ? "error" : "ok";
      log(kind === "error" ? "error" : "ok", t.stopReason);
      if (t.status !== "error") {
        this.state.modelInfo = { ...this.state.modelInfo, trained: true, trainedAt: Date.now() };
        this.evaluate();
        const ev = this.state.eval.test || this.state.eval.val;
        const msg = ev ? `${t.stopReason} Test accuracy ${fmt.pct(ev.report.accuracy)}.` : t.stopReason;
        toast(msg, "ok");
        this._recordExperiment();
      } else toast(t.stopReason, "error", 7000);
      this.emit("train-state");
      this.emit("trained");
    },

    /* ---------------------------------------------------------- evaluation */
    evaluate() {
      const s = this.state, m = s.model, k = s.data.classNames.length;
      const out = {};
      for (const name of ["train", "val", "test"]) {
        const idx = s.split[name];
        if (!idx.length) continue;
        const probs = idx.map(i => m.predictProba(s.Xs[i]));
        const preds = probs.map(NC.argmax), truth = idx.map(i => s.data.y[i]);
        let loss = 0;
        probs.forEach((p, j) => { loss -= Math.log(p[truth[j]] + 1e-12); });
        const report = NC.Metrics.report(truth, preds, k);
        out[name] = { idx, probs, preds, truth, report, loss: loss / idx.length, roc: k === 2 ? NC.Metrics.roc(truth, probs.map(p => p[1])) : null };
      }
      s.eval = out;
      this.emit("eval");
      return out;
    },

    /** Predict raw (unscaled) input. Returns {probs, cls, xs}. */
    predictRaw(raw) {
      if (raw.some(v => !Number.isFinite(v))) throw new Error("Every input must be a number.");
      const xs = this.state.scaler.transform(raw);
      const probs = this.state.model.predictProba(xs);
      return { probs, cls: NC.argmax(probs), xs };
    },

    /** Local explanation: gradient × (input − training mean), in scaled units. */
    explain(xs, cls) {
      const g = this.state.model.inputGradient(xs, cls);
      const base = new Float64Array(xs.length);
      for (const i of this.state.split.train) for (let j = 0; j < xs.length; j++) base[j] += this.state.Xs[i][j] / this.state.split.train.length;
      return Array.from(g, (v, j) => v * (xs[j] - base[j]));
    },

    /* --------------------------------------------------------- persistence */
    exportModel() {
      const s = this.state, h = this.history(), ev = s.eval && s.eval.test;
      const snake = { epochs: s.config.epochs, learning_rate: s.config.learningRate, batch_size: s.config.batchSize, optimizer: s.config.optimizer, l2: s.config.l2, patience: s.config.patience, seed: s.config.seed, hidden: s.arch.map(a => a.units), activation: s.arch.map(a => a.activation), scaling: s.prep.scaling, val: s.prep.val, test: s.prep.test };
      return s.model.toJSON({
        name: s.modelInfo.name, created: new Date().toISOString(), dataset: s.data.key,
        features: s.data.featureNames, classes: s.data.classNames.map(String),
        preprocessing: s.scaler.toJSON(), config: snake,
        history: h ? { train_loss: h.trainLoss, val_loss: h.valLoss, train_acc: h.trainAcc, val_acc: h.valAcc } : null,
        metrics: ev ? { test: { accuracy: ev.report.accuracy, loss: ev.loss, macro: ev.report.macro, roc_auc: ev.roc ? ev.roc.auc : undefined } } : {},
        split: { train: s.split.train, val: s.split.val, test: s.split.test, seed: s.prep.seed },
        source: "browser",
      });
    },

    importModel(d, source = "file") {
      const model = NC.MLP.fromJSON(d);
      const s = this.state;
      this.stopTraining(true);
      if (d.dataset && NC.BUNDLE.datasets[d.dataset] && (!s.data || s.data.key !== d.dataset)) {
        this.loadDataset(d.dataset, { keepModel: true, quiet: true });
      } else if (d.dataset && SYNTHETIC[d.dataset] && d.source === "browser" && (!s.data || s.data.key !== d.dataset)) {
        this.loadDataset(d.dataset, { keepModel: true, quiet: true });
      }
      const nF = s.data.featureNames.length, nC = s.data.classNames.length;
      if (model.sizes[0] !== nF || model.sizes[model.sizes.length - 1] !== nC) {
        throw new Error(`This model expects ${model.sizes[0]} features and ${model.sizes.at(-1)} classes, but the current dataset "${s.data.title}" has ${nF} and ${nC}. Load the dataset it was trained on first.`);
      }
      if (Array.isArray(d.classes) && d.classes.join("|") !== s.data.classNames.map(String).join("|")) {
        log("warn", `Model class names (${d.classes.join(", ")}) differ from the dataset's; predictions use the dataset's order.`);
      }
      if (d.preprocessing) {
        s.scaler = NC.Data.Scaler.fromJSON(d.preprocessing);
        s.prep.scaling = d.preprocessing.method;
        s.Xs = s.data.X.map(x => s.scaler.transform(x));
      }
      const n = s.data.X.length, sp = d.split;
      const valid = sp && ["train", "val", "test"].every(k => Array.isArray(sp[k]) && sp[k].every(i => Number.isInteger(i) && i >= 0 && i < n));
      if (valid) {
        s.split = { train: sp.train, val: sp.val, test: sp.test };
        s.prep.val = +(sp.val.length / n).toFixed(2); s.prep.test = +(sp.test.length / n).toFixed(2);
        s.splitNote = "";
      } else {
        s.splitNote = "This model file does not record which rows it was trained on, so the test split may overlap its training data. Treat test metrics as optimistic.";
        log("warn", s.splitNote);
      }
      s.arch = model.activations.map((a, i) => ({ units: model.sizes[i + 1], activation: a }));
      const c = d.config || {};
      s.config = NC.validateConfig({
        ...s.config,
        ...(c.epochs ? { epochs: c.epochs } : {}), ...(c.learning_rate ? { learningRate: c.learning_rate } : {}),
        ...(c.batch_size ? { batchSize: c.batch_size } : {}), ...(c.optimizer ? { optimizer: c.optimizer } : {}),
        ...(c.l2 != null ? { l2: c.l2 } : {}), ...(c.patience != null ? { patience: c.patience } : {}), ...(c.seed != null ? { seed: c.seed } : {}),
      });
      const hist = d.history;
      s.loadedHistory = hist && hist.train_loss ? { trainLoss: hist.train_loss, valLoss: hist.val_loss || [], trainAcc: hist.train_acc || [], valAcc: hist.val_acc || [] } : null;
      s.model = model;
      s.trainer = null;
      s.modelInfo = { name: d.name || "Imported model", source: d.source === "python" ? "python" : source, trained: true, createdAt: d.created ? Date.parse(d.created) : Date.now() };
      log("ok", `Loaded model "${s.modelInfo.name}" (${model.sizes.join(" → ")}, ${fmt.int(model.nParams)} parameters, from ${s.modelInfo.source}).`);
      this.evaluate();
      this.emit("prep"); this.emit("model"); this.emit("config"); this.emit("dataset");
    },

    loadPretrained(key) {
      const d = NC.BUNDLE.models[key];
      if (!d) throw new Error(`No pre-trained model '${key}'.`);
      this.importModel(d, "python");
    },

    saveToBrowser() {
      if (store.set("savedModel", this.exportModel())) { log("ok", "Model saved in this browser."); toast("Model saved in this browser.", "ok"); this.emit("saved"); }
      else toast("Could not save: browser storage is full or disabled.", "error");
    },
    savedModel() { return store.get("savedModel", null); },

    /* ---------------------------------------------------------- experiments */
    _recordExperiment() {
      const s = this.state, t = s.trainer, ev = s.eval;
      const down = a => { const step = Math.max(1, Math.ceil(a.length / 150)); return a.filter((_, i) => i % step === 0 || i === a.length - 1).map(v => +v.toFixed(5)); };
      const exp = {
        id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, ts: Date.now(),
        dataset: s.data.key, datasetTitle: s.data.title, datasetKind: s.data.kind,
        sizes: s.model.sizes, arch: s.arch.map(a => ({ ...a })), config: { ...s.config }, prep: { ...s.prep },
        params: s.model.nParams, epochs: t.epoch, status: t.status, reason: t.stopReason, ms: t.elapsed,
        bestEpoch: t.best.epoch, bestValLoss: Number.isFinite(t.best.valLoss) ? t.best.valLoss : null,
        test: ev.test ? { acc: ev.test.report.accuracy, f1: ev.test.report.macro.f1, loss: ev.test.loss, auc: ev.test.roc ? ev.test.roc.auc : null } : null,
        val: ev.val ? { acc: ev.val.report.accuracy, loss: ev.val.loss } : null,
        curves: { trainLoss: down(t.history.trainLoss), valLoss: down(t.history.valLoss), valAcc: down(t.history.valAcc) },
      };
      s.experiments.unshift(exp);
      if (s.experiments.length > 40) s.experiments.length = 40;
      store.set("experiments", s.experiments);
      this.emit("experiments");
    },
    deleteExperiment(id) {
      this.state.experiments = this.state.experiments.filter(e => e.id !== id);
      store.set("experiments", this.state.experiments);
      this.emit("experiments");
    },
    clearExperiments() { this.state.experiments = []; store.remove("experiments"); log("info", "Experiment history cleared."); this.emit("experiments"); },
    restoreExperiment(id) {
      const e = this.state.experiments.find(x => x.id === id);
      if (!e) throw new Error("Experiment not found.");
      if (e.datasetKind === "upload") {
        if (!this.state.data || this.state.data.key !== e.dataset) throw new Error(`Upload "${e.dataset}" again in Dataset Explorer to restore this run.`);
      } else if (!this.state.data || this.state.data.key !== e.dataset) this.loadDataset(e.dataset, { quiet: true });
      this.state.arch = e.arch.map(a => ({ ...a }));
      this.state.config = NC.validateConfig({ ...e.config });
      this.applyPrep(e.prep, { quiet: true });
      log("info", `Restored configuration of run from ${fmt.date(e.ts)}. Weights are not stored with runs; press Train to reproduce it.`);
      this.emit("config");
    },
  };

  /* ================================================================ shell */
  const ROUTES = [
    ["overview", "Overview", "overview", "Platform summary and live model status"],
    ["architecture", "Architecture", "network", "Design the network and watch signals flow through it"],
    ["training", "Training Studio", "training", "Configure hyperparameters and train in real time"],
    ["playground", "Prediction Playground", "playground", "Feed your own inputs and see why the model decides"],
    ["dataset", "Dataset Explorer", "dataset", "Load, upload, inspect and preprocess data"],
    ["analytics", "Performance Analytics", "analytics", "Held-out evaluation: confusion matrix, precision, recall, F1"],
    ["experiments", "Experiment History", "experiments", "Every training run, compared side by side"],
    ["settings", "Model Settings", "settings", "Save, load and export models; preferences and logs"],
  ];

  let current = null;
  const content = () => document.getElementById("content");

  function statusPill() {
    const s = app.state, t = s.trainer;
    if (s.running) return h("span.pill.run", h("span.dot"), `Training · epoch ${t.epoch}/${t.config.epochs}`);
    if (t && t.status === "paused") return h("span.pill.warn", h("span.dot"), `Paused · epoch ${t.epoch}`);
    if (t && t.status === "error") return h("span.pill.bad", h("span.dot"), "Diverged");
    if (s.modelInfo && s.modelInfo.trained) return h("span.pill.ok", h("span.dot"), s.modelInfo.source === "python" ? "Trained · Python" : "Trained");
    return h("span.pill", h("span.dot"), "Untrained");
  }

  function renderTopbar(route) {
    const r = ROUTES.find(x => x[0] === route);
    const bar = document.getElementById("topbar");
    NC.ui.set(bar, 
      h("div", h("h1", r[1]), h("div.subtitle", r[3])),
      h("div.spacer"),
      app.state.data ? h("span.pill", icon("dataset"), app.state.data.title) : null,
      h("span#status-pill", statusPill()));
  }

  function navigate() {
    const route = (location.hash.replace("#/", "") || "overview").split("?")[0];
    const valid = ROUTES.some(r => r[0] === route) ? route : "overview";
    if (current) { try { current.destroy && current.destroy(); } catch (e) { console.error(e); } }
    document.querySelectorAll(".nav a").forEach(a => a.classList.toggle("active", a.dataset.route === valid));
    renderTopbar(valid);
    try {
      current = NC.views[valid](app);
      NC.ui.set(content(), current.el);
      content().style.animation = "none"; void content().offsetWidth; content().style.animation = "";
    } catch (e) {
      console.error(e);
      log("error", `Could not open ${valid}: ${e.message}`);
      NC.ui.set(content(), h("div.note.bad", `This section failed to load: ${e.message}`));
      current = null;
    }
    window.scrollTo(0, 0);
  }

  function buildShell() {
    const nav = h("nav.nav", h("div.nav-label", "Workspace"),
      ROUTES.map(([key, label, ic]) => h("a", { href: `#/${key}`, "data-route": key, title: label }, icon(ic), h("span", label))));
    NC.ui.set(document.body, 
      h("div.app",
        h("aside.sidebar",
          h("div.brand", h("div.brand-mark", icon("logo")), h("div", h("div.brand-name", "NEUROCORE AI"), h("div.brand-sub", "Neural Network Intelligence"))),
          nav,
          h("div.sidebar-foot", h("div", h("span.status-dot"), "Engine: in-browser, no server"), h("div", "v1.0 · same model format as Python"))),
        h("main.main", h("header.topbar#topbar"), h("section.content#content"))));
  }

  function boot() {
    buildShell();
    window.addEventListener("hashchange", navigate);
    app.on("*", ev => {
      if (current && current.update) { try { current.update(ev); } catch (e) { console.error(e); log("error", `View update failed: ${e.message}`); } }
      if (["train-state", "tick", "model", "trained", "dataset"].includes(ev)) {
        const pill = document.getElementById("status-pill");
        if (pill) NC.ui.set(pill, statusPill());
        if (ev === "dataset") renderTopbar((location.hash.replace("#/", "") || "overview"));
      }
    });
    window.addEventListener("error", e => log("error", `Unexpected error: ${e.message}`));
    try {
      app.loadDataset("iris", { quiet: true });
      app.loadPretrained("iris");
    } catch (e) {
      log("error", `Startup failed: ${e.message}`);
    }
    navigate();
    const loop = now => {
      app._frame(now);
      if (current && current.frame) { try { current.frame(now); } catch (e) { console.error(e); } }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    log("ok", "NeuroCore AI ready.");
  }

  NC.app = app;
  NC.views = NC.views || {};
  NC.savePrefs = savePrefs;
  NC.ROUTES = ROUTES;
  document.addEventListener("DOMContentLoaded", boot);
})(window.NC);
