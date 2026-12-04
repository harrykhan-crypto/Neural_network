/* Model Settings: save/load/export, pre-trained models, preferences, logs */
(function (NC) {
  "use strict";
  const { h, icon, fmt, toast, download, readFile, store } = NC.ui;

  NC.views.settings = function (app) {
    const s = app.state;
    const el = h("div.stack");
    let logp = null;

    function render() {
      if (logp) logp.destroy();
      logp = NC.logPanel();
      const m = s.model, info = s.modelInfo;
      const saved = app.savedModel();
      const name = h("input", { type: "text", value: info.name, maxlength: 80, "aria-label": "Model name" });
      name.addEventListener("change", () => {
        const v = name.value.trim();
        if (!v) { name.classList.add("invalid"); return; }
        name.classList.remove("invalid"); info.name = v; NC.ui.log("info", `Model renamed to "${v}".`);
      });
      const fileInput = h("input", { type: "file", accept: ".json,application/json", style: { display: "none" } });
      fileInput.addEventListener("change", async () => {
        try {
          const text = await readFile(fileInput.files[0], 20e6);
          let json;
          try { json = JSON.parse(text); } catch (_) { throw new Error("That file is not valid JSON."); }
          app.importModel(json, "file");
          toast(`Loaded "${s.modelInfo.name}".`, "ok");
        } catch (e) { toast(e.message, "error", 8000); NC.ui.log("error", `Model import failed: ${e.message}`); }
        fileInput.value = "";
      });

      const pretrained = Object.entries(NC.BUNDLE.models).map(([key, d]) => {
        const t = d.metrics && d.metrics.test;
        return h("div.layer-item", { style: { gridTemplateColumns: "minmax(0,1fr) auto auto" } },
          h("div.name", d.name, h("small", `${d.layers.map(l => l.units).join(" → ")} · ${NC.BUNDLE.datasets[d.dataset] ? NC.BUNDLE.datasets[d.dataset].title : d.dataset} · trained with the Python CLI`)),
          h("span.mono.small", t ? `test acc ${fmt.pct(t.accuracy)}` : ""),
          h("button.btn.sm", { on: { click: () => { try { app.loadPretrained(key); toast(`Loaded "${d.name}".`, "ok"); } catch (e) { toast(e.message, "error"); } } } }, "Load"));
      });

      const motion = h("input", { type: "checkbox", checked: !NC.prefs.reducedMotion });
      motion.addEventListener("change", () => { NC.prefs.reducedMotion = !motion.checked; NC.savePrefs(); });
      const auto = h("input", { type: "checkbox", checked: NC.prefs.autoPropagate });
      auto.addEventListener("change", () => { NC.prefs.autoPropagate = auto.checked; NC.savePrefs(); });
      const budget = h("input", { type: "range", min: 4, max: 40, step: 1, value: NC.prefs.budgetMs });
      const budgetOut = h("output", `${NC.prefs.budgetMs} ms`);
      budget.addEventListener("input", () => { NC.prefs.budgetMs = Number(budget.value); budgetOut.textContent = `${budget.value} ms`; NC.savePrefs(); });

      NC.ui.set(el, 
        h("div.grid.g-2",
          h("div.card.stack",
            h("div.card-head", icon("cpu"), h("h3", "Current model")),
            h("label.field", h("span", "Name"), name),
            h("table", h("tbody",
              h("tr", h("td.muted", "Architecture"), h("td.mono", m.sizes.join(" → "))),
              h("tr", h("td.muted", "Activations"), h("td.mono", [...m.activations, "softmax"].join(", "))),
              h("tr", h("td.muted", "Parameters"), h("td.mono", fmt.int(m.nParams))),
              h("tr", h("td.muted", "Dataset"), h("td", s.data.title)),
              h("tr", h("td.muted", "Preprocessing"), h("td.mono", `${s.scaler.method} scaling`)),
              h("tr", h("td.muted", "Origin"), h("td", info.source === "python" ? "Trained with the Python CLI" : info.source === "file" ? "Loaded from file" : "Built in this browser")),
              h("tr", h("td.muted", "Status"), h("td", info.trained ? h("span.pill.ok", "trained") : h("span.pill", "untrained"))))),
            h("div.row",
              h("button.btn.primary", { on: { click: () => { download(`${info.name.replace(/[^\w-]+/g, "_").toLowerCase()}.json`, JSON.stringify(app.exportModel())); NC.ui.log("ok", "Model exported as JSON."); } } }, icon("download"), "Download model (.json)"),
              h("button.btn", { on: { click: () => fileInput.click() } }, icon("upload"), "Load model file"), fileInput),
            h("div.small.muted", "The JSON file contains the architecture, weights, scaler, class names, the exact data split and training history. It works with ", h("code", "python -m neurocore predict --model file.json"), ".")),
          h("div.stack",
            h("div.card", h("div.card-head", icon("brain"), h("h3", "Pre-trained models"), h("span.hint", "bundled with the app")), h("div.layer-list", pretrained)),
            h("div.card.stack",
              h("div.card-head", icon("restore"), h("h3", "Browser storage")),
              h("div.small", saved ? `Saved: "${saved.name}" (${saved.layers.map(l => l.units).join(" → ")}), ${fmt.date(Date.parse(saved.created))}` : "No model saved in this browser yet."),
              h("div.row",
                h("button.btn", { on: { click: () => { app.saveToBrowser(); render(); } } }, icon("download"), "Save current model"),
                h("button.btn", { disabled: !saved, on: { click: () => { try { app.importModel(saved, "browser"); toast("Restored the saved model.", "ok"); } catch (e) { toast(e.message, "error", 8000); } } } }, icon("restore"), "Restore saved"),
                h("button.btn.danger", { disabled: !saved, on: { click: () => { store.remove("savedModel"); render(); } } }, icon("trash"), "Forget"))))),
        h("div.grid.g-2",
          h("div.card.stack",
            h("div.card-head", icon("settings"), h("h3", "Preferences")),
            h("label.check", motion, "Animations (forward propagation, signal flow)"),
            h("label.check", auto, "Auto-propagate samples on the Overview"),
            h("label.field", h("span", "Training time per frame", budgetOut), budget),
            h("div.small.muted", "Higher values train faster but make the interface less smooth. Preferences are saved in this browser.")),
          h("div.card.stack",
            h("div.card-head", icon("info"), h("h3", "About")),
            h("div.small", "NeuroCore AI v1.0. The browser engine (", h("code", "assets/js/core"), ") and the Python package (", h("code", "neurocore/"), ") implement the same MLP and are tested against each other for identical predictions."),
            h("div.small.muted", "Real datasets: UCI Machine Learning Repository (Iris, Wine, Breast Cancer Wisconsin Diagnostic, Optical Recognition of Handwritten Digits)."),
            h("div.row", h("button.btn.danger.sm", { on: { click: () => { if (confirm("Reset preferences, saved model and experiment history?")) { ["prefs", "savedModel", "experiments"].forEach(k => store.remove(k)); location.reload(); } } } }, icon("reset"), "Reset all local data")))),
        h("div.card", h("div.card-head", icon("info"), h("h3", "System log"),
          h("div.actions", h("button.btn.sm", { on: { click: () => download("neurocore-log.txt", NC.ui.log.entries().map(e => `${new Date(e.ts).toISOString()} ${e.level.toUpperCase()} ${e.msg}`).join("\n"), "text/plain") } }, icon("download"), "Export log"))),
          logp.el));
    }

    render();
    return {
      el,
      update(ev) { if (["model", "dataset", "trained", "saved"].includes(ev)) render(); },
      destroy() { if (logp) logp.destroy(); },
    };
  };
})(window.NC);
