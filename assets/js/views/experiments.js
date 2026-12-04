/* Experiment History: every completed training run, compared */
(function (NC) {
  "use strict";
  const { h, icon, fmt, toast, download } = NC.ui;
  const COLORS = ["#38d9f5", "#ffa45c", "#9d8cff", "#3ddc97", "#ff6fae"];

  NC.views.experiments = function (app) {
    const s = app.state;
    const selected = new Set();
    const el = h("div.stack");
    let chart = null;

    function render() {
      if (chart) { chart.destroy(); chart = null; }
      const exps = s.experiments;
      [...selected].forEach(id => { if (!exps.some(e => e.id === id)) selected.delete(id); });
      if (!selected.size) exps.slice(0, 3).forEach(e => selected.add(e.id));
      if (!exps.length) {
        NC.ui.set(el, h("div.card", NC.ui.empty("experiments", "No experiments yet",
          "Each training run you complete in the Training Studio is recorded here automatically, with its configuration, learning curves and held-out metrics.",
          h("a.btn.primary", { href: "#/training" }, icon("play"), "Run your first experiment"))));
        return;
      }
      const best = exps.filter(e => e.test).sort((a, b) => b.test.acc - a.test.acc || a.test.loss - b.test.loss)[0];
      const chartCanvas = h("canvas.chart.lg");

      const rows = exps.map(e => {
        const cb = h("input", { type: "checkbox", checked: selected.has(e.id), "aria-label": "Compare this run" });
        cb.addEventListener("change", () => {
          if (cb.checked) { if (selected.size >= 5) { cb.checked = false; return toast("Compare up to 5 runs at a time.", "warn"); } selected.add(e.id); }
          else selected.delete(e.id);
          drawChart();
        });
        const statusPill = e.status === "error" ? h("span.pill.bad", "diverged") : e.status === "stopped" ? h("span.pill.warn", e.reason.startsWith("Early") ? "early stop" : "stopped") : h("span.pill.ok", "done");
        return h("tr",
          h("td", cb),
          h("td", fmt.date(e.ts), e === best ? h("span.pill.ok", { style: { marginLeft: "8px" } }, "best") : null),
          h("td", e.datasetTitle),
          h("td.mono", e.sizes.join("·")),
          h("td", `${e.config.optimizer} · lr ${e.config.learningRate} · bs ${e.config.batchSize}${e.config.l2 ? ` · L2 ${e.config.l2}` : ""}`),
          h("td.num", e.epochs), h("td", statusPill),
          h("td.num", e.val ? fmt.num(e.val.loss, 4) : "–"),
          h("td.num", e.test ? fmt.pct(e.test.acc) : "–"),
          h("td.num", e.test ? fmt.num(e.test.f1, 3) : "–"),
          h("td.num", fmt.ms(e.ms)),
          h("td", h("div.row", { style: { flexWrap: "nowrap", gap: "4px" } },
            h("button.btn.sm", { title: "Load this configuration", on: { click: () => { try { app.restoreExperiment(e.id); toast("Configuration restored. Press Train to reproduce the run.", "ok"); location.hash = "#/training"; } catch (err) { toast(err.message, "error"); } } } }, icon("restore"), "Restore"),
            h("button.icon-btn", { title: "Delete run", on: { click: () => app.deleteExperiment(e.id) } }, icon("trash")))));
      });

      NC.ui.set(el, 
        h("div.grid.g-4",
          NC.ui.kpi("Runs recorded", exps.length, "stored in this browser", { icon: "experiments" }),
          NC.ui.kpi("Best test accuracy", best ? fmt.pct(best.test.acc) : "–", best ? `${best.datasetTitle} · ${best.sizes.join("·")}` : "", { icon: "target", tone: "ok" }),
          NC.ui.kpi("Datasets explored", new Set(exps.map(e => e.dataset)).size, [...new Set(exps.map(e => e.datasetTitle))].slice(0, 3).join(", "), { icon: "dataset" }),
          NC.ui.kpi("Total training time", fmt.ms(exps.reduce((a, e) => a + e.ms, 0)), `${fmt.int(exps.reduce((a, e) => a + e.epochs, 0))} epochs`, { icon: "clock" })),
        h("div.card",
          h("div.card-head", icon("analytics"), h("h3", "Validation loss comparison"), h("span.hint", "tick runs in the table to compare (max 5)")),
          chartCanvas, h("div.legend#exp-legend", { style: { marginTop: "10px" } })),
        h("div.card",
          h("div.card-head", icon("experiments"), h("h3", "All runs"),
            h("div.actions",
              h("button.btn.sm", { on: { click: () => download(`neurocore-experiments-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(exps, null, 2)) } }, icon("download"), "Export JSON"),
              h("button.btn.sm.danger", { on: { click: () => { if (confirm("Delete all recorded experiments?")) app.clearExperiments(); } } }, icon("trash"), "Clear all"))),
          h("div.table-wrap", { style: { maxHeight: "520px" } }, h("table",
            h("thead", h("tr", h("th"), h("th", "When"), h("th", "Dataset"), h("th", "Layers"), h("th", "Optimiser"), h("th.num", "Epochs"), h("th", "Status"), h("th.num", "Val loss"), h("th.num", "Test acc"), h("th.num", "Macro F1"), h("th.num", "Time"), h("th"))),
            h("tbody", rows))),
          h("div.small.muted", { style: { marginTop: "10px" } }, "Runs store configuration, curves and metrics, not weights. To keep a trained model, export it from Model Settings.")));

      chart = new NC.charts.LineChart(chartCanvas, { xLabel: "epoch", emptyText: "Select runs to compare" });
      drawChart();
    }

    function drawChart() {
      const runs = s.experiments.filter(e => selected.has(e.id));
      const series = runs.map((e, i) => {
        const n = e.epochs, c = e.curves.valLoss, step = c.length > 1 ? (n - 1) / (c.length - 1) : 1;
        return { label: `${e.datasetTitle} ${e.sizes.join("·")} (${fmt.date(e.ts)})`, color: COLORS[i], points: c.map((v, k) => [1 + k * step, v]) };
      });
      chart.setData(series);
      const leg = el.querySelector("#exp-legend");
      if (leg) NC.ui.set(leg, ...series.map(sr => h("span", h("i", { style: { background: sr.color } }), sr.label)));
    }

    render();
    return {
      el,
      update(ev) { if (ev === "experiments") render(); },
      destroy() { if (chart) chart.destroy(); },
    };
  };
})(window.NC);
