/* Performance Analytics: held-out evaluation of the current model */
(function (NC) {
  "use strict";
  const { h, icon, fmt, kpi, classColor } = NC.ui;

  NC.views.analytics = function (app) {
    const s = app.state;
    let split = "test", normalize = false;
    const el = h("div.stack");
    let roc = null;

    function render() {
      if (roc) { roc.destroy(); roc = null; }
      if (!s.modelInfo.trained || !s.eval) {
        NC.ui.set(el, h("div.card", NC.ui.empty("analytics", "No trained model to evaluate yet",
          "Analytics are computed from the model's real predictions on held-out data. Train a model or load a pre-trained one first.",
          h("div.row", h("a.btn.primary", { href: "#/training" }, icon("play"), "Go to Training Studio"), h("a.btn", { href: "#/settings" }, "Load a model")))));
        return;
      }
      if (!s.eval[split]) split = s.eval.test ? "test" : s.eval.val ? "val" : "train";
      const ev = s.eval[split], r = ev.report, d = s.data, k = d.classNames.length;

      const seg = h("div.btn-group", ["test", "val", "train"].filter(n => s.eval[n]).map(n =>
        h("button" + (n === split ? ".on" : ""), { on: { click: () => { split = n; render(); } } }, `${n === "val" ? "Validation" : n[0].toUpperCase() + n.slice(1)} (${s.eval[n].idx.length})`)));

      const acc = n => (s.eval[n] ? fmt.pct(s.eval[n].report.accuracy) : "–");
      const gap = s.eval.train && s.eval.test ? s.eval.train.report.accuracy - s.eval.test.report.accuracy : NaN;

      /* confusion matrix */
      const cm = r.confusion, rowSums = cm.map(row => row.reduce((a, b) => a + b, 0));
      const maxCell = Math.max(...cm.flat(), 1);
      const cmEl = h("div.cm", { style: { gridTemplateColumns: `minmax(60px, 110px) repeat(${k}, minmax(0, 1fr))` } },
        h("div.head"), d.classNames.map(c => h("div.head", { title: String(c) }, String(c))),
        cm.map((row, i) => [h("div.head.row", { title: String(d.classNames[i]) }, String(d.classNames[i])), row.map((v, j) => {
          const frac = normalize ? (rowSums[i] ? v / rowSums[i] : 0) : v / maxCell;
          const diag = i === j;
          const bg = diag ? `rgba(61,220,151,${0.08 + 0.7 * frac})` : v ? `rgba(255,107,134,${0.1 + 0.7 * frac})` : "rgba(148,170,220,0.04)";
          return h("div.cell", { style: { background: bg }, title: `actual ${d.classNames[i]}, predicted ${d.classNames[j]}: ${v}` }, normalize ? fmt.pct(rowSums[i] ? v / rowSums[i] : 0, 0) : v);
        })]));

      /* per-class table */
      const classRows = d.classNames.map((c, i) => h("tr",
        h("td", h("span", { style: { color: classColor(i) } }, "● "), String(c)),
        h("td.num", fmt.num(r.precision[i], 3)), h("td.num", fmt.num(r.recall[i], 3)), h("td.num", fmt.num(r.f1[i], 3)), h("td.num", r.support[i])));

      /* confidence histogram */
      const bins = 10, ok = new Array(bins).fill(0), bad = new Array(bins).fill(0);
      ev.probs.forEach((p, j) => { const b = Math.min(bins - 1, Math.floor(p[ev.preds[j]] * bins)); (ev.preds[j] === ev.truth[j] ? ok : bad)[b]++; });
      const histMax = Math.max(...ok.map((v, i) => v + bad[i]), 1);
      const hist = h("div", { style: { display: "grid", gridTemplateColumns: `repeat(${bins}, 1fr)`, gap: "6px", alignItems: "end", height: "170px" } },
        ok.map((v, i) => h("div", { style: { display: "flex", flexDirection: "column", justifyContent: "flex-end", height: "100%" }, title: `confidence ${i * 10}–${i * 10 + 10}%: ${v} correct, ${bad[i]} wrong` },
          h("div", { style: { height: `${bad[i] / histMax * 100}%`, background: "var(--bad)", borderRadius: "4px 4px 0 0", opacity: 0.85 } }),
          h("div", { style: { height: `${v / histMax * 100}%`, background: "var(--ok)", borderRadius: bad[i] ? "0" : "4px 4px 0 0", opacity: 0.85 } }))));
      const histAxis = h("div", { style: { display: "grid", gridTemplateColumns: `repeat(${bins}, 1fr)`, gap: "6px", marginTop: "6px" } },
        Array.from({ length: bins }, (_, i) => h("div.small.muted.mono", { style: { textAlign: "center", fontSize: "10.5px" } }, `${i * 10}%`)));

      /* confident mistakes */
      const mistakes = ev.idx.map((row, j) => ({ row, j, conf: ev.probs[j][ev.preds[j]] })).filter(m => ev.preds[m.j] !== ev.truth[m.j]).sort((a, b) => b.conf - a.conf).slice(0, 8);

      const rocCanvas = h("canvas.chart");
      NC.ui.set(el, 
        s.splitNote ? h("div.note.warn", s.splitNote) : null,
        h("div.row.between", seg, h("span.small.muted", `${s.modelInfo.name} · evaluated on ${ev.idx.length} ${split === "test" ? "held-out " : ""}samples`)),
        h("div.grid.g-4",
          kpi("Accuracy", fmt.pct(r.accuracy, 2), `${ev.idx.length - ev.preds.filter((p, j) => p !== ev.truth[j]).length} of ${ev.idx.length} correct`, { icon: "target", tone: "ok" }),
          kpi("Macro F1", fmt.num(r.macro.f1, 3), `weighted ${fmt.num(r.weighted.f1, 3)}`, { icon: "analytics", tone: "accent" }),
          kpi("Macro precision / recall", h("span", fmt.num(r.macro.precision, 2), h("small", "/"), fmt.num(r.macro.recall, 2)), "averaged over classes", { icon: "layers" }),
          kpi(app.isBinary ? "ROC AUC" : "Log loss", app.isBinary ? fmt.num(ev.roc.auc, 3) : fmt.num(ev.loss, 4), app.isBinary ? `log loss ${fmt.num(ev.loss, 4)}` : "mean cross-entropy", { icon: "training" })),
        h("div.card", h("div.row", { style: { gap: "28px" } },
          h("div", h("div.small.muted", "Train accuracy"), h("div.kpi-value", acc("train"))),
          h("div", h("div.small.muted", "Validation accuracy"), h("div.kpi-value", acc("val"))),
          h("div", h("div.small.muted", "Test accuracy"), h("div.kpi-value", acc("test"))),
          h("div.grow"),
          h("div.small", { style: { maxWidth: "420px" } }, Number.isFinite(gap)
            ? (gap > 0.08 ? h("span", h("b", { style: { color: "var(--warn)" } }, "Possible overfitting: "), `train accuracy is ${fmt.pct(gap)} higher than test. Try L2, early stopping, or a smaller network.`)
              : h("span", h("b", { style: { color: "var(--ok)" } }, "Generalises well: "), `train/test accuracy gap is ${fmt.pct(Math.abs(gap))}.`))
            : ""))),
        h("div.grid.g-2",
          h("div.card",
            h("div.card-head", icon("overview"), h("h3", "Confusion matrix"), h("span.hint", "rows = actual · columns = predicted"),
              h("div.actions", h("label.check", h("input", { type: "checkbox", checked: normalize, on: { change: e => { normalize = e.target.checked; render(); } } }), "Row %"))),
            cmEl),
          h("div.card", h("div.card-head", icon("layers"), h("h3", "Per-class metrics")),
            h("div.table-wrap", h("table", h("thead", h("tr", h("th", "Class"), h("th.num", "Precision"), h("th.num", "Recall"), h("th.num", "F1"), h("th.num", "Support"))),
              h("tbody", classRows, h("tr", h("td", h("b", "Macro avg")), h("td.num", fmt.num(r.macro.precision, 3)), h("td.num", fmt.num(r.macro.recall, 3)), h("td.num", fmt.num(r.macro.f1, 3)), h("td.num", ev.idx.length))))))),
        h("div.grid.g-2",
          app.isBinary
            ? h("div.card", h("div.card-head", icon("analytics"), h("h3", "ROC curve"), h("span.hint", `positive class: "${d.classNames[1]}"`)), rocCanvas)
            : h("div.card", h("div.card-head", icon("analytics"), h("h3", "Confidence distribution"), h("span.hint", "confidence of each prediction; green = correct, red = wrong")), hist, histAxis),
          h("div.card", h("div.card-head", icon("alert"), h("h3", "Most confident mistakes"), h("span.hint", "where the model is wrong but sure")),
            mistakes.length
              ? h("div.table-wrap", h("table", h("thead", h("tr", h("th.num", "Row"), h("th", "Actual"), h("th", "Predicted"), h("th.num", "Confidence"))),
                h("tbody", mistakes.map(m => h("tr", h("td.num", m.row), h("td", String(d.classNames[ev.truth[m.j]])), h("td", { style: { color: "var(--bad)" } }, String(d.classNames[ev.preds[m.j]])), h("td.num", fmt.pct(m.conf)))))))
              : NC.ui.empty("check", "No mistakes on this split", "Every sample in this split was classified correctly."))));

      if (app.isBinary) {
        roc = new NC.charts.LineChart(rocCanvas, { xMin: 0, xMax: 1, yMin: 0, yMax: 1, diagonal: true, xLabel: "false positive rate", yFormat: v => v.toFixed(1) });
        roc.setData([{ label: "true positive rate", color: "#38d9f5", points: ev.roc.points, fill: true }]);
      }
    }

    render();
    return {
      el,
      update(ev) { if (["eval", "trained", "model", "dataset"].includes(ev)) render(); },
      destroy() { if (roc) roc.destroy(); },
    };
  };
})(window.NC);
