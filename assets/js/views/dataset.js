/* Dataset Explorer: choose, upload, inspect and preprocess data */
(function (NC) {
  "use strict";
  const { h, icon, fmt, toast, classColor, readFile } = NC.ui;
  const MAX_UPLOAD = 15e6;

  NC.views.dataset = function (app) {
    const s = app.state;
    const el = h("div.stack");
    let scatter = null;
    let pendingUpload = null;

    function render() {
      if (scatter) { scatter.destroy(); scatter = null; }
      const d = s.data;
      const counts = d.classNames.map((_, c) => d.y.filter(v => v === c).length);
      const maxCount = Math.max(...counts);

      /* catalog */
      const cards = app.datasetCatalog().map(c => h("button.ds-card" + (d.key === c.key && d.kind !== "upload" ? ".active" : ""), {
        on: { click: () => { try { app.loadDataset(c.key); toast(`Loaded ${c.title}. The model was re-initialised for its shape.`, "ok"); } catch (e) { toast(e.message, "error"); } } },
      }, h("div.row.between", h("span.ds-title", c.title), h("span.tag", c.domain)), h("div.ds-desc", c.description),
        h("div.ds-meta", c.kind === "builtin" ? "real data · UCI" : "synthetic · 400 points")));

      const fileInput = h("input", { type: "file", accept: ".csv,text/csv", style: { display: "none" } });
      const drop = h("div.dropzone", { tabindex: 0, role: "button", "aria-label": "Upload a CSV file" },
        icon("upload"), h("div", h("b", "Upload CSV"), " or drop it here"), h("div.small.muted", "Header row required · up to 20,000 rows · stays in your browser"));
      drop.addEventListener("click", () => fileInput.click());
      drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });
      drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
      drop.addEventListener("dragleave", () => drop.classList.remove("over"));
      drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); handleFile(e.dataTransfer.files[0]); });
      fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
      const uploadPanel = h("div");
      if (pendingUpload) uploadPanel.append(renderUploadConfig());

      /* preprocessing */
      const scaling = h("select", ["standard", "minmax", "none"].map(m => h("option", { value: m, selected: m === s.prep.scaling }, m)));
      const val = h("input", { type: "number", min: 0, max: 40, step: 1, value: Math.round(s.prep.val * 100) });
      const test = h("input", { type: "number", min: 0, max: 40, step: 1, value: Math.round(s.prep.test * 100) });
      const seed = h("input", { type: "number", min: 0, max: 99999, step: 1, value: s.prep.seed });
      const prepErr = h("div.note.bad", { style: { display: "none" } });
      const applyPrep = () => {
        try {
          const v = Number(val.value) / 100, t = Number(test.value) / 100, sd = Number(seed.value);
          if (![v, t, sd].every(Number.isFinite) || !Number.isInteger(sd) || sd < 0) throw new Error("Split percentages and seed must be valid numbers.");
          if (v < 0 || t < 0 || v > 0.4 || t > 0.4) throw new Error("Validation and test must each be between 0% and 40%.");
          if (t === 0) toast("With a 0% test split there is no held-out evaluation.", "warn");
          app.applyPrep({ scaling: scaling.value, val: v, test: t, seed: sd });
          toast("Preprocessing applied. The model was re-initialised.", "ok");
        } catch (e) { prepErr.textContent = e.message; prepErr.style.display = "block"; }
      };

      /* scatter */
      const fx = h("select"), fy = h("select");
      d.featureNames.forEach((n, j) => { fx.append(h("option", { value: j }, n)); fy.append(h("option", { value: j }, n)); });
      const best2 = pickInformative(d);
      fx.value = best2[0]; fy.value = best2[1];
      const scatterCanvas = h("canvas.chart.lg");

      /* tables */
      const statRows = d.featureNames.map((n, j) => {
        const st = NC.Data.featureStats(d.X, j);
        return h("tr", h("td", n), ...[st.mean, st.std, st.min, st.median, st.max].map(v => h("td.num", fmt.auto(v))));
      });
      const preview = d.X.slice(0, 50).map((x, i) => h("tr", h("td.num", i), ...Array.from(x.slice(0, 16), v => h("td.num", fmt.auto(v))), d.featureNames.length > 16 ? h("td", "…") : null,
        h("td", h("span", { style: { color: classColor(d.y[i]) } }, String(d.classNames[d.y[i]])))));

      NC.ui.set(el, 
        h("div.card", h("div.card-head", icon("dataset"), h("h3", "Datasets"), h("span.hint", "real UCI datasets and synthetic 2-D problems")),
          h("div.ds-grid", cards), h("div", { style: { marginTop: "12px" } }, drop, fileInput), uploadPanel),
        h("div.grid.g-3",
          h("div.card.stack",
            h("div.card-head", icon("info"), h("h3", d.title)),
            h("div.small", d.description), h("div.small.muted", "Source: ", d.source),
            h("div.row", h("span.pill", `${fmt.int(d.X.length)} rows`), h("span.pill", `${d.featureNames.length} features`), h("span.pill", `${d.classNames.length} classes`)),
            d.notes.length ? h("div.note", d.notes.map(n => h("div", n))) : null),
          h("div.card",
            h("div.card-head", icon("analytics"), h("h3", "Class balance")),
            h("div.bars", d.classNames.map((c, k) => h("div.bar-row", h("span.label", String(c)),
              h("div.bar-track", h("div.bar-fill", { style: { width: `${counts[k] / maxCount * 100}%`, background: classColor(k) } })),
              h("span.val", counts[k]))))),
          h("div.card",
            h("div.card-head", icon("shuffle"), h("h3", "Preprocessing")),
            h("div.form-grid",
              h("label.field", h("span", "Scaling"), scaling),
              h("label.field", h("span", "Split seed"), seed),
              h("label.field", h("span", "Validation %"), val),
              h("label.field", h("span", "Test %"), test)),
            prepErr,
            h("div.row.between", { style: { marginTop: "12px" } },
              h("span.small.muted", `${s.split.train.length} / ${s.split.val.length} / ${s.split.test.length} rows · stratified · scaler fitted on train only`),
              h("button.btn.primary.sm", { disabled: app.isTraining, on: { click: applyPrep } }, "Apply")))),
        d.image ? h("div.card", h("div.card-head", icon("playground"), h("h3", "Sample images"), h("span.hint", "first 40 rows")), thumbs(d)) : null,
        h("div.card",
          h("div.card-head", icon("analytics"), h("h3", "Feature scatter"), h("span.hint", "raw values, coloured by class"),
            h("div.actions", h("label.field", { style: { width: "170px" } }, fx), h("label.field", { style: { width: "170px" } }, fy))),
          scatterCanvas,
          h("div.legend", { style: { marginTop: "10px" } }, d.classNames.map((c, k) => h("span", h("i", { style: { background: classColor(k) } }), String(c))))),
        h("div.grid.g-2",
          h("div.card", h("div.card-head", h("h3", "Feature statistics")), h("div.table-wrap",
            h("table", h("thead", h("tr", h("th", "Feature"), ...["Mean", "Std", "Min", "Median", "Max"].map(c => h("th.num", c)))), h("tbody", statRows)))),
          h("div.card", h("div.card-head", h("h3", "Data preview"), h("span.hint", "first 50 rows")), h("div.table-wrap",
            h("table", h("thead", h("tr", h("th.num", "#"), ...d.featureNames.slice(0, 16).map(n => h("th.num", n.length > 12 ? n.slice(0, 11) + "…" : n)), d.featureNames.length > 16 ? h("th", "…") : null, h("th", "Class"))), h("tbody", preview))))));

      scatter = new NC.charts.PlaneMap(scatterCanvas, { xLabel: () => d.featureNames[fx.value], yLabel: () => d.featureNames[fy.value] });
      const draw = () => scatter.setPoints(d.X.map((x, i) => [x[fx.value], x[fy.value], d.y[i]]), d.classNames.map((_, k) => classColor(k)));
      fx.addEventListener("change", draw); fy.addEventListener("change", draw);
      draw();
    }

    async function handleFile(file) {
      try {
        if (!file) return;
        if (!/\.(csv|txt)$/i.test(file.name)) throw new Error("Please choose a .csv file.");
        const text = await readFile(file, MAX_UPLOAD);
        const table = NC.Data.parseCSV(text);
        pendingUpload = { name: file.name.replace(/\.[^.]+$/, ""), table };
        NC.ui.log("info", `Read ${file.name}: ${table.rows.length} rows, ${table.header.length} columns.`);
        render();
      } catch (e) { toast(e.message, "error", 7000); NC.ui.log("error", `Upload failed: ${e.message}`); }
    }

    function renderUploadConfig() {
      const { table, name } = pendingUpload;
      const target = h("select", table.header.map((c, i) => h("option", { value: c, selected: i === table.header.length - 1 }, c)));
      const missing = h("select", h("option", { value: "drop" }, "Drop rows with missing values"), h("option", { value: "mean" }, "Fill with column mean"));
      const err = h("div.note.bad", { style: { display: "none" } });
      return h("div.card", { style: { marginTop: "12px", boxShadow: "none" } },
        h("div.card-head", icon("upload"), h("h3", `Configure "${name}"`), h("span.hint", `${table.rows.length} rows · ${table.header.length} columns`)),
        h("div.form-grid", h("label.field", h("span", "Target (label) column"), target), h("label.field", h("span", "Missing values"), missing)),
        h("div.table-wrap", { style: { marginTop: "12px", maxHeight: "200px" } }, h("table",
          h("thead", h("tr", table.header.map(c => h("th", c)))), h("tbody", table.rows.slice(0, 6).map(r => h("tr", r.map(v => h("td", v))))))),
        err,
        h("div.row", { style: { marginTop: "12px", justifyContent: "flex-end" } },
          h("button.btn.ghost", { on: { click: () => { pendingUpload = null; render(); } } }, "Cancel"),
          h("button.btn.primary", { on: { click: () => {
            try {
              app.loadTable(table, name, { target: target.value, missing: missing.value });
              pendingUpload = null;
              toast(`Dataset "${name}" loaded: ${s.data.X.length} rows, ${s.data.classNames.length} classes.`, "ok");
            } catch (e) { err.textContent = e.message; err.style.display = "block"; }
          } } }, icon("check"), "Use this dataset")));
    }

    render();
    return {
      el,
      update(ev) { if (ev === "dataset" || ev === "prep" || ev === "train-state") render(); },
      destroy() { if (scatter) scatter.destroy(); },
    };
  };

  /** The two features whose class means are furthest apart (in std units): a sensible default scatter. */
  function pickInformative(d) {
    if (d.featureNames.length <= 2) return [0, Math.min(1, d.featureNames.length - 1)];
    const scores = d.featureNames.map((_, j) => {
      const st = NC.Data.featureStats(d.X, j);
      const means = d.classNames.map((_, c) => { let s = 0, n = 0; d.X.forEach((x, i) => { if (d.y[i] === c) { s += x[j]; n++; } }); return n ? s / n : 0; });
      return (Math.max(...means) - Math.min(...means)) / (st.std || 1);
    });
    const order = scores.map((v, j) => [j, v]).sort((a, b) => b[1] - a[1]);
    return [order[0][0], order[1][0]];
  }

  function thumbs(d) {
    const [gw, gh, max] = d.image;
    return h("div.thumbs", d.X.slice(0, 40).map((x, i) => {
      const c = h("canvas", { width: gw, height: gh });
      const ctx = c.getContext("2d"), img = ctx.createImageData(gw, gh);
      x.forEach((v, k) => { const g = v / max * 255; img.data.set([g, g, g, 255], k * 4); });
      ctx.putImageData(img, 0, 0);
      return h("figure", c, String(d.classNames[d.y[i]]));
    }));
  }
})(window.NC);
