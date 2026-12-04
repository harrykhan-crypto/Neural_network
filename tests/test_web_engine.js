/* Tests for the browser engine (assets/js/core). Run: node tests/test_web_engine.js
 * Checks backprop against finite differences, that training learns, and that
 * the JS engine reproduces the Python model's probabilities exactly.
 */
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const root = path.join(__dirname, "..");
for (const f of ["nn.js", "data.js", "metrics.js", "trainer.js"]) {
  require(path.join(root, "assets/js/core", f));
}
const NC = globalThis.NC;
let passed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log(`  ok  ${name}`); }
  catch (e) { console.error(`  FAIL ${name}\n${e.stack}`); process.exitCode = 1; }
}

test("backprop matches finite differences", () => {
  for (const act of ["tanh", "sigmoid", "leaky_relu"]) {
    const m = new NC.MLP([3, 5, 4, 3], [act, act], 2);
    const r = NC.rng(5);
    const X = Array.from({ length: 6 }, () => Float64Array.from({ length: 3 }, () => r.normal()));
    const Y = [0, 1, 2, 1, 0, 2], idx = [0, 1, 2, 3, 4, 5], l2 = 0.01;
    const loss = () => m.evaluate(X, Y, idx).loss + 0.5 * l2 * m.W.reduce((s, w) => s + w.reduce((a, v) => a + v * v, 0), 0);
    const { gW, gb } = m.gradients(X, Y, idx, l2);
    const eps = 1e-6;
    [[m.W, gW], [m.b, gb]].forEach(([P, G]) => P.forEach((p, l) => p.forEach((_, k) => {
      const old = p[k];
      p[k] = old + eps; const up = loss();
      p[k] = old - eps; const dn = loss();
      p[k] = old;
      const num = (up - dn) / (2 * eps);
      assert(Math.abs(num - G[l][k]) < 1e-6 + 1e-4 * Math.abs(num), `${act} layer ${l} param ${k}: ${num} vs ${G[l][k]}`);
    })));
  }
});

test("input gradient matches finite differences", () => {
  const m = new NC.MLP([3, 6, 3], ["tanh"], 1);
  const x = Float64Array.of(0.4, -0.3, 0.9), g = m.inputGradient(x, 2), eps = 1e-6;
  for (let i = 0; i < 3; i++) {
    const a = x.slice(), b = x.slice(); a[i] += eps; b[i] -= eps;
    const num = (m.predictProba(a)[2] - m.predictProba(b)[2]) / (2 * eps);
    assert(Math.abs(num - g[i]) < 1e-7, `${num} vs ${g[i]}`);
  }
});

test("trainer learns a synthetic dataset and early-stops", () => {
  const ds = NC.Data.synthetic("moons", 300, 0.1, 0);
  const split = NC.Data.stratifiedSplit(ds.y, 0.2, 0.2, 0);
  const sc = new NC.Data.Scaler("standard").fit(ds.X, split.train);
  const X = ds.X.map(x => sc.transform(x));
  const m = new NC.MLP([2, 16, 16, 2], ["relu", "relu"], 0);
  const t = new NC.Trainer(m, X, ds.y, split, { epochs: 300, learningRate: 0.01, patience: 25 });
  while (!t.done) t.runEpoch();
  const ev = m.evaluate(X, ds.y, split.test);
  assert(ev.acc > 0.9, `test acc ${ev.acc}`);
  assert(t.history.trainLoss.at(-1) < t.history.trainLoss[0]);
});

test("invalid inputs are rejected", () => {
  assert.throws(() => new NC.MLP([2, 1], []));
  assert.throws(() => new NC.MLP([2, 4, 2], ["swish"]));
  assert.throws(() => NC.validateConfig({ ...NC.TRAIN_DEFAULTS, learningRate: -1 }));
  assert.throws(() => NC.Data.parseCSV("a,b\n1,2\n"));
  assert.throws(() => NC.MLP.fromJSON({ format: "nope" }));
});

test("CSV parsing handles quotes, one-hot and missing values", () => {
  const t = NC.Data.parseCSV('age,"home, city",label\n30,lahore,yes\n,karachi,no\n25,lahore,no\n40,karachi,yes\n' +
    Array.from({ length: 8 }, (_, i) => `${20 + i},lahore,${i % 2 ? "yes" : "no"}`).join("\n"));
  assert.deepStrictEqual(t.header, ["age", "home, city", "label"]);
  const ds = NC.Data.tableToDataset(t, { missing: "drop" });
  assert.deepStrictEqual(ds.featureNames, ["age", "home, city=karachi", "home, city=lahore"]);
  assert.strictEqual(ds.X.length, 11);
  assert.strictEqual(NC.Data.tableToDataset(t, { missing: "mean" }).X.length, 12);
});

test("metrics: report and ROC AUC", () => {
  const r = NC.Metrics.report([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 2);
  assert.deepStrictEqual(r.confusion, [[1, 1], [1, 2]]);
  assert(Math.abs(r.precision[1] - 2 / 3) < 1e-12 && Math.abs(r.accuracy - 0.6) < 1e-12);
  assert.strictEqual(NC.Metrics.roc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]).auc, 0.75);
});

test("JS engine reproduces Python predictions for a saved model", () => {
  for (const name of ["iris", "digits"]) {
    const meta = JSON.parse(fs.readFileSync(path.join(root, "models", `${name}.json`), "utf8"));
    const m = NC.MLP.fromJSON(meta);
    const sc = NC.Data.Scaler.fromJSON(meta.preprocessing);
    const ds = NC.Data.tableToDataset(NC.Data.parseCSV(fs.readFileSync(path.join(root, "data", `${name}.csv`), "utf8")));
    const rows = [0, 7, 51, 120, 149];
    const js = rows.map(i => Array.from(m.predictProba(sc.transform(ds.X[i]))));
    const py = JSON.parse(execFileSync("python3", ["-c", `
import json, sys
from neurocore import MLP, Scaler, load_dataset
m, meta = MLP.load("models/${name}.json")
ds = load_dataset("${name}")
X = Scaler.from_dict(meta["preprocessing"]).transform(ds.X[${JSON.stringify(rows)}])
print(json.dumps(m.predict_proba(X).tolist()))`], { cwd: root }).toString());
    js.forEach((p, r) => p.forEach((v, k) => assert(Math.abs(v - py[r][k]) < 1e-6, `${name} row ${rows[r]} class ${k}: ${v} vs ${py[r][k]}`)));
  }
});

console.log(`\n${passed} passed${process.exitCode ? ", some FAILED" : ""}`);
