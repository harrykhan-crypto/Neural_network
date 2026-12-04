/* End-to-end test of the dashboard in a real browser (Chromium via Playwright).
 *   npm install playwright   (once; or use a global install)
 *   node tests/test_dashboard_e2e.js [--screenshots DIR]
 * Exercises every section: training, prediction, upload, export/import, experiments.
 */
"use strict";
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const { chromium } = require("playwright");

const root = path.join(__dirname, "..");
const url = "file://" + path.join(root, "index.html");
const shotDir = process.argv.includes("--screenshots") ? process.argv[process.argv.indexOf("--screenshots") + 1] : null;

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  const go = async r => { await page.evaluate(r => (location.hash = "#/" + r), r); await page.waitForTimeout(400); };
  const state = fn => page.evaluate(fn);
  const shot = async name => { if (shotDir) await page.screenshot({ path: path.join(shotDir, `${name}.png`) }); };
  const trainUntilDone = async () => {
    await page.click("button:has-text('Train')");
    await page.waitForFunction(() => !NC.app.state.running && NC.app.state.trainer && NC.app.state.trainer.done, null, { timeout: 60000 });
  };
  let n = 0;
  const step = async (name, fn) => { await fn(); n++; console.log(`  ok  ${name}`); };

  await page.goto(url);
  await page.waitForTimeout(800);

  await step("boots with the pre-trained Iris model and real metrics", async () => {
    const acc = await state(() => NC.app.state.eval.test.report.accuracy);
    assert(acc > 0.9, `iris test acc ${acc}`);
    assert((await page.textContent("#content")).includes("95.8%"));
    await shot("overview");
  });

  await step("all eight sections render", async () => {
    for (const r of ["architecture", "training", "playground", "dataset", "analytics", "experiments", "settings", "overview"]) {
      await go(r);
      assert((await page.$$("#content .card")).length > 0, `${r} has no cards`);
    }
  });

  await step("invalid hyperparameters are rejected with a message", async () => {
    await go("training");
    const lr = page.locator("label.field:has-text('Learning rate') input");
    await lr.fill("-1"); await lr.dispatchEvent("change");
    assert(await page.isVisible("text=Learning rate must be above 0"));
    await lr.fill("0.01"); await lr.dispatchEvent("change");
  });

  await step("trains on Two moons in the browser and records an experiment", async () => {
    await go("dataset");
    await page.click(".ds-card:has-text('Two moons')");
    await go("training");
    const ep = page.locator("label.field:has-text('Max epochs') input");
    await ep.fill("80"); await ep.dispatchEvent("change");
    await trainUntilDone();
    const acc = await state(() => NC.app.state.eval.test.report.accuracy);
    assert(acc > 0.85, `moons test acc ${acc}`);
    await shot("training");
    assert.strictEqual(await state(() => NC.app.state.experiments.length), 1);
  });

  await step("playground: clicking the plane predicts that point", async () => {
    await go("playground");
    const box = await page.locator("canvas.chart.lg").first().boundingBox();
    await page.mouse.click(box.x + box.width * 0.2, box.y + box.height * 0.3);
    await page.waitForTimeout(300);
    assert((await page.textContent("#content")).includes("Predicted class"));
    await shot("playground-2d");
  });

  await step("architecture: add a layer and apply", async () => {
    await go("architecture");
    await page.click("button:has-text('Add hidden layer')");
    await page.click("button:has-text('Apply architecture')");
    assert.strictEqual((await state(() => NC.app.state.model.sizes)).length, 5);
    await shot("architecture");
  });

  await step("digit recognizer: drawing produces a prediction and pixel explanation", async () => {
    await go("overview");
    await page.click("button:has-text('Try the digit recognizer')");
    await page.waitForTimeout(400);
    await page.click("button:has-text('Clear')");
    const pad = await page.locator("canvas.digit-pad").boundingBox();
    await page.mouse.move(pad.x + pad.width * 0.5, pad.y + pad.height * 0.15);
    await page.mouse.down();
    for (let i = 0; i <= 20; i++) await page.mouse.move(pad.x + pad.width * 0.5, pad.y + pad.height * (0.15 + 0.7 * i / 20));
    await page.mouse.up();
    await page.waitForTimeout(500);
    const ink = await state(() => document.querySelector("canvas.digit-pad") !== null);
    assert(ink);
    assert((await page.textContent("#content")).includes("Cyan pixels"));
    await shot("playground-digits");
    await go("analytics");
    const acc = await state(() => NC.app.state.eval.test.report.accuracy);
    assert(acc > 0.9, `digits acc ${acc}`);
    await shot("analytics");
  });

  await step("CSV upload with text columns and missing values, then train", async () => {
    await go("dataset");
    const rows = ["age,income,owns_car,city,bought"];
    let seed = 7; const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 300; i++) {
      const age = 18 + Math.floor(r() * 52), inc = 20 + Math.floor(r() * 130), car = r() < 0.5 ? "yes" : "no";
      const city = ["lahore", "karachi", "islamabad"][Math.floor(r() * 3)];
      const score = 0.04 * inc + 0.03 * age + (car === "yes" ? 1 : 0);
      rows.push(`${age},${i % 37 === 0 ? "" : inc},${car},${city},${score > 5.2 ? "yes" : "no"}`);
    }
    await page.setInputFiles("input[type=file][accept^='.csv']", { name: "customers.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n")) });
    await page.waitForSelector("text=Configure \"customers\"");
    await page.selectOption("label.field:has-text('Target') select", "bought");
    await page.click("button:has-text('Use this dataset')");
    const d = await state(() => ({ f: NC.app.state.data.featureNames, n: NC.app.state.data.X.length }));
    assert.deepStrictEqual(d.f, ["age", "income", "owns_car=no", "owns_car=yes", "city=islamabad", "city=karachi", "city=lahore"]);
    assert.strictEqual(d.n, 300 - 9);   // rows with missing income were dropped
    await go("training");
    const ep = page.locator("label.field:has-text('Max epochs') input");
    await ep.fill("120"); await ep.dispatchEvent("change");
    await trainUntilDone();
    await go("analytics");
    assert(await page.isVisible("text=ROC curve"));
    const auc = await state(() => NC.app.state.eval.test.roc.auc);
    assert(auc > 0.9, `upload AUC ${auc}`);
  });

  await step("export model → Python CLI predicts identically → re-import in browser", async () => {
    await go("dataset");
    await page.click(".ds-card:has-text('Wine cultivars')");
    await go("training");
    const ep = page.locator("label.field:has-text('Max epochs') input");
    await ep.fill("60"); await ep.dispatchEvent("change");
    await trainUntilDone();
    const before = await state(() => NC.app.state.eval.test.report.accuracy);
    await go("settings");
    const [dl] = await Promise.all([page.waitForEvent("download"), page.click("button:has-text('Download model')")]);
    const file = path.join(os.tmpdir(), `neurocore-e2e-${Date.now()}.json`);
    await dl.saveAs(file);
    const json = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.strictEqual(json.format, "neurocore-model");
    const raw = [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050];
    const jsProbs = await page.evaluate(raw => Array.from(NC.app.predictRaw(raw).probs), raw);
    const py = JSON.parse(execFileSync("python3", ["-m", "neurocore", "predict", "--model", file, "--input", raw.join(","), "--json"], { cwd: root }).toString().trim().split("\n").pop());
    Object.values(py.probabilities).forEach((p, k) => assert(Math.abs(p - jsProbs[k]) < 1e-6, `class ${k}: py ${p} js ${jsProbs[k]}`));
    await page.click(".ds-card:has-text('Iris')").catch(() => {});
    await go("dataset"); await page.click(".ds-card:has-text('Iris')");
    await go("settings");
    await page.setInputFiles("input[type=file][accept^='.json']", file);
    await page.waitForTimeout(400);
    const after = await state(() => ({ acc: NC.app.state.eval.test.report.accuracy, ds: NC.app.state.data.key }));
    assert.strictEqual(after.ds, "wine");
    assert.strictEqual(after.acc, before);
    fs.unlinkSync(file);
  });

  await step("experiment history lists every run and compares curves", async () => {
    await go("experiments");
    assert.strictEqual(await page.locator("tbody tr").count(), 3);
    await shot("experiments");
  });

  await step("mobile layout has no horizontal overflow", async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    for (const r of ["overview", "training", "playground", "analytics", "dataset"]) {
      await go(r);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      assert(over <= 1, `${r} overflows by ${over}px on mobile`);
    }
    await go("overview");
    await shot("mobile");
  });

  assert.deepStrictEqual(errors, [], `console errors: ${errors.join("; ")}`);
  console.log(`\n${n} passed, no console errors`);
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
