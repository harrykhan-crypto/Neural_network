# NeuroCore AI: Architecture

This document explains how the system is put together and why.

## 1. Overview

```
                 ┌────────────────────────── shared JSON model format ──────────────────────────┐
                 │                                                                              │
  Python (NumPy)                                                       Browser (JavaScript)
  ─────────────                                                        ────────────────────
  neurocore/data.py     CSV, synthetic data, split, scaler             assets/js/core/data.js
  neurocore/model.py    MLP, backprop, SGD/Momentum/Adam, early stop   assets/js/core/nn.js + trainer.js
  neurocore/metrics.py  confusion, P/R/F1, ROC AUC                     assets/js/core/metrics.js
  neurocore/cli.py      train / evaluate / predict                     assets/js/app.js + views/*
                 │                                                                              │
                 └──── models/*.json ──► scripts/bundle_web_assets.py ──► assets/js/bundle.js ──┘
```

There are two engines because they serve different jobs. The Python package is the reproducible, scriptable path (CI, notebooks, large files). The JavaScript engine makes the dashboard interactive with zero installation and lets it run as a static site. Keeping them separate but **bit-compatible** avoids a server while still letting work move between them. `tests/test_web_engine.js` loads Python-trained model files and asserts the JS engine produces the same probabilities, and the end-to-end test goes the other way (browser export → Python CLI).

## 2. Model

A fully connected classifier. `sizes = [n_features, h1, …, hk, n_classes]`; each hidden layer has its own activation; the output is softmax.

| Step | Formula |
|---|---|
| Forward | `z_l = a_{l-1} W_l + b_l`, `a_l = f_l(z_l)`, `p = softmax(z_L)` |
| Loss | `L = −mean(log p_y) + ½ λ Σ‖W‖²` |
| Output error | `δ_L = (p − onehot(y)) / m` |
| Backward | `δ_{l-1} = (δ_l W_lᵀ) ⊙ f'_{l-1}(z_{l-1})`, `∂W_l = a_{l-1}ᵀ δ_l + λ W_l`, `∂b_l = Σ δ_l` |
| Adam | `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`, `w ← w − η m̂ / (√v̂ + ε)` |
| Saliency | `∂p_c/∂x`, back-propagating `∂p_c/∂z_k = p_c(δ_ck − p_k)` to the input |

- **Initialisation:** He (`√(2/n_in)`) for ReLU-family layers, Glorot-style (`√(1/n_in)`) for tanh/sigmoid, biases zero.
- **Weights storage:** NumPy arrays in Python. In JS, each layer is a flat row-major `Float64Array` (`W[i·n_out + j]`) for cache-friendly loops with no allocation per weight.
- **Early stopping:** tracks the best validation loss. When `patience` epochs pass without improvement, it **restores** that snapshot, so the returned model is the best one, not the last one.
- **Divergence:** a non-finite training loss stops training with an actionable message ("lower the learning rate").

## 3. Data pipeline

1. **Load:** a built-in CSV, a synthetic generator, or an upload. The CSV parser handles quotes, escaped quotes, CRLF, BOM, and comma/semicolon/tab delimiters (detected automatically).
2. **Type inference:** numeric columns are used as-is. Text columns with ≤ 30 categories are one-hot encoded (`city=lahore`). Others are dropped with a logged note.
3. **Missing values:** `"", NA, N/A, NaN, null, none, ?` count as missing. Rows are either dropped or mean-imputed, as the user chooses. Rows without a target are skipped.
4. **Validation:** the CSV needs a header, unique column names, consistent row lengths, ≥ 2 and ≤ 50 classes, and ≥ 10 usable rows. Every failure produces a specific message.
5. **Split:** stratified per class, seeded.
6. **Scale:** `standard`, `minmax` or `none`, **fitted on the training split only** and then applied to everything, so test statistics never leak into training.

## 4. Model file format (`neurocore-model` v1)

```json
{
  "format": "neurocore-model", "version": 1,
  "layers":  [{"units": 4}, {"units": 16, "activation": "relu"}, {"units": 3, "activation": "softmax"}],
  "weights": [[[...n_out] ...n_in], ...],
  "biases":  [[...n_out], ...],
  "name": "Iris classifier", "created": "2026-12-04T08:47:38+00:00", "source": "python",
  "dataset": "iris", "features": ["sepal_length_cm", ...], "classes": ["setosa", ...],
  "preprocessing": {"method": "standard", "offset": [...], "scale": [...]},
  "split":   {"train": [row indices], "val": [...], "test": [...], "seed": 0},
  "config":  {"learning_rate": 0.01, "optimizer": "adam", ...},
  "history": {"train_loss": [...], "val_loss": [...], "train_acc": [...], "val_acc": [...]},
  "metrics": {"test": {...}}
}
```

Only `format`, `version`, `layers`, `weights` and `biases` are required. Loaders validate the format tag, version, every weight shape and that every value is finite. The `split` field is what lets the dashboard evaluate a Python-trained model on exactly its own held-out rows. When it is missing, the dashboard warns that test metrics may be optimistic.

## 5. Dashboard architecture

Plain scripts, not ES modules, because browsers block module imports on `file://` pages and the app must work by double-clicking `index.html`. Everything hangs off one namespace, `window.NC`.

```
core/   pure computation, no DOM: runs in Node for tests
ui/     reusable building blocks: h() element builder, icons, logger, storage, toasts,
        LineChart, PlaneMap (scatter + decision regions), NetViz (network diagram)
app.js  single source of truth (app.state) + actions + event bus + router + frame loop
views/  one factory per section: (app) → { el, update(event), frame(now), destroy() }
```

**State and events.** Views never mutate state directly; they call actions (`loadDataset`, `applyPrep`, `setArch`, `setConfig`, `startTraining`, `importModel`, …). Actions update `app.state` and emit events (`dataset`, `prep`, `model`, `config`, `tick`, `train-state`, `trained`, `eval`, `experiments`). The router forwards events to the mounted view's `update`.

**Training loop.** One `requestAnimationFrame` loop drives everything. While training, each frame runs whole epochs until a time budget (default 14 ms, configurable) is used, then yields. Charts update on a throttled `tick` (~11 Hz) and the decision boundary every ~220 ms. When the run ends, the app evaluates train/val/test once, records an experiment, and emits `trained`.

**Rendering.** All charts are canvas, sized to the device pixel ratio, redrawn by `ResizeObserver`. `NetViz` draws at most 12 neurons per layer (with a "+N" marker) so that large layers stay legible, normalises line widths per layer, and only redraws when something changed or an animation is running.

**Resource hygiene.** Each view's `destroy()` disconnects its `ResizeObserver`s, removes canvas listeners and unsubscribes from the logger. Views are rebuilt on navigation, so nothing accumulates. Object URLs created for downloads are revoked.

**Error handling.** User input is validated at the action level (architecture, hyperparameters, splits, files) and shown inline or as a toast. Unexpected errors inside a view are caught by the router and shown in place of the section, and every error is written to the system log (Model Settings → System log, exportable).

**Persistence.** `localStorage` holds preferences, the experiment history (capped at 40 runs, curves downsampled to ≤ 150 points), and optionally one saved model. All storage access is wrapped, so a full or disabled store degrades gracefully with a message.

## 6. Explanations

For a prediction of class `c`, the playground computes `attr_j = ∂p_c/∂x_j · (x_j − x̄_j)` in scaled space, where `x̄` is the training-split mean. Positive values pushed the prediction toward `c`. The text explanation names the strongest supporting and opposing features with their raw values relative to the training average. For image data, the attributions are shown as an 8×8 heat map. This is a local, first-order method and the UI says so.

## 7. Testing strategy

- **Correctness of maths:** finite-difference gradient checks of all parameters and of the input gradient, in both languages.
- **Learning:** small problems (XOR, moons, Iris) must reach accuracy thresholds; every optimiser must reduce loss.
- **Cross-engine parity:** identical probabilities across JS and Python for saved models, in both directions.
- **Robustness:** malformed CSVs, invalid configs, unknown activations, wrong model files and divergence all raise clear errors.
- **Product:** a Playwright run drives every section like a user, including drawing and file upload, and fails on any console error or mobile overflow.
