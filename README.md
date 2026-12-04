# NeuroCore AI · Neural Network Intelligence Platform

**Design, train, evaluate and explain neural networks on real data, in the browser or from the command line.**

NeuroCore is a from-scratch multi-layer perceptron implemented twice: in **NumPy** (a Python package and CLI) and in **plain JavaScript** (a browser dashboard). There is no TensorFlow, PyTorch or server. Both engines use the same maths and the same JSON model format, and they are tested against each other: a model trained in either one gives identical predictions in the other (to within 10⁻⁶).

**Live demo:** https://harrykhan-crypto.github.io/Neural_network/ (or open `index.html` locally; it works offline from disk)

![Overview](screenshots/overview.jpg)

Every number in the dashboard comes from the model actually running. Nothing is simulated or hard-coded.

---

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [The dashboard](#the-dashboard)
- [Python package and CLI](#python-package-and-cli)
- [Results](#results)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Datasets and credits](#datasets-and-credits)

## Features

| Area | What you get |
|---|---|
| **Model** | Fully connected network, any depth (up to 6 hidden layers × 256 units in the UI), ReLU / Leaky ReLU / tanh / sigmoid, softmax output, categorical cross-entropy |
| **Training** | Mini-batch SGD, Momentum or Adam · L2 weight decay · early stopping that restores the best weights · seeded, reproducible runs |
| **Data** | 4 real UCI datasets + 5 synthetic 2-D problems · CSV upload with text-column one-hot encoding, missing-value handling and validation · stratified train/val/test split · scaler fitted on the training split only (no test leakage) |
| **Evaluation** | Accuracy, per-class precision/recall/F1, macro and weighted averages, confusion matrix, log loss, ROC curve and AUC (binary), confidence histogram, most confident mistakes, overfitting check |
| **Explainability** | Per-prediction attribution (gradient × input), plain-language explanation, pixel heat-map for images, animated forward pass with neuron activations |
| **Persistence** | Export/import models as JSON (weights, scaler, classes, exact data split, history) · save to browser storage · pre-trained models bundled · experiment history with curve comparison |
| **Engineering** | No runtime dependencies beyond NumPy · input validation everywhere · error handling with in-app system log · gradient-checked backprop · 3 test suites |

## Quick start

**Dashboard: nothing to install.**

```bash
git clone https://github.com/harrykhan-crypto/Neural_network.git
```

Then open `Neural_network/index.html` in a browser. To serve it instead:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000.

**Python CLI:** requires Python 3.9+ and NumPy.

```bash
pip install -r requirements.txt
```

```bash
python -m neurocore train --dataset iris --hidden 16,16 --patience 30 --out models/my_iris.json
```

## The dashboard

| Section | What it does |
|---|---|
| **Overview** | Model, dataset and held-out metrics at a glance, live network preview, learning curve, pipeline status and activity log |
| **Architecture** | Interactive network graph: line width = \|weight\|, colour = sign, hover any neuron for its bias and strongest inputs. Animate the forward pass of a real test sample. Add/remove layers, set units and activations, see parameter counts per layer |
| **Training Studio** | Optimizer, learning rate, batch size, epochs, L2, early stopping, seed. Train / pause / resume / single-step / stop. Live loss and accuracy curves, epoch log, speed and ETA, and a live decision boundary for 2-D data |
| **Prediction Playground** | Sliders and number inputs for tabular data, click-to-predict on 2-D data, or **draw a digit** on an 8×8 pad. Shows class probabilities, an explanation, and the input flowing through the network |
| **Dataset Explorer** | Choose or upload data, configure target column and missing values, set scaling and split, inspect class balance, feature statistics, scatter plots, sample images and raw rows |
| **Performance Analytics** | Switch between test, validation and train splits. Confusion matrix (counts or row %), per-class table, ROC/AUC or confidence distribution, most confident mistakes, generalisation gap |
| **Experiment History** | Every completed run recorded with its config, curves and metrics. Compare up to 5 validation curves, restore a configuration, export as JSON |
| **Model Settings** | Download/upload model JSON, load pre-trained models, save to browser, preferences (animation, training speed), exportable system log |

| Architecture | Training Studio |
|---|---|
| ![Architecture](screenshots/architecture.jpg) | ![Training](screenshots/training.jpg) |

| Prediction Playground (hand-drawn "2") | Performance Analytics |
|---|---|
| ![Playground](screenshots/playground.jpg) | ![Analytics](screenshots/analytics.jpg) |

| Dataset Explorer | Experiment History |
|---|---|
| ![Dataset](screenshots/dataset.jpg) | ![Experiments](screenshots/experiments.jpg) |

The Training Studio screenshot shows a real effect, not a staged one: on the spiral problem, validation loss is lowest at epoch 24 and then rises while training loss heads to zero. That is overfitting, and it is why the **Early stopping** setting exists.

The layout is responsive down to phone width (<a href="screenshots/mobile.jpg">mobile screenshot</a>).

## Python package and CLI

```bash
python -m neurocore datasets
```

```bash
python -m neurocore train --dataset digits --hidden 48,24 --lr 0.005 --patience 20 --out models/digits.json
```

```bash
python -m neurocore evaluate --model models/digits.json --dataset digits
```

```bash
python -m neurocore predict --model models/iris.json --input 5.1,3.5,1.4,0.2
```

`train` options: `--dataset` (built-in name or path to a CSV, target = last column), `--hidden 32,16`, `--activation relu|leaky_relu|tanh|sigmoid`, `--optimizer sgd|momentum|adam`, `--lr`, `--epochs`, `--batch-size`, `--l2`, `--patience`, `--scaling standard|minmax|none`, `--val`, `--test`, `--seed`, `--out`. Saved models can be loaded in the dashboard (Model Settings → Load model file), and models exported from the dashboard work with `predict` and `evaluate`.

As a library:

```python
from neurocore import MLP, TrainConfig, Scaler, load_dataset, stratified_split, classification_report

ds = load_dataset("wine")
train, val, test = stratified_split(ds.y, val=0.15, test=0.15, seed=0)
scaler = Scaler("standard").fit(ds.X[train])
X = scaler.transform(ds.X)

model = MLP([ds.n_features, 32, ds.n_classes], ["relu"], seed=0)
history = model.fit(X[train], ds.y[train], X[val], ds.y[val],
                    TrainConfig(epochs=200, learning_rate=0.01, patience=20))
print(classification_report(ds.y[test], model.predict(X[test]), ds.n_classes)["accuracy"])
```

## Results

Pre-trained models shipped in `models/`, produced by the CLI commands above (seed 0). Metrics are on a stratified **test split never used for training or early stopping**:

| Dataset | Architecture | Params | Test samples | Test accuracy | Macro F1 | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| Iris | 4 → 16 → 16 → 3 | 403 | 24 | 95.8% | 0.958 | n/a |
| Handwritten digits | 64 → 48 → 24 → 10 | 4,546 | 269 | 96.3% | 0.963 | n/a |
| Breast cancer | 30 → 16 → 2 | 530 | 86 | 97.7% | 0.975 | 0.978 |

The test sets are small, so treat these as indicative: on Iris, one misclassified flower is about 4 percentage points. The browser reproduces exactly these numbers because each model file records which rows were in its test split.

## How it works

The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). In short:

1. **Forward pass:** each layer computes `z = a·W + b`, then an activation. The output layer applies softmax to give class probabilities.
2. **Loss:** mean categorical cross-entropy, plus `½·λ·Σw²` if L2 is enabled.
3. **Backpropagation:** for softmax with cross-entropy, the output error is simply `p − y`. It is propagated backwards with the chain rule. A numerical gradient check in both test suites confirms the implementation.
4. **Optimisation:** mini-batch updates with SGD, momentum, or Adam (bias-corrected).
5. **Explanations:** `∂p(class)/∂x × (x − mean)`, a first-order local attribution of the prediction to each input.

**New to neural networks?** Start with [`neural_network.py`](neural_network.py): a ~200-line, heavily commented beginner version (Roman Urdu + English) that learns XOR and a circle. NeuroCore generalises exactly that code.

```bash
python neural_network.py
```

## Project structure

```
index.html                 Dashboard entry point (static, works from disk or GitHub Pages)
assets/
  css/app.css              Design system: tokens, layout, components, responsive rules
  js/core/                 Engine (no DOM): nn.js · data.js · metrics.js · trainer.js
  js/ui/                   dom.js (helpers, icons, logger, storage) · charts.js · netviz.js
  js/views/                One file per dashboard section
  js/app.js                State, actions, evaluation, routing, frame loop
  js/bundle.js             Generated: bundled datasets + pre-trained models
neurocore/                 Python package: model.py · data.py · metrics.py · cli.py
data/                      UCI datasets as CSV
models/                    Pre-trained model JSON files (from the CLI)
scripts/bundle_web_assets.py   Regenerates assets/js/bundle.js from data/ and models/
tests/                     Python unit tests · JS engine tests · browser end-to-end test
docs/ARCHITECTURE.md       Design and data-flow documentation
neural_network.py          Beginner walkthrough
```

After changing `data/` or retraining `models/`, regenerate the bundle:

```bash
python scripts/bundle_web_assets.py
```

## Testing

```bash
python -m unittest discover -s tests -v
```

```bash
node tests/test_web_engine.js
```

```bash
node tests/test_dashboard_e2e.js
```

| Suite | Covers |
|---|---|
| `tests/test_neurocore.py` (17 tests) | Gradient check for every activation, input-gradient check, learning XOR and Iris, all optimisers, divergence detection, validation errors, save/load round trip, CSV parsing (one-hot, missing values, malformed rows), stratified split, metrics, CLI |
| `tests/test_web_engine.js` (7 tests) | JS gradient check, trainer + early stopping, input validation, CSV parsing, metrics, and **JS ↔ Python prediction parity** on saved models |
| `tests/test_dashboard_e2e.js` (11 steps) | Real Chromium session: every section renders; invalid input rejected; train in browser; click-to-predict; edit architecture; draw a digit; upload a messy CSV and train; export → predict with Python CLI → re-import; experiments; no mobile overflow; zero console errors. Needs Node.js and Playwright: `npm install playwright` |

## Limitations

- **Classification only:** the output is always softmax over 2–50 classes. Regression targets are rejected with a clear message.
- **Fully connected networks only:** no convolutions or recurrence. That is why the digits are the 8×8 UCI version rather than 28×28 MNIST.
- **Browser training runs on the main thread:** it is time-sliced per animation frame (adjustable in Settings), so the UI stays responsive, but very large CSVs (the limit is 20,000 rows) belong in the Python CLI.
- **Synthetic 2-D datasets use different random generators in Python and JavaScript:** "moons" in the CLI is not point-for-point the same as "moons" in the browser. The real CSV datasets are identical in both.
- **Explanations are local and first-order:** gradient × input describes one prediction, not global feature importance.
- **Experiment history stores configurations and curves, not weights:** export a model to keep it.

## Datasets and credits

All four real datasets come from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/) (CC BY 4.0), as distributed with scikit-learn:

- **Iris:** R. A. Fisher (1936)
- **Wine recognition:** Forina et al.
- **Breast Cancer Wisconsin (Diagnostic):** Wolberg, Street and Mangasarian
- **Optical Recognition of Handwritten Digits:** Alpaydin and Kaynak (test set, 1,797 images)

Synthetic datasets are generated with fixed seeds.
