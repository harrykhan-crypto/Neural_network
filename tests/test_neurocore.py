"""Unit tests: python -m unittest discover -s tests"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurocore import (MLP, Scaler, TrainConfig, classification_report, load_csv, load_dataset,
                       roc_auc, stratified_split)
from neurocore.cli import main as cli_main


class GradientCheck(unittest.TestCase):
    """Backprop must match a numerical (finite difference) gradient."""

    def check(self, activation):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(7, 3))
        y = rng.integers(0, 3, 7)
        model = MLP([3, 5, 4, 3], [activation, activation], seed=2)
        dW, db = model.gradients(X, y, l2=0.01)
        eps = 1e-6
        for params, grads in ((model.W, dW), (model.b, db)):
            for p, g in zip(params, grads):
                num = np.zeros_like(p)
                for idx in np.ndindex(p.shape):
                    old = p[idx]
                    p[idx] = old + eps
                    up = model.loss(X, y, l2=0.01)
                    p[idx] = old - eps
                    down = model.loss(X, y, l2=0.01)
                    p[idx] = old
                    num[idx] = (up - down) / (2 * eps)
                np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-7)

    def test_tanh(self):
        self.check("tanh")

    def test_sigmoid(self):
        self.check("sigmoid")

    def test_leaky_relu(self):
        self.check("leaky_relu")

    def test_input_gradient(self):
        model = MLP([3, 6, 2], ["tanh"], seed=0)
        x = np.array([0.3, -0.2, 0.8])
        g = model.input_gradient(x, 1)
        eps = 1e-6
        for i in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i] += eps
            xm[i] -= eps
            num = (model.predict_proba(xp)[0, 1] - model.predict_proba(xm)[0, 1]) / (2 * eps)
            self.assertAlmostEqual(g[i], num, places=6)


class Training(unittest.TestCase):
    def test_learns_xor(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
        y = np.array([0, 1, 1, 0])
        model = MLP([2, 8, 2], ["tanh"], seed=0)
        model.fit(X, y, config=TrainConfig(epochs=500, learning_rate=0.05, batch_size=4))
        self.assertEqual(model.predict(X).tolist(), y.tolist())

    def test_iris_generalises(self):
        ds = load_dataset("iris")
        tr, va, te = stratified_split(ds.y, 0.15, 0.2, seed=0)
        sc = Scaler("standard").fit(ds.X[tr])
        X = sc.transform(ds.X)
        model = MLP([4, 16, 3], ["relu"], seed=0)
        hist = model.fit(X[tr], ds.y[tr], X[va], ds.y[va],
                         TrainConfig(epochs=120, learning_rate=0.01, patience=20))
        self.assertGreater(np.mean(model.predict(X[te]) == ds.y[te]), 0.85)
        self.assertLess(hist.train_loss[-1], hist.train_loss[0])

    def test_all_optimizers_reduce_loss(self):
        ds = load_dataset("blobs")
        for opt in ("sgd", "momentum", "adam"):
            model = MLP([2, 8, 3], ["relu"], seed=0)
            h = model.fit(ds.X, ds.y, config=TrainConfig(epochs=20, learning_rate=0.05, optimizer=opt))
            self.assertLess(h.train_loss[-1], h.train_loss[0], opt)

    def test_divergence_raises(self):
        ds = load_dataset("blobs")
        model = MLP([2, 8, 3], ["relu"], seed=0)
        with self.assertRaises((FloatingPointError, ValueError)):
            model.fit(ds.X * 1e6, ds.y, config=TrainConfig(epochs=5, learning_rate=10, optimizer="sgd"))

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            TrainConfig(epochs=0).validate()
        with self.assertRaises(ValueError):
            MLP([2, 3, 2], ["swish"])
        with self.assertRaises(ValueError):
            MLP([2, 1], [])


class Persistence(unittest.TestCase):
    def test_roundtrip(self):
        model = MLP([4, 6, 5, 3], ["relu", "tanh"], seed=3)
        x = np.random.default_rng(0).normal(size=(5, 4))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.json"
            model.save(path, classes=["a", "b", "c"])
            loaded, meta = MLP.load(path)
        np.testing.assert_allclose(model.predict_proba(x), loaded.predict_proba(x))
        self.assertEqual(meta["classes"], ["a", "b", "c"])

    def test_rejects_bad_file(self):
        with self.assertRaises(ValueError):
            MLP.from_dict({"format": "something-else"})


class DataAndMetrics(unittest.TestCase):
    def test_csv_categorical_and_missing(self):
        text = "age,city,label\n30,lahore,yes\n,karachi,no\n25,lahore,no\n40,karachi,yes\n"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            p.write_text(text)
            ds = load_csv(p, missing="drop")
            self.assertEqual(ds.feature_names, ["age", "city=karachi", "city=lahore"])
            self.assertEqual(len(ds.X), 3)
            ds2 = load_csv(p, missing="mean")
            self.assertEqual(len(ds2.X), 4)
            self.assertAlmostEqual(ds2.X[1, 0], (30 + 25 + 40) / 3)

    def test_csv_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            p.write_text("a,b\n1,x\n2,x\n")
            with self.assertRaises(ValueError):
                load_csv(p)            # only one class
            p.write_text("a,b\n1\n2,y\n")
            with self.assertRaises(ValueError):
                load_csv(p)            # ragged row

    def test_split_is_stratified_and_disjoint(self):
        y = np.array([0] * 50 + [1] * 30 + [2] * 20)
        tr, va, te = stratified_split(y, 0.2, 0.2, seed=1)
        self.assertEqual(len(set(tr) | set(va) | set(te)), 100)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(np.bincount(y[te]).tolist(), [10, 6, 4])

    def test_report(self):
        rep = classification_report([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 2)
        self.assertEqual(rep["confusion_matrix"], [[1, 1], [1, 2]])
        self.assertAlmostEqual(rep["precision"][1], 2 / 3)
        self.assertAlmostEqual(rep["recall"][1], 2 / 3)
        self.assertAlmostEqual(rep["accuracy"], 0.6)

    def test_auc(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)


class Cli(unittest.TestCase):
    def test_train_predict(self):
        with tempfile.TemporaryDirectory() as d:
            out = str(Path(d) / "m.json")
            self.assertEqual(cli_main(["train", "--dataset", "moons", "--epochs", "30",
                                       "--hidden", "8", "--out", out]), 0)
            meta = json.loads(Path(out).read_text())
            self.assertEqual(meta["layers"][0]["units"], 2)
            self.assertEqual(cli_main(["predict", "--model", out, "--input", "0.1,0.2"]), 0)
            self.assertEqual(cli_main(["predict", "--model", out, "--input", "1,2,3"]), 2)


if __name__ == "__main__":
    unittest.main()
