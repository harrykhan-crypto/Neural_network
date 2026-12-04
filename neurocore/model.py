"""Multi-layer perceptron implemented with NumPy only.

This generalises the two-layer network in ``neural_network.py`` to:

* any number of hidden layers, each with its own activation
* a softmax output with categorical cross-entropy (binary tasks use two classes)
* mini-batch training with SGD, momentum or Adam
* L2 weight decay and early stopping on a validation set
* a JSON model format shared with the web dashboard (``assets/js/nn.js``)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_FORMAT = "neurocore-model"
MODEL_VERSION = 1

ACTIVATIONS = ("relu", "leaky_relu", "tanh", "sigmoid")
OPTIMIZERS = ("sgd", "momentum", "adam")


# --------------------------------------------------------------------------
# Activations. Derivatives are written in terms of the pre-activation z and
# the output a, whichever is cheaper.
# --------------------------------------------------------------------------

def activate(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    raise ValueError(f"Unknown activation '{name}'. Choose from {ACTIVATIONS}.")


def activation_grad(name: str, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (z > 0).astype(z.dtype)
    if name == "leaky_relu":
        return np.where(z > 0, 1.0, 0.01)
    if name == "tanh":
        return 1.0 - a ** 2
    if name == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Unknown activation '{name}'.")


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 200
    learning_rate: float = 0.01
    batch_size: int = 32
    optimizer: str = "adam"
    l2: float = 0.0
    patience: int = 0          # early stopping on val loss; 0 disables it
    seed: int = 0

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not (0 < self.learning_rate <= 10):
            raise ValueError("learning_rate must be in (0, 10]")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        if self.l2 < 0:
            raise ValueError("l2 must be >= 0")
        if self.patience < 0:
            raise ValueError("patience must be >= 0")


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    best_epoch: int = 0

    def to_dict(self) -> dict:
        return {
            "train_loss": self.train_loss, "val_loss": self.val_loss,
            "train_acc": self.train_acc, "val_acc": self.val_acc,
            "best_epoch": self.best_epoch,
        }


class MLP:
    """Fully connected classifier.

    ``layer_sizes`` includes the input and output sizes, e.g. ``[4, 16, 16, 3]``.
    ``activations`` has one entry per hidden layer; the output is always softmax.
    """

    def __init__(self, layer_sizes, activations, seed: int = 0):
        layer_sizes = [int(n) for n in layer_sizes]
        if len(layer_sizes) < 2:
            raise ValueError("Need at least an input and an output layer.")
        if any(n < 1 for n in layer_sizes):
            raise ValueError("Every layer needs at least one neuron.")
        if layer_sizes[-1] < 2:
            raise ValueError("Output layer needs at least 2 classes (softmax).")
        if len(activations) != len(layer_sizes) - 2:
            raise ValueError(
                f"Expected {len(layer_sizes) - 2} hidden activations, got {len(activations)}.")
        for a in activations:
            if a not in ACTIVATIONS:
                raise ValueError(f"Unknown activation '{a}'. Choose from {ACTIVATIONS}.")

        self.layer_sizes = layer_sizes
        self.activations = list(activations)
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i, (n_in, n_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            act = self.activations[i] if i < len(self.activations) else "softmax"
            # He init for ReLU-family, Glorot/Xavier otherwise.
            scale = math.sqrt(2.0 / n_in) if act in ("relu", "leaky_relu") else math.sqrt(1.0 / n_in)
            self.W.append(rng.normal(0.0, scale, (n_in, n_out)))
            self.b.append(np.zeros(n_out))

    # ---------------------------------------------------------------- forward
    def forward(self, X: np.ndarray):
        """Return (pre-activations, activations); activations[0] is X."""
        zs, acts = [], [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            zs.append(z)
            acts.append(softmax(z) if i == len(self.W) - 1 else activate(self.activations[i], z))
        return zs, acts

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(np.atleast_2d(np.asarray(X, dtype=float)))[1][-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ------------------------------------------------------------------ loss
    def loss(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        p = self.predict_proba(X)
        ce = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
        if l2:
            ce += 0.5 * l2 * sum(np.sum(W ** 2) for W in self.W)
        return float(ce)

    def gradients(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0):
        """Backpropagation. Returns (dW list, db list) of the mean loss."""
        m = X.shape[0]
        zs, acts = self.forward(X)
        delta = acts[-1].copy()
        delta[np.arange(m), y] -= 1.0          # d(softmax + CE)/dz
        delta /= m
        dW, db = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            dW[i] = acts[i].T @ delta + l2 * self.W[i]
            db[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * activation_grad(
                    self.activations[i - 1], zs[i - 1], acts[i])
        return dW, db

    def input_gradient(self, x: np.ndarray, cls: int) -> np.ndarray:
        """d p(cls | x) / d x for one sample, used for saliency explanations."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        zs, acts = self.forward(x)
        p = acts[-1][0]
        delta = (-p[cls] * p)[None, :]
        delta[0, cls] += p[cls]
        for i in range(len(self.W) - 1, -1, -1):
            delta = delta @ self.W[i].T
            if i > 0:
                delta = delta * activation_grad(self.activations[i - 1], zs[i - 1], acts[i])
        return delta[0]

    @property
    def n_params(self) -> int:
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))

    # -------------------------------------------------------------- training
    def fit(self, X_train, y_train, X_val=None, y_val=None, config: TrainConfig | None = None,
            on_epoch=None) -> History:
        config = config or TrainConfig()
        config.validate()
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=int)
        if X_train.ndim != 2 or X_train.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"X_train must have shape (n, {self.layer_sizes[0]}), got {X_train.shape}.")
        if y_train.min() < 0 or y_train.max() >= self.layer_sizes[-1]:
            raise ValueError("Labels must be integers in [0, n_classes).")
        has_val = X_val is not None and len(X_val) > 0

        rng = np.random.default_rng(config.seed)
        params = self.W + self.b
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        hist = History()
        best = (math.inf, None)
        wait = 0

        for epoch in range(1, config.epochs + 1):
            order = rng.permutation(len(X_train))
            for start in range(0, len(order), config.batch_size):
                idx = order[start:start + config.batch_size]
                dW, db = self.gradients(X_train[idx], y_train[idx], config.l2)
                grads = dW + db
                step += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    if config.optimizer == "sgd":
                        p -= config.learning_rate * g
                    elif config.optimizer == "momentum":
                        m1[k] = 0.9 * m1[k] + g
                        p -= config.learning_rate * m1[k]
                    else:  # adam
                        m1[k] = beta1 * m1[k] + (1 - beta1) * g
                        m2[k] = beta2 * m2[k] + (1 - beta2) * g * g
                        mh = m1[k] / (1 - beta1 ** step)
                        vh = m2[k] / (1 - beta2 ** step)
                        p -= config.learning_rate * mh / (np.sqrt(vh) + eps)

            tl = self.loss(X_train, y_train)
            ta = float(np.mean(self.predict(X_train) == y_train))
            hist.train_loss.append(tl)
            hist.train_acc.append(ta)
            if not math.isfinite(tl):
                raise FloatingPointError(
                    f"Training diverged at epoch {epoch} (loss={tl}). Lower the learning rate.")
            if has_val:
                vl = self.loss(X_val, y_val)
                va = float(np.mean(self.predict(X_val) == y_val))
                hist.val_loss.append(vl)
                hist.val_acc.append(va)
                if vl < best[0] - 1e-6:
                    best = (vl, ([W.copy() for W in self.W], [b.copy() for b in self.b]))
                    hist.best_epoch = epoch
                    wait = 0
                else:
                    wait += 1
            if on_epoch:
                on_epoch(epoch, hist)
            if config.patience and has_val and wait >= config.patience:
                log.info("Early stopping at epoch %d (best epoch %d)", epoch, hist.best_epoch)
                break

        if config.patience and best[1] is not None:
            # Restore the weights from the epoch with the lowest validation loss.
            for i, (W, b) in enumerate(zip(*best[1])):
                self.W[i][...] = W
                self.b[i][...] = b
        elif not has_val:
            hist.best_epoch = len(hist.train_loss)
        return hist

    # ----------------------------------------------------------- persistence
    def to_dict(self, **meta) -> dict:
        layers = [{"units": self.layer_sizes[0]}]
        layers += [{"units": n, "activation": a}
                   for n, a in zip(self.layer_sizes[1:-1], self.activations)]
        layers.append({"units": self.layer_sizes[-1], "activation": "softmax"})
        return {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "layers": layers,
            "weights": [W.tolist() for W in self.W],
            "biases": [b.tolist() for b in self.b],
            **meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MLP":
        if d.get("format") != MODEL_FORMAT:
            raise ValueError("Not a NeuroCore model file (missing 'format' field).")
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"Unsupported model version {d.get('version')}.")
        layers = d["layers"]
        sizes = [int(l["units"]) for l in layers]
        acts = [l["activation"] for l in layers[1:-1]]
        model = cls(sizes, acts)
        for i, (W, b) in enumerate(zip(d["weights"], d["biases"])):
            W, b = np.asarray(W, dtype=float), np.asarray(b, dtype=float)
            if W.shape != model.W[i].shape or b.shape != model.b[i].shape:
                raise ValueError(f"Layer {i + 1} weight shape mismatch in model file.")
            model.W[i], model.b[i] = W, b
        return model

    def save(self, path, **meta) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(**meta), separators=(",", ":")))
        log.info("Saved model to %s", path)

    @classmethod
    def load(cls, path) -> tuple["MLP", dict]:
        d = json.loads(Path(path).read_text())
        return cls.from_dict(d), d
