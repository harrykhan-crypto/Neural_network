"""Datasets, CSV loading and preprocessing.

Real datasets live in ``data/*.csv`` (UCI copies, see README). Synthetic 2-D
datasets are generated with a fixed seed so every run is reproducible.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MISSING = {"", "na", "n/a", "nan", "null", "none", "?"}
MAX_CLASSES = 50
MAX_CATEGORIES = 30

BUILTIN_CSV = {
    "iris": ("iris.csv", "species"),
    "wine": ("wine.csv", "cultivar"),
    "breast_cancer": ("breast_cancer.csv", "diagnosis"),
    "digits": ("digits.csv", "digit"),
}
SYNTHETIC = ("circle", "xor", "moons", "spiral", "blobs")


@dataclass
class Dataset:
    X: np.ndarray            # (n, d) float
    y: np.ndarray            # (n,) int class index
    feature_names: list
    class_names: list
    name: str = "dataset"

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------

def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def load_csv(path, target=None, missing="drop", name=None) -> Dataset:
    """Load a CSV with a header row.

    target   column name (default: last column). Its unique values become classes.
    missing  'drop' rows with missing feature values, or 'mean' to impute.
    Non-numeric feature columns with few unique values are one-hot encoded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if len(rows) < 3:
        raise ValueError("CSV needs a header row and at least two data rows.")
    header = [h.strip() for h in rows[0]]
    if len(set(header)) != len(header):
        raise ValueError("CSV header has duplicate column names.")
    body = rows[1:]
    bad = [i + 2 for i, r in enumerate(body) if len(r) != len(header)]
    if bad:
        raise ValueError(f"Rows with wrong number of columns (line numbers): {bad[:10]}")

    target = target or header[-1]
    if target not in header:
        raise ValueError(f"Target column '{target}' not in CSV columns {header}.")
    t_idx = header.index(target)

    body = [r for r in body if r[t_idx].strip().lower() not in MISSING]
    labels = [r[t_idx].strip() for r in body]
    class_names = sorted(set(labels), key=lambda v: (not _is_number(v), float(v) if _is_number(v) else 0, v))
    if len(class_names) < 2:
        raise ValueError("Target column needs at least 2 distinct classes.")
    if len(class_names) > MAX_CLASSES:
        raise ValueError(f"Target has {len(class_names)} classes; max is {MAX_CLASSES}. "
                         "Is this a regression target?")

    columns, feat_names = [], []
    for j, h in enumerate(header):
        if j == t_idx:
            continue
        raw = [r[j].strip() for r in body]
        present = [v for v in raw if v.lower() not in MISSING]
        if all(_is_number(v) for v in present):
            col = np.array([float(v) if v.lower() not in MISSING else np.nan for v in raw])
            columns.append(col)
            feat_names.append(h)
        else:
            cats = sorted(set(present))
            if len(cats) > MAX_CATEGORIES:
                log.warning("Dropping text column '%s' (%d unique values)", h, len(cats))
                continue
            for c in cats:
                columns.append(np.array([1.0 if v == c else (np.nan if v.lower() in MISSING else 0.0)
                                         for v in raw]))
                feat_names.append(f"{h}={c}")
    if not columns:
        raise ValueError("No usable feature columns found.")

    X = np.column_stack(columns)
    y = np.array([class_names.index(v) for v in labels])
    nan_rows = np.isnan(X).any(axis=1)
    if nan_rows.any():
        if missing == "drop":
            log.info("Dropping %d rows with missing values", int(nan_rows.sum()))
            X, y = X[~nan_rows], y[~nan_rows]
        elif missing == "mean":
            means = np.nanmean(X, axis=0)
            X = np.where(np.isnan(X), means, X)
        else:
            raise ValueError("missing must be 'drop' or 'mean'")
    if len(X) < 2:
        raise ValueError("Not enough complete rows left after handling missing values.")
    return Dataset(X, y, feat_names, class_names, name or path.stem)


# --------------------------------------------------------------------------
# Synthetic 2-D datasets
# --------------------------------------------------------------------------

def make_synthetic(kind: str, n: int = 400, noise: float = 0.1, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    if kind == "circle":
        X = rng.uniform(-1, 1, (n, 2))
        r = np.sqrt((X ** 2).sum(1)) + rng.normal(0, noise * 0.3, n)
        y = (r < 0.6).astype(int)
        names = ["outside", "inside"]
    elif kind == "xor":
        X = rng.uniform(-1, 1, (n, 2))
        Xn = X + rng.normal(0, noise * 0.3, X.shape)
        y = (Xn[:, 0] * Xn[:, 1] > 0).astype(int)
        names = ["different sign", "same sign"]
    elif kind == "moons":
        h = n // 2
        t1, t2 = rng.uniform(0, math.pi, h), rng.uniform(0, math.pi, n - h)
        X = np.vstack([np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]])
        X = (X - [0.5, 0.25]) / 1.4 + rng.normal(0, noise * 0.6, (n, 2))
        y = np.r_[np.zeros(h, int), np.ones(n - h, int)]
        names = ["upper moon", "lower moon"]
    elif kind == "spiral":
        k = 3
        per = n // k
        X, y = [], []
        for c in range(k):
            r = np.linspace(0.05, 1.0, per)
            t = np.linspace(c * 2 * math.pi / k, c * 2 * math.pi / k + 3.2, per) + rng.normal(0, noise * 1.5, per)
            X.append(np.c_[r * np.sin(t), r * np.cos(t)])
            y.append(np.full(per, c))
        X, y = np.vstack(X), np.concatenate(y)
        names = ["arm A", "arm B", "arm C"]
    elif kind == "blobs":
        centers = np.array([[-0.55, -0.45], [0.55, -0.4], [0.0, 0.6]])
        y = rng.integers(0, 3, n)
        X = centers[y] + rng.normal(0, 0.18 + noise, (n, 2))
        names = ["cluster 1", "cluster 2", "cluster 3"]
    else:
        raise ValueError(f"Unknown synthetic dataset '{kind}'. Choose from {SYNTHETIC}.")
    return Dataset(X.astype(float), y.astype(int), ["x1", "x2"], names, kind)


def load_dataset(name: str, seed: int = 0) -> Dataset:
    """Load a built-in dataset by name, or a CSV by path."""
    if name in BUILTIN_CSV:
        file, target = BUILTIN_CSV[name]
        return load_csv(DATA_DIR / file, target=target, name=name)
    if name in SYNTHETIC:
        return make_synthetic(name, seed=seed)
    if name.endswith(".csv"):
        return load_csv(name)
    raise ValueError(f"Unknown dataset '{name}'. Built-in: {sorted(BUILTIN_CSV) + list(SYNTHETIC)}, "
                     "or pass a path to a .csv file.")


# --------------------------------------------------------------------------
# Splitting and scaling
# --------------------------------------------------------------------------

def stratified_split(y: np.ndarray, val: float = 0.15, test: float = 0.15, seed: int = 0):
    """Return index arrays (train, val, test) with class proportions preserved."""
    if not (0 <= val < 1 and 0 <= test < 1 and val + test < 0.9):
        raise ValueError("val and test fractions must be >= 0 and sum to < 0.9")
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_te = int(round(len(idx) * test))
        n_va = int(round(len(idx) * val))
        te.extend(idx[:n_te])
        va.extend(idx[n_te:n_te + n_va])
        tr.extend(idx[n_te + n_va:])
    return (rng.permutation(np.array(tr, int)), rng.permutation(np.array(va, int)),
            rng.permutation(np.array(te, int)))


class Scaler:
    """Feature scaling fitted on the training split only (no test leakage)."""

    METHODS = ("standard", "minmax", "none")

    def __init__(self, method: str = "standard"):
        if method not in self.METHODS:
            raise ValueError(f"scaling must be one of {self.METHODS}")
        self.method = method
        self.a = self.b = None   # x' = (x - a) / b

    def fit(self, X: np.ndarray) -> "Scaler":
        if self.method == "standard":
            self.a, self.b = X.mean(0), X.std(0)
        elif self.method == "minmax":
            self.a, self.b = X.min(0), X.max(0) - X.min(0)
        else:
            self.a, self.b = np.zeros(X.shape[1]), np.ones(X.shape[1])
        self.b = np.where(self.b < 1e-12, 1.0, self.b)   # constant columns
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.a) / self.b

    def to_dict(self) -> dict:
        return {"method": self.method, "offset": self.a.tolist(), "scale": self.b.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Scaler":
        s = cls(d["method"])
        s.a, s.b = np.asarray(d["offset"], float), np.asarray(d["scale"], float)
        return s
