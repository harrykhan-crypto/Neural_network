"""NeuroCore AI: a NumPy neural network toolkit with a browser dashboard."""

__version__ = "1.0.0"

from .data import Dataset, Scaler, load_csv, load_dataset, make_synthetic, stratified_split  # noqa: E402
from .metrics import classification_report, confusion_matrix, roc_auc  # noqa: E402
from .model import MLP, History, TrainConfig  # noqa: E402

__all__ = [
    "MLP", "TrainConfig", "History", "Dataset", "Scaler", "load_csv", "load_dataset",
    "make_synthetic", "stratified_split", "classification_report", "confusion_matrix", "roc_auc",
]
