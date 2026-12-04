"""Command line interface.

    python -m neurocore datasets
    python -m neurocore train --dataset iris --hidden 16,16 --out models/iris.json
    python -m neurocore evaluate --model models/iris.json --dataset iris
    python -m neurocore predict --model models/iris.json --input 5.1,3.5,1.4,0.2
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

import numpy as np

from . import __version__
from .data import BUILTIN_CSV, SYNTHETIC, Scaler, load_dataset, stratified_split
from .metrics import classification_report, roc_auc
from .model import ACTIVATIONS, MLP, OPTIMIZERS, TrainConfig

log = logging.getLogger("neurocore")


def _int_list(s: str) -> list:
    try:
        vals = [int(v) for v in s.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got '{s}'")
    if any(v < 1 or v > 1024 for v in vals):
        raise argparse.ArgumentTypeError("hidden layer sizes must be between 1 and 1024")
    return vals


def _evaluate(model: MLP, X, y, n_classes: int) -> dict:
    proba = model.predict_proba(X)
    pred = proba.argmax(1)
    rep = classification_report(y, pred, n_classes)
    rep["loss"] = float(-np.mean(np.log(proba[np.arange(len(y)), y] + 1e-12)))
    if n_classes == 2:
        rep["roc_auc"] = roc_auc(y, proba[:, 1])
    return rep


def _print_report(title: str, rep: dict, class_names: list) -> None:
    print(f"\n{title}")
    print(f"  accuracy {rep['accuracy']:.4f}   loss {rep['loss']:.4f}"
          + (f"   ROC AUC {rep['roc_auc']:.4f}" if "roc_auc" in rep else ""))
    w = max(8, max(len(str(c)) for c in class_names))
    print(f"  {'class':<{w}}  precision  recall     f1  support")
    for i, c in enumerate(class_names):
        print(f"  {str(c):<{w}}  {rep['precision'][i]:9.3f}  {rep['recall'][i]:6.3f}  "
              f"{rep['f1'][i]:5.3f}  {rep['support'][i]:7d}")
    m = rep["macro"]
    print(f"  {'macro':<{w}}  {m['precision']:9.3f}  {m['recall']:6.3f}  {m['f1']:5.3f}")
    print("  confusion matrix (rows = actual, cols = predicted):")
    for row in rep["confusion_matrix"]:
        print("   " + " ".join(f"{v:5d}" for v in row))


def cmd_datasets(_args) -> int:
    for name in sorted(BUILTIN_CSV):
        ds = load_dataset(name)
        print(f"  {name:<14} {len(ds.X):5d} rows  {ds.n_features:3d} features  {ds.n_classes:2d} classes")
    for name in SYNTHETIC:
        ds = load_dataset(name)
        print(f"  {name:<14} {len(ds.X):5d} rows  {ds.n_features:3d} features  {ds.n_classes:2d} classes (synthetic)")
    return 0


def cmd_train(args) -> int:
    ds = load_dataset(args.dataset, seed=args.seed)
    tr, va, te = stratified_split(ds.y, args.val, args.test, args.seed)
    scaler = Scaler(args.scaling).fit(ds.X[tr])
    X = scaler.transform(ds.X)
    sizes = [ds.n_features, *args.hidden, ds.n_classes]
    model = MLP(sizes, [args.activation] * len(args.hidden), seed=args.seed)
    cfg = TrainConfig(epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size,
                      optimizer=args.optimizer, l2=args.l2, patience=args.patience, seed=args.seed)
    log.info("Dataset %s: %d train / %d val / %d test, %d features, %d classes",
             ds.name, len(tr), len(va), len(te), ds.n_features, ds.n_classes)
    log.info("Architecture %s (%s), %d parameters", " -> ".join(map(str, sizes)),
             args.activation, model.n_params)

    every = max(1, args.epochs // 10)

    def report(epoch, h):
        if epoch % every == 0 or epoch == 1:
            val = f" | val loss {h.val_loss[-1]:.4f} acc {h.val_acc[-1]:.3f}" if h.val_loss else ""
            log.info("epoch %4d | train loss %.4f acc %.3f%s", epoch, h.train_loss[-1], h.train_acc[-1], val)

    hist = model.fit(X[tr], ds.y[tr], X[va], ds.y[va], cfg, on_epoch=report)
    test_rep = _evaluate(model, X[te], ds.y[te], ds.n_classes) if len(te) else None
    if test_rep:
        _print_report(f"Test set ({len(te)} samples, never seen during training)", test_rep, ds.class_names)

    if args.out:
        model.save(
            args.out,
            name=args.name or f"{ds.name} MLP",
            created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            dataset=ds.name,
            features=ds.feature_names,
            classes=[str(c) for c in ds.class_names],
            preprocessing=scaler.to_dict(),
            config={**cfg.__dict__, "hidden": args.hidden, "activation": args.activation,
                    "scaling": args.scaling, "val": args.val, "test": args.test},
            history=hist.to_dict(),
            metrics={"test": test_rep} if test_rep else {},
            split={"train": tr.tolist(), "val": va.tolist(), "test": te.tolist(), "seed": args.seed},
            source="python",
        )

    return 0


def _load(path):
    model, meta = MLP.load(path)
    scaler = Scaler.from_dict(meta["preprocessing"]) if meta.get("preprocessing") else Scaler("none")
    return model, meta, scaler


def cmd_evaluate(args) -> int:
    model, meta, scaler = _load(args.model)
    ds = load_dataset(args.dataset)
    if ds.n_features != model.layer_sizes[0]:
        raise ValueError(f"Model expects {model.layer_sizes[0]} features, dataset has {ds.n_features}.")
    X = scaler.transform(ds.X)
    split = meta.get("split")
    if not args.all and split and meta.get("dataset") == ds.name and max(split["test"], default=-1) < len(X):
        idx = np.asarray(split["test"], dtype=int)
        title = f"{ds.name}: {len(idx)} held-out test rows recorded in the model file"
    else:
        idx = np.arange(len(X))
        title = f"{ds.name}: all {len(X)} rows (may include rows the model was trained on)"
    rep = _evaluate(model, X[idx], ds.y[idx], model.layer_sizes[-1])
    _print_report(title, rep, meta.get("classes", ds.class_names))
    return 0


def cmd_predict(args) -> int:
    model, meta, scaler = _load(args.model)
    try:
        x = np.array([float(v) for v in args.input.split(",")])
    except ValueError:
        raise ValueError("--input must be comma-separated numbers")
    if len(x) != model.layer_sizes[0]:
        raise ValueError(f"Model expects {model.layer_sizes[0]} values, got {len(x)}.")
    p = model.predict_proba(scaler.transform(x[None, :]))[0]
    classes = meta.get("classes") or [str(i) for i in range(len(p))]
    order = np.argsort(-p)
    print(f"Prediction: {classes[order[0]]}  ({p[order[0]]:.1%})")
    for i in order:
        print(f"  {classes[i]:<16} {p[i]:7.2%}  " + "#" * int(round(p[i] * 30)))
    if args.json:
        print(json.dumps({"prediction": classes[order[0]], "probabilities": dict(zip(classes, p.tolist()))}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="neurocore", description="NeuroCore AI: NumPy neural network toolkit")
    p.add_argument("--version", action="version", version=f"neurocore {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("datasets", help="list built-in datasets").set_defaults(func=cmd_datasets)

    t = sub.add_parser("train", help="train a model")
    t.add_argument("--dataset", default="iris", help="built-in name or path to .csv (target = last column)")
    t.add_argument("--hidden", type=_int_list, default=[16, 16], help="hidden sizes, e.g. 32,16")
    t.add_argument("--activation", choices=ACTIVATIONS, default="relu")
    t.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--l2", type=float, default=0.0)
    t.add_argument("--patience", type=int, default=0, help="early stopping patience (0 = off)")
    t.add_argument("--scaling", choices=Scaler.METHODS, default="standard")
    t.add_argument("--val", type=float, default=0.15)
    t.add_argument("--test", type=float, default=0.15)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--name", help="model display name")
    t.add_argument("--out", help="save model JSON here (loadable in the web dashboard)")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a saved model on a dataset")
    e.add_argument("--model", required=True)
    e.add_argument("--dataset", required=True)
    e.add_argument("--all", action="store_true", help="evaluate on every row instead of the model's test split")
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="predict one sample")
    pr.add_argument("--model", required=True)
    pr.add_argument("--input", required=True, help="comma-separated raw feature values")
    pr.add_argument("--json", action="store_true", help="also print JSON")
    pr.set_defaults(func=cmd_predict)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, FloatingPointError) as exc:
        log.error("%s", exc)
        return 2
    except BrokenPipeError:      # e.g. output piped into `head`
        return 0


if __name__ == "__main__":
    sys.exit(main())
