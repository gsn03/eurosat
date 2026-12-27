"""Métricas calculadas sobre todas as predições da partição."""

import numpy as np

from .data import CLASSES, SUPERCLASSES, TO_SUPERCLASS
from .spatial import SIDES

GROUP_MATRIX = np.eye(len(SUPERCLASSES))[list(TO_SUPERCLASS)]


def _fraction(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def classification(y, pred, names):
    size = len(names)
    confusion = np.bincount(size * y + pred, minlength=size * size).reshape(size, size)
    tp = confusion.diagonal()
    actual, predicted = confusion.sum(1), confusion.sum(0)
    precision, recall = _fraction(tp, predicted), _fraction(tp, actual)
    f1 = _fraction(2 * tp, actual + predicted)
    return {
        "f1_macro": float(f1.mean()), "accuracy": float(tp.sum() / len(y)),
        "precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()),
        "balanced_accuracy": float(recall.mean()), "confusion": confusion.tolist(),
        "confusion_percent_by_row": (100 * _fraction(confusion, actual[:, None])).tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                             "actual": int(actual[i]), "predicted": int(predicted[i])}
                      for i, name in enumerate(names)},
    }


def summarize(y, probability, cross_entropy, auxiliary=None):
    mapping = np.asarray(TO_SUPERCLASS)
    pred = probability.argmax(axis=1)
    metrics = classification(y, pred, CLASSES)
    metrics["cross_entropy"] = float(cross_entropy)
    super_pred = (probability @ GROUP_MATRIX).argmax(axis=1)
    metrics["superclass"] = classification(mapping[y], super_pred, SUPERCLASSES)
    error = y != pred
    metrics["within_superclass_errors"] = int(np.sum(error & (mapping[y] == mapping[pred])))
    metrics["between_superclass_errors"] = int(np.sum(error & (mapping[y] != mapping[pred])))
    if auxiliary is not None:
        metrics["auxiliary"] = classification(mapping[y], auxiliary.argmax(axis=1), SUPERCLASSES)
    return metrics


def sensitivity(original, conditions):
    output = []
    for side in SIDES:
        shuffle = conditions[("shuffle", side)]
        shift = conditions[("shift", side)]
        shuffle_f1 = float(np.mean([r["f1_macro"] for r in shuffle]))
        shift_f1 = float(np.mean([r["f1_macro"] for r in shift]))
        output.append({
            "block_side": side, "original_f1_macro": original["f1_macro"],
            "shuffle_f1_macro": shuffle_f1, "shift_f1_macro": shift_f1,
            "shuffle_drop_pp": 100 * (original["f1_macro"] - shuffle_f1),
            "shift_drop_pp": 100 * (original["f1_macro"] - shift_f1),
            "spatial_contrast_pp": 100 * (shift_f1 - shuffle_f1),
            "recall_drop_pp": {
                label: 100 * (original["per_class"][label]["recall"] -
                              np.mean([r["per_class"][label]["recall"] for r in shuffle]))
                for label in CLASSES
            },
        })
    return output
