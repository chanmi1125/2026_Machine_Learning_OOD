"""Exploratory paired comparisons of the saved official test predictions."""
import argparse
import csv
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest

MODELS = ("kNN", "RandomForest", "SVM")
SEED = 42
REPEATS = 10_000
ALPHA = 0.05


def holm(p_values):
    values = np.asarray(p_values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def score(y, pred, unmonitored, weights, n_classes):
    correct = y == pred
    accuracy = weights[correct].sum() / weights.sum()
    if unmonitored is None:
        return (accuracy,)
    support = np.bincount(y, weights, minlength=n_classes)
    predicted = np.bincount(pred, weights, minlength=n_classes)
    tp = np.bincount(y[correct], weights[correct], minlength=n_classes)
    denom = support + predicted
    macro_f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom != 0).mean()
    false_positive = (y == unmonitored) & (pred != unmonitored)
    fpr = weights[false_positive].sum() / support[unmonitored]
    tpr = (tp.sum() - tp[unmonitored]) / (weights.sum() - support[unmonitored])
    return accuracy, macro_f1, fpr, tpr


def compare(data, scenario):
    labels = data[f"{scenario}_y_true"]
    ids = data[f"{scenario}_row_id"]
    predictions = np.stack([data[f"{scenario}_{model}"] for model in MODELS])
    if len(np.unique(ids)) != len(labels) or predictions.shape[1] != len(labels):
        raise ValueError(f"Invalid prediction alignment in {scenario}")
    classes, y = np.unique(labels, return_inverse=True)
    if not np.isin(predictions, classes).all():
        raise ValueError(f"Unknown predicted class in {scenario}")
    encoded = np.searchsorted(classes, predictions)
    unmonitored = int(np.flatnonzero(classes == -1).item()) if scenario == "open" else None
    metric_names = ("accuracy", "macro_f1", "fpr", "tpr") if scenario == "open" else ("accuracy",)
    pairs = list(combinations(range(len(MODELS)), 2))
    rng = np.random.default_rng(SEED)
    boot = np.empty((REPEATS, len(MODELS), len(metric_names)))
    point = np.array([score(y, p, unmonitored, np.ones(len(y)), len(classes)) for p in encoded])
    for i in range(REPEATS):
        weights = np.bincount(rng.integers(0, len(y), size=len(y)), minlength=len(y))
        for j, pred in enumerate(encoded):
            boot[i, j] = score(y, pred, unmonitored, weights, len(classes))
    rows = []
    for a, b in pairs:
        ac, bc = predictions[a] == labels, predictions[b] == labels
        a_only = int(np.count_nonzero(ac & ~bc))
        b_only = int(np.count_nonzero(bc & ~ac))
        discordant = a_only + b_only
        row = dict(scenario=scenario, model_a=MODELS[a], model_b=MODELS[b], n_test=len(y),
                   a_only_correct=a_only, b_only_correct=b_only, discordant=discordant,
                   mcnemar_method="exact_binomial_two_sided",
                   p_raw=binomtest(a_only, discordant).pvalue if discordant else 1.0)
        ci = np.percentile(100 * (boot[:, a] - boot[:, b]), [2.5, 97.5], axis=0)
        for j, metric in enumerate(metric_names):
            row[f"{metric}_delta_pp"] = 100 * (point[a, j] - point[b, j])
            row[f"{metric}_ci95_low_pp"], row[f"{metric}_ci95_high_pp"] = ci[:, j]
        rows.append(row)
    for row, adjusted in zip(rows, holm([r["p_raw"] for r in rows])):
        row.update(p_holm=adjusted, significant_accuracy=bool(adjusted < ALPHA))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        payload = archive.read("predictions.npz")
        metadata = json.loads(archive.read("manifest.json"))["files"]["predictions.npz"]
    digest = hashlib.sha256(payload).hexdigest()
    if digest != metadata["sha256"]:
        raise ValueError("Saved predictions failed the checksum check")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        rows = compare(data, "closed") + compare(data, "open")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Predictions SHA-256: {digest}. Bootstrap: {REPEATS} draws, seed {SEED}.")


if __name__ == "__main__":
    main()
