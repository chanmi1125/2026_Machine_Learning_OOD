"""Compare Part A's fixed feature sets using only the official training rows."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split

from wf_models import FEATURE_SETS, SEED, evaluate, make_model

GRIDS = {
    "kNN": dict(n_neighbors=[1, 3, 5, 9], weights=["uniform", "distance"],
                metric=["euclidean", "manhattan"]),
    "RandomForest": dict(n_estimators=[200], min_samples_leaf=[1],
                         max_features=["sqrt", 0.10, 0.30, 0.50]),
    "SVM": dict(C=[1, 10, 100, 1000], gamma=["scale", 0.1, 0.01, 0.001]),
}
METRICS = {"closed": ("accuracy", "macro_f1"),
           "open": ("accuracy", "macro_f1", "TPR", "FPR", "precision")}
PRIMARY = {"closed": "accuracy", "open": "macro_f1"}
FEATURE_COUNTS = {"selected": 50, "combined": 258}
SAMPLE_SIZE = 6000
FOLD_COUNT = 3


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def read_training(path):
    with np.load(path, allow_pickle=False) as data:
        group_columns = {name: np.arange(start, stop) for name, start, stop in
                         zip(data["group_names"], data["group_start"], data["group_stop"])}
        columns = {
            "selected": data["selected_idx"],
            "combined": np.concatenate([group_columns[g] for g in FEATURE_SETS["combined"]]),
        }
        for subset, indices in columns.items():
            if len(np.unique(indices)) != FEATURE_COUNTS[subset]:
                raise ValueError(f"Unexpected feature count or duplicate columns: {subset}")
        ids = data["train_idx"]
        X = data["X"][ids]
        monitored = data["is_mon"][ids]
        labels = {"closed": data["site"][ids][monitored], "open": data["y_open"][ids]}
        names = {key: data["feature_names"][idx].tolist() for key, idx in columns.items()}
    return ids, X, monitored, labels, columns, names


def score_fold(name, params, X, y, train, val, scenario):
    model = make_model(name, params)
    if name == "RandomForest":
        model.set_params(n_jobs=1)
    elif name == "kNN":
        model.set_params(clf__n_jobs=1)
    start = time.perf_counter()
    model.fit(X[train], y[train])
    pred = model.predict(X[val])
    return evaluate(y[val], pred, open_world=scenario == "open") | {
        "seconds": time.perf_counter() - start,
    }


def compare(source, output, jobs):
    start = time.perf_counter()
    ids, X, monitored, labels, columns, names = read_training(source)
    output.mkdir(parents=True)
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(npz_sha256=source_hash, seed=SEED, sample_size=SAMPLE_SIZE,
                    fold_count=FOLD_COUNT, primary=PRIMARY, jobs=jobs, grids=GRIDS,
                    feature_indices={k: v.tolist() for k, v in columns.items()},
                    feature_names=names, python=platform.python_version(),
                    sklearn=sklearn.__version__, numpy=np.__version__)
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    best_rows = []
    all_scores = []
    fold_rows = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=jobs) as parallel:
            for scenario, y in labels.items():
                pool = np.flatnonzero(monitored) if scenario == "closed" else np.arange(len(ids))
                chosen, _ = train_test_split(np.arange(len(pool)), train_size=SAMPLE_SIZE,
                                             stratify=y, random_state=SEED)
                y = y[chosen]
                if np.unique(y, return_counts=True)[1].min() < FOLD_COUNT:
                    raise ValueError(f"Too few samples per class: {scenario}")
                sample = pool[chosen]
                folds = list(StratifiedKFold(FOLD_COUNT, shuffle=True, random_state=SEED).split(sample, y))
                for number, (_, val) in enumerate(folds, 1):
                    fold_rows.extend(dict(scenario=scenario, fold=number, row_id=int(ids[sample[i]]),
                                          sample_position=int(i)) for i in val)
                for subset, cols in columns.items():
                    features = np.ascontiguousarray(X[np.ix_(sample, cols)])
                    for name, grid in GRIDS.items():
                        candidates = list(ParameterGrid(grid))
                        batch = parallel(delayed(score_fold)(name, params, features, y, train, val, scenario)
                                         for params in candidates for train, val in folds)
                        summaries = []
                        for i, params in enumerate(candidates):
                            results = batch[i * FOLD_COUNT:(i + 1) * FOLD_COUNT]
                            base = dict(scenario=scenario, model=name, feature_set=subset,
                                        n_features=len(cols), candidate=i, params=json.dumps(params))
                            all_scores.extend(base | {"fold": f} | r for f, r in enumerate(results, 1))
                            summary = base | {"primary": PRIMARY[scenario]}
                            for key in METRICS[scenario]:
                                values = [r[key] for r in results]
                                summary[key] = float(np.mean(values))
                                summary[f"{key}_std"] = float(np.std(values))
                            summaries.append(summary)
                        # Python max retains the first grid entry on an exact tie.
                        best = max(summaries, key=lambda row: row[PRIMARY[scenario]])
                        best_rows.append(best)
                        print(f"{scenario:6} {subset:8} {name:12} {PRIMARY[scenario]}="
                              f"{best[PRIMARY[scenario]]:.5f} {best['params']}", flush=True)
    write_csv(output / "fold_assignments.csv", fold_rows)
    write_csv(output / "fold_scores.csv", all_scores)
    write_csv(output / "best_cv.csv", best_rows)
    print(f"Done in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    compare(args.npz, args.out, args.jobs)
