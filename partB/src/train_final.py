"""Fit and evaluate the six frozen Part B configurations on the official split."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from wf_models import DEFAULT_PARAMS, SEED, evaluate, make_model, scenario_name


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_final(source, config_path, out, skip_hash=False):
    config = json.loads(config_path.read_text())
    source_hash = file_sha256(source)
    if source_hash != config["npz_sha256"]:
        if not skip_hash:
            raise ValueError("Feature archive differs from the approved CV input")
        print("WARNING: feature archive SHA-256 differs from the approved CV input; "
              "continuing because --skip-hash was given", flush=True)
    if sklearn.__version__ != config["sklearn"] or config["seed"] != SEED:
        raise ValueError("Use the approved scikit-learn version and training seed")
    models = config["models"]
    if set(models) != {"closed", "open"} or any(set(p) != set(DEFAULT_PARAMS) for p in models.values()):
        raise ValueError("Expected three frozen model settings in each scenario")
    with np.load(source, allow_pickle=False) as data:
        cols = data["selected_idx"]
        if (config["feature_set"] != "selected" or len(np.unique(cols)) != 50
                or cols.tolist() != config["feature_indices"]
                or data["feature_names"][cols].tolist() != config["feature_names"]):
            raise ValueError("Approved feature columns or order differ")
        train, test = data["train_idx"], data["test_idx"]
        if np.intersect1d(train, test).size:
            raise ValueError("Official train and test overlap")
        X = np.ascontiguousarray(data["X"][:, cols])
        monitored, site, y_open = data["is_mon"], data["site"], data["y_open"]

    out.mkdir(parents=True)
    model_dir = out / "models"
    model_dir.mkdir()
    predictions = {}
    rows = []
    for scenario, params_by_model in models.items():
        open_world = scenario == "open"
        tr, te, y = (train, test, y_open) if open_world else (train[monitored[train]], test[monitored[test]], site)
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        predictions[f"{scenario}_row_id"] = te
        predictions[f"{scenario}_y_true"] = yte
        for name, params in params_by_model.items():
            if name == "RandomForest" and params.get("n_estimators") != 200:
                raise ValueError("The approved RF uses 200 trees")
            model = make_model(name, params)
            start = time.perf_counter()
            model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            pred = model.predict(Xte)
            predict_s = time.perf_counter() - start
            metrics = evaluate(yte, pred, open_world)
            rows.append(dict(scenario=scenario_name(scenario), model=name, n_features=len(cols),
                             n_train=len(tr), n_test=len(te), **metrics, fit_s=fit_s, predict_s=predict_s))
            predictions[f"{scenario}_{name}"] = pred
            joblib.dump(model, model_dir / f"{scenario}_{name}.joblib", compress=3)
            print(f"{scenario} {name} accuracy={metrics['accuracy']:.5f} "
                  f"macro_f1={metrics['macro_f1']:.5f} fit={fit_s:.2f}s predict={predict_s:.2f}s", flush=True)

    np.savez_compressed(out / "predictions.npz", **predictions)
    fields = ["scenario", "model", "n_features", "n_train", "n_test", "accuracy", "macro_f1",
              "TPR", "FPR", "precision", "fit_s", "predict_s"]
    with (out / "results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(config_sha256=file_sha256(config_path), npz_sha256=source_hash,
                      npz_matches_config=source_hash == config["npz_sha256"],
                      python=platform.python_version(), sklearn=sklearn.__version__,
                      numpy=np.__version__, joblib=joblib.__version__, platform=platform.platform(),
                      estimator_jobs={"kNN": -1, "RandomForest": -1, "SVM": None})
    (out / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("npz", "config", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--skip-hash", action="store_true",
                        help="accept a feature archive whose SHA-256 differs from the config, "
                             "such as one rebuilt by partC/src/make_features.py")
    args = parser.parse_args()
    train_final(args.npz, args.config, args.out, args.skip_hash)
