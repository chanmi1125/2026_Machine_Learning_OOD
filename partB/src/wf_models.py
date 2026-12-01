"""Part B shared module: data loading, feature sets, models, evaluation.

All three Part B notebooks import this file so that every experiment uses the
same data, split, model definitions and metrics.
"""
import os
import time
import json

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
UNMON_LABEL = -1

# ---------------------------------------------------------------- data
# Feature groups made by Part A (features_k40_tNone.npz)
STAT_GROUPS = ['volume', 'ratio', 'window', 'concentration', 'trans_time',
               'iat', 'pps', 'ordering', 'burst_stats']
SEQ_GROUPS = ['burst_seq', 'cumul']          # dir_seq excluded (Part A decision)

# Feature sets compared in notebook 03
FEATURE_SETS = {
    'statistical': STAT_GROUPS,               # 58
    'sequence':    SEQ_GROUPS,                # 200
    'combined':    STAT_GROUPS + SEQ_GROUPS,  # 258 = Part A official set
    'selected':    'selected',                # top 50 chosen by Part A
}


def load_features(path, cols='combined', scenario='closed'):
    """Same function as Part A notebook 03, section 11.

    cols: 'stat' | 'seq' | 'combined' | 'selected' | group name | list of groups
    scenario: 'closed' (monitored only, 95 classes) or 'open' (96 classes, unmon = -1)
    Uses Part A's shared split (train_idx / test_idx).
    """
    Z = np.load(path, allow_pickle=False)
    X, ns = Z['X'], int(Z['n_stat'])
    groups = {g: np.arange(a, b) for g, a, b in
              zip(Z['group_names'], Z['group_start'], Z['group_stop'])}
    if cols == 'stat':
        c = np.arange(ns)
    elif cols == 'seq':
        c = np.arange(ns, X.shape[1])
    elif cols == 'combined':
        c = np.arange(X.shape[1])
    elif cols == 'selected':
        c = Z['selected_idx']
    else:
        c = np.concatenate([groups[g] for g in ([cols] if isinstance(cols, str) else cols)])
    tr, te = Z['train_idx'], Z['test_idx']
    if scenario == 'closed':
        tr, te = tr[Z['is_mon'][tr]], te[Z['is_mon'][te]]
        y = Z['site']
    else:
        y = Z['y_open']
    return X[tr][:, c], y[tr], X[te][:, c], y[te], Z['feature_names'][c]


def load_set(path, feature_set, scenario):
    """Load one of FEATURE_SETS by name."""
    return load_features(path, FEATURE_SETS[feature_set], scenario)


# ---------------------------------------------------------------- models
# Which feature set each model uses by default.
# RF picks useful features itself -> official 258.
# k-NN / SVM use distances, so many weak features blur them -> Part A's top 50.
MODEL_FEATURES = {'kNN': 'selected', 'RandomForest': 'combined', 'SVM': 'selected'}

# Starting hyperparameters (from the first trial run); notebook 02 replaces them.
DEFAULT_PARAMS = {
    'kNN':          {'n_neighbors': 1, 'weights': 'uniform', 'metric': 'manhattan'},
    'RandomForest': {'n_estimators': 200, 'max_features': 0.3, 'min_samples_leaf': 1},
    'SVM':          {'C': 100, 'gamma': 'scale'},
}


def make_model(name, params=None):
    """Return an unfitted model. k-NN and SVM are standardised inside a Pipeline."""
    p = dict(DEFAULT_PARAMS[name], **(params or {}))
    if name == 'kNN':
        return Pipeline([('sc', StandardScaler()), ('clf', KNeighborsClassifier(n_jobs=-1, **p))])
    if name == 'RandomForest':
        return RandomForestClassifier(n_jobs=-1, random_state=SEED, **p)
    if name == 'SVM':
        return Pipeline([('sc', StandardScaler()), ('clf', SVC(kernel='rbf', random_state=SEED, **p))])
    raise ValueError(name)


# ---------------------------------------------------------------- evaluation
def evaluate(y_true, y_pred, open_world):
    """Accuracy and macro-F1; for open world also TPR / FPR / precision.

    Same definitions as Part A:
      TPR = monitored test traces assigned to their exact site
      FPR = unmonitored test traces assigned to any site
      precision = correct-site predictions / all predictions of a site
    """
    r = {'accuracy': accuracy_score(y_true, y_pred),
         'macro_f1': f1_score(y_true, y_pred, average='macro')}
    if open_world:
        mon = y_true != UNMON_LABEL
        pred_mon = y_pred != UNMON_LABEL
        tp = np.sum(mon & (y_pred == y_true))
        r['TPR'] = tp / mon.sum()
        r['FPR'] = np.sum(~mon & pred_mon) / (~mon).sum()
        r['precision'] = tp / max(pred_mon.sum(), 1)
    return r


def fit_eval(model, Xtr, ytr, Xte, yte, open_world):
    """Fit a fresh copy of model, predict, and return metrics + timings."""
    m = clone(model)
    t0 = time.time(); m.fit(Xtr, ytr); fit_s = time.time() - t0
    t0 = time.time(); pred = m.predict(Xte); pred_s = time.time() - t0
    res = evaluate(yte, pred, open_world)
    res.update(fit_s=round(fit_s, 1), predict_s=round(pred_s, 1))
    return res, pred


def scenario_name(s):
    return {'closed': 'closed_world', 'open': 'open_world_multi'}[s]


# ---------------------------------------------------------------- io
def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def load_best_params(path):
    """best_params.json from notebook 02 -> {(scenario, model): params}; {} if missing."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {tuple(k.split('|')): v for k, v in raw.items()}
