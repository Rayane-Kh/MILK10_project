# Shared helpers for Islam's ensemble module (features, prediction files, CV scores).
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.classes import CLASSES
from src.common.io import load_split, load_test_ids
from src.common.metrics import evaluate_predictions

CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ---------- feature files: features/<name>.npz with lesion_id, X, meta ----------

def save_feature(repo_root, name, lesion_ids, X, meta, columns):
    out = Path(repo_root) / "features" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        lesion_id=np.asarray(lesion_ids, dtype=str),
        X=np.asarray(X, dtype=np.float32),
        meta=np.asarray(meta),
    )
    # Column names live in a small sidecar so the .npz keeps the exact contract keys.
    (out.with_suffix(".columns.json")).write_text(json.dumps(list(columns), indent=1))
    return out


def load_feature(repo_root, name):
    path = Path(repo_root) / "features" / f"{name}.npz"
    # allow_pickle: some team files store lesion_id as an object array (trusted team files only)
    data = np.load(path, allow_pickle=True)
    return pd.Series(data["lesion_id"]).astype(str).to_numpy(), data["X"].astype(np.float32)


def align_features(repo_root, names, lesion_ids):
    """Load one or more feature files and return X rows in the order of lesion_ids."""
    blocks = []
    for name in names:
        ids, X = load_feature(repo_root, name)
        index = pd.Index(ids)
        if index.duplicated().any():
            raise ValueError(f"{name}: duplicate lesion_id")
        missing = set(lesion_ids) - set(ids)
        if missing:
            raise ValueError(f"{name}: {len(missing)} lesions missing")
        blocks.append(X[index.get_indexer(lesion_ids)])
    return np.hstack(blocks)


# ---------- split ----------

def trainval_and_test(repo_root):
    trainval = load_split(repo_root)
    test = load_test_ids(repo_root)
    overlap = set(trainval.lesion_id) & set(test.lesion_id)
    assert not overlap, f"LEAK: {len(overlap)} lesions are in both trainval and test"
    y = trainval["label"].map(CLASS_INDEX).to_numpy()
    return trainval, y, test


# ---------- prediction files: predictions/<exp_id>/{oof,test}.csv ----------

def write_predictions(repo_root, exp_id, oof_ids, oof_prob, test_ids, test_prob, notes=None):
    out = Path(repo_root) / "predictions" / exp_id
    out.mkdir(parents=True, exist_ok=True)
    for fname, ids, prob in (("oof.csv", oof_ids, oof_prob), ("test.csv", test_ids, test_prob)):
        prob = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
        frame = pd.DataFrame(prob, columns=list(CLASSES))
        frame.insert(0, "lesion_id", list(ids))
        frame.to_csv(out / fname, index=False, float_format="%.6f")
    if notes is not None:
        (out / "notes.json").write_text(json.dumps(notes, indent=2))
    return out


def read_predictions(repo_root, exp_id, which):
    path = Path(repo_root) / "predictions" / exp_id / f"{which}.csv"
    frame = pd.read_csv(path, dtype={"lesion_id": str})
    expected = ["lesion_id", *CLASSES]
    if list(frame.columns) != expected:
        raise ValueError(f"{path}: columns must be {expected}")
    values = frame[list(CLASSES)]
    if values.isna().any().any():
        raise ValueError(f"{path}: missing probabilities")
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError(f"{path}: probabilities outside [0, 1]")
    if frame.lesion_id.duplicated().any():
        raise ValueError(f"{path}: duplicate lesion_id")
    return frame


# ---------- generic 5-fold OOF + test runner ----------

def oof_and_test(fit_predict, X_tv, y, folds, X_te):
    """fit_predict(X_train, y_train, [X_a, X_b, ...]) -> list of (n, 11) probabilities.

    Everything fitted on data (scaler, PCA, model) must happen inside fit_predict, so it
    only ever sees the training rows it is given. Returns (oof, test, per_fold_info).
    """
    oof = np.zeros((len(y), len(CLASSES)))
    infos = []
    for k in sorted(np.unique(folds)):
        train, valid = folds != k, folds == k
        (prob,), info = fit_predict(X_tv[train], y[train], [X_tv[valid]])
        oof[valid] = prob
        infos.append(info)
    (test_prob,), info = fit_predict(X_tv, y, [X_te])  # test: refit on ALL trainval
    infos.append(info)
    return oof, test_prob, infos


def full_proba(model, X):
    """predict_proba with all 11 columns, even if a class was missing from the fit rows."""
    prob = np.zeros((len(X), len(CLASSES)))
    prob[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(X)
    return prob


# ---------- CV scoring (model selection metrics from the contract) ----------

def cv_scores(y, prob, folds):
    """Mean AUC, mean AP and argmax macro-F1 per fold, as mean +/- std."""
    rows = []
    for k in sorted(np.unique(folds)):
        mask = folds == k
        rep = evaluate_predictions(y[mask], prob[mask])
        rows.append({
            "auc": rep["mean"]["auc"],
            "ap": rep["mean"]["average_precision"],
            "macro_f1": rep["argmax_macro_f1"],
        })
    table = pd.DataFrame(rows)
    return {k: (float(table[k].mean()), float(table[k].std())) for k in table.columns}


def format_scores(scores):
    return "  ".join(f"{k}={m:.4f}+/-{s:.4f}" for k, (m, s) in scores.items())
