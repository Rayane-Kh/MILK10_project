"""Stacking (late fusion) on out-of-fold predictions (Islam).

    python -m src.ens.stack configs/islam_stack_lr_01.yaml

Procedure (task sheet, section 3):
1. Load oof.csv / test.csv of every base model, align rows by lesion_id, assert identical sets.
2. Concatenate into a (n_base x 11)-column table. The meta-learner's own OOF predictions use
   the SAME 5 folds (fit on 4 folds of OOF rows, predict the 5th).
3. Test: apply the meta-learner fitted on all OOF rows to the base models' test.csv
   (base models retrained on all trainval).
4. Write oof.csv / test.csv in the contract format. Leakage assertions run at every step.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.classes import CLASSES
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens.common import (
    cv_scores, format_scores, load_config, read_predictions, trainval_and_test,
    write_predictions,
)

EPS = 1e-6


# ------------------------------ loading + leakage checks ------------------------------

def load_base_models(repo_root, base_ids, trainval_ids, test_ids):
    trainval_set, test_set = set(trainval_ids), set(test_ids)
    assert not (trainval_set & test_set), "LEAK: split has lesions in both trainval and test"
    oof_blocks, test_blocks = [], []
    for exp_id in base_ids:
        oof = read_predictions(repo_root, exp_id, "oof").set_index("lesion_id")
        tst = read_predictions(repo_root, exp_id, "test").set_index("lesion_id")
        # Exact sets: every trainval lesion in OOF, every test lesion in test, nothing else.
        assert set(oof.index) == trainval_set, (
            f"{exp_id}/oof.csv: lesion set differs from trainval "
            f"(missing {len(trainval_set - set(oof.index))}, extra {len(set(oof.index) - trainval_set)})")
        assert set(tst.index) == test_set, f"{exp_id}/test.csv: lesion set differs from the test split"
        assert not (set(oof.index) & test_set), f"LEAK: {exp_id} has test lesions in its OOF file"
        oof_blocks.append(oof.loc[trainval_ids, list(CLASSES)].to_numpy())
        test_blocks.append(tst.loc[test_ids, list(CLASSES)].to_numpy())
    return oof_blocks, test_blocks


def to_meta_input(blocks, transform):
    if transform == "log":
        return np.hstack([np.log(np.clip(b, EPS, 1.0)) for b in blocks])
    if transform == "prob":
        return np.hstack(blocks)
    raise ValueError(f"Unknown transform: {transform}")


# ------------------------------ meta-learner ------------------------------

def make_meta(cfg):
    return make_pipeline(
        StandardScaler(),  # fitted inside each fit() call, i.e. on training rows only
        LogisticRegression(C=cfg.get("C", 1.0), class_weight=cfg.get("class_weight"),
                           max_iter=5000, random_state=GLOBAL_SEED),
    )


def predict_full(model, X):
    """predict_proba with all 11 columns, even if a class was absent from the fit rows."""
    prob = np.zeros((len(X), len(CLASSES)))
    prob[:, model.classes_] = model.predict_proba(X)
    return prob


# ------------------------------ calibration ------------------------------

def nll(y, prob):
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], EPS, 1.0))))


def ece(y, prob, bins=15):
    """Expected calibration error of the top-1 confidence."""
    conf, pred = prob.max(axis=1), prob.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs((pred[mask] == y[mask]).mean() - conf[mask].mean())
    return float(total)


def apply_temperature(prob, T):
    return softmax(np.log(np.clip(prob, EPS, 1.0)) / T, axis=1)


def fit_temperature(y, prob):
    logp = np.log(np.clip(prob, EPS, 1.0))
    result = minimize_scalar(
        lambda T: -np.mean(log_softmax(logp / T, axis=1)[np.arange(len(y)), y]),
        bounds=(0.05, 20.0), method="bounded",
    )
    return float(result.x)


# ------------------------------ main ------------------------------

def run(config_path, repo_root="."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()
    folds = trainval["fold"].to_numpy()
    base_ids = cfg["base_models"]

    oof_blocks, test_blocks = load_base_models(repo_root, base_ids, tv_ids, te_ids)
    print(f"[{cfg['exp_id']}] base models (CV on their own OOF):")
    base_scores = {}
    for exp_id, block in zip(base_ids, oof_blocks):
        base_scores[exp_id] = cv_scores(y, block, folds)
        print(f"  {exp_id:32s} {format_scores(base_scores[exp_id])}")

    X_tv = to_meta_input(oof_blocks, cfg.get("transform", "log"))
    X_te = to_meta_input(test_blocks, cfg.get("transform", "log"))
    print(f"  meta-learner input: {X_tv.shape[1]} columns ({len(base_ids)} models x {len(CLASSES)} classes)")

    # Meta OOF: same 5 folds. The meta-learner never sees the row it predicts.
    meta_oof = np.zeros((len(y), len(CLASSES)))
    for k in range(5):
        train, valid = folds != k, folds == k
        assert not (set(trainval.lesion_id[train]) & set(trainval.lesion_id[valid]))
        model = make_meta(cfg).fit(X_tv[train], y[train])
        meta_oof[valid] = predict_full(model, X_tv[valid])

    # Test: meta-learner fitted on ALL OOF rows, applied to the base models' test predictions.
    meta_test = predict_full(make_meta(cfg).fit(X_tv, y), X_te)

    calib = {"nll_before": nll(y, meta_oof), "ece_before": ece(y, meta_oof)}
    if cfg.get("temperature_scaling"):
        T = fit_temperature(y, meta_oof)  # fitted on OOF rows only, never on test
        meta_oof, meta_test = apply_temperature(meta_oof, T), apply_temperature(meta_test, T)
        calib.update(temperature=T, nll_after=nll(y, meta_oof), ece_after=ece(y, meta_oof))
    print("  calibration (OOF): " + "  ".join(f"{k}={v:.4f}" for k, v in calib.items()))

    scores = cv_scores(y, meta_oof, folds)
    print(f"  {'STACK ' + cfg['exp_id']:32s} {format_scores(scores)}")

    notes = {
        "base_models": base_ids,
        "transform": cfg.get("transform", "log"),
        "meta_learner": f"StandardScaler + multinomial LogisticRegression(C={cfg.get('C', 1.0)}, "
                        f"class_weight={cfg.get('class_weight')})",
        "calibration": calib,
        "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()},
        "base_cv": {b: {k: {"mean": m, "std": s} for k, (m, s) in sc.items()}
                    for b, sc in base_scores.items()},
        "leakage_checks": "passed: OOF sets == trainval, test sets == test, no overlap, meta OOF on same folds",
    }
    out = write_predictions(repo_root, cfg["exp_id"], tv_ids, meta_oof, te_ids, meta_test, notes)

    # Final assertion on what was written.
    written_oof = read_predictions(repo_root, cfg["exp_id"], "oof")
    written_test = read_predictions(repo_root, cfg["exp_id"], "test")
    assert not (set(written_oof.lesion_id) & set(written_test.lesion_id)), "LEAK in written files"
    print(f"  -> {out}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    run(args.config, args.repo_root)


if __name__ == "__main__":
    main()
