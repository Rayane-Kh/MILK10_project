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
import itertools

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


# ------------------------------ per-class decision bias ------------------------------

def tune_bias(prob, y, rounds=3, values=np.linspace(-2, 3, 26)):
    """Per-class offsets on the logit of each probability that maximize argmax macro-F1 on (prob, y).

    Coordinate ascent: one class at a time, on a fixed grid. Helps rare classes win the argmax.
    """
    from sklearn.metrics import f1_score
    logp = _logit(prob)
    labels = list(range(len(CLASSES)))
    score = lambda b: f1_score(y, (logp + b).argmax(1), average="macro", labels=labels, zero_division=0)
    bias = np.zeros(len(CLASSES))
    best = score(bias)
    for _ in range(rounds):
        for c in labels:
            for v in values:
                trial = bias.copy()
                trial[c] = v
                s = score(trial)
                if s > best + 1e-9:
                    best, bias = s, trial
    return bias


def _logit(prob):
    p = np.clip(prob, EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def apply_bias(prob, bias):
    """Per-class logit shift: sigmoid(logit(p_c) + b_c). Monotone per class (AUC/AP unchanged),
    values stay in (0, 1) at their usual scale, the argmax decision moves toward boosted classes.
    Rows no longer sum exactly to 1 (allowed by the contract)."""
    return 1.0 / (1.0 + np.exp(-(_logit(prob) + bias)))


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
    # Optional grid (C, class_weight) chosen by mean CV AUC, like every other model.
    grid = cfg.get("grid") or {}
    candidates = [dict(zip(grid, v)) for v in itertools.product(*grid.values())] if grid else [{}]
    best = None
    for overrides in candidates:
        run_cfg = {**cfg, **overrides}
        meta_oof = np.zeros((len(y), len(CLASSES)))
        for k in range(5):
            train, valid = folds != k, folds == k
            assert not (set(trainval.lesion_id[train]) & set(trainval.lesion_id[valid]))
            model = make_meta(run_cfg).fit(X_tv[train], y[train])
            meta_oof[valid] = predict_full(model, X_tv[valid])
        auc = cv_scores(y, meta_oof, folds)["auc"][0]
        if len(candidates) > 1:
            print(f"  meta {overrides}  cv auc={auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, run_cfg, meta_oof)
    _, cfg, meta_oof = best

    # Test: meta-learner fitted on ALL OOF rows, applied to the base models' test predictions.
    meta_test = predict_full(make_meta(cfg).fit(X_tv, y), X_te)

    calib = {"nll_before": nll(y, meta_oof), "ece_before": ece(y, meta_oof)}
    if cfg.get("temperature_scaling"):
        T = fit_temperature(y, meta_oof)  # fitted on OOF rows only, never on test
        meta_oof, meta_test = apply_temperature(meta_oof, T), apply_temperature(meta_test, T)
        calib.update(temperature=T, nll_after=nll(y, meta_oof), ece_after=ece(y, meta_oof))
    print("  calibration (OOF): " + "  ".join(f"{k}={v:.4f}" for k, v in calib.items()))

    bias_notes = None
    if cfg.get("class_bias"):
        # Nested: offsets for fold k are learned on the OTHER folds' OOF rows only.
        before = cv_scores(y, meta_oof, folds)["macro_f1"][0]
        biased_oof = np.zeros_like(meta_oof)
        fold_bias = []
        for k in range(5):
            b = tune_bias(meta_oof[folds != k], y[folds != k])
            biased_oof[folds == k] = apply_bias(meta_oof[folds == k], b)
            fold_bias.append(b.round(2).tolist())
        final_bias = tune_bias(meta_oof, y)  # test: learned on all OOF rows, never on test
        meta_oof, meta_test = biased_oof, apply_bias(meta_test, final_bias)
        after = cv_scores(y, meta_oof, folds)["macro_f1"][0]
        bias_notes = {"macro_f1_before": before, "macro_f1_after": after,
                      "fold_offsets": fold_bias, "test_offsets": dict(zip(CLASSES, final_bias.round(2).tolist()))}
        print(f"  class bias (nested): macro-F1 {before:.4f} -> {after:.4f}  "
              f"test offsets {bias_notes['test_offsets']}")

    scores = cv_scores(y, meta_oof, folds)
    print(f"  {'STACK ' + cfg['exp_id']:32s} {format_scores(scores)}")

    notes = {
        "base_models": base_ids,
        "transform": cfg.get("transform", "log"),
        "meta_learner": f"StandardScaler + multinomial LogisticRegression(C={cfg.get('C', 1.0)}, "
                        f"class_weight={cfg.get('class_weight')})",
        "calibration": calib,
        "class_bias": bias_notes,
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
