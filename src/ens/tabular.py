"""Tabular features and tabular XGBoost (Islam).

Step 1 - build the three feature files (one row per lesion, all 5,240 lesions):
    python -m src.ens.tabular build

Step 2 - train XGBoost with the 5 frozen folds (one config per run):
    python -m src.ens.tabular train configs/islam_tab_xgb_01.yaml
    python -m src.ens.tabular train configs/islam_tab_xgb_demo_01.yaml configs/islam_tab_xgb_monet_01.yaml

Inputs come ONLY from training_input.csv (age_approx, sex, skin_tone_class, site and the
7 MONET scores of each image). training_supp.csv and metadata.csv are never read here.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src.common.classes import CLASSES
from src.common.io import load_training_input
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens.common import (
    align_features, cv_scores, format_scores, load_config, save_feature,
    trainval_and_test, write_predictions,
)

DEMO_COLUMNS = ["age_approx", "sex", "skin_tone_class", "site"]
MONET_KEYS = [
    "ulceration_crust", "hair", "vasculature_vessels", "erythema",
    "pigmented", "gel_water_drop_fluid", "skin_markings_pen_ink",
]
# Columns that leak the label (contract section 2). They must never reach a model.
FORBIDDEN = {
    "diagnosis_full", "diagnosis_confirm_type", "invasion_thickness_interval",
    "diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4",
    "melanocytic", "concomitant_biopsy", "image_manipulation", *CLASSES,
}


# ============================== features ==============================

def _modality(image_type):
    text = str(image_type).lower()
    if text.startswith("clinical"):
        return "clin"
    if text.startswith("dermoscop"):
        return "derm"
    raise ValueError(f"Unknown image_type: {image_type!r}")


def _monet_columns(frame):
    found = {}
    for key in MONET_KEYS:
        # Real names can carry a suffix, e.g. MONET_skin_markings_pen_ink_purple_pen.
        matches = [c for c in frame.columns if c.lower().startswith(f"monet_{key}")]
        if len(matches) != 1:
            raise ValueError(f"MONET score '{key}': expected 1 column, found {matches}")
        found[key] = matches[0]
    return found


def _add_missing(out, name, values):
    out[name] = values
    out[f"{name}_missing"] = values.isna().astype(np.float32)


def build_tables(raw, lesion_order):
    """Return (demo, monet) DataFrames indexed by lesion_id, in lesion_order."""
    monet_cols = _monet_columns(raw)
    used = set(DEMO_COLUMNS) | set(monet_cols.values())
    assert not (used & FORBIDDEN), f"LEAK: forbidden columns used: {used & FORBIDDEN}"

    raw = raw.copy()
    raw["lesion_id"] = raw["lesion_id"].astype(str)
    raw["mod"] = raw["image_type"].map(_modality)
    counts = raw.groupby("lesion_id")["mod"].agg(sorted)
    bad = counts[counts.map(lambda m: m != ["clin", "derm"])]
    assert bad.empty, f"{len(bad)} lesions do not have exactly 1 clinical + 1 dermoscopic row"

    # Demographics are lesion-level: take the first non-missing value of the two rows.
    lesion = raw.groupby("lesion_id")[DEMO_COLUMNS].first().reindex(lesion_order)

    demo = pd.DataFrame(index=lesion.index)
    _add_missing(demo, "age_approx", pd.to_numeric(lesion["age_approx"], errors="coerce"))
    _add_missing(demo, "skin_tone_class", pd.to_numeric(lesion["skin_tone_class"], errors="coerce"))
    for column in ("sex", "site"):
        values = lesion[column].astype("string").str.strip().str.lower()
        values = values.where(values.ne("") & values.notna())
        for level in sorted(values.dropna().unique()):
            demo[f"{column}={level}"] = values.eq(level).fillna(False).astype(np.float32)
        demo[f"{column}_missing"] = values.isna().astype(np.float32)

    monet = pd.DataFrame(index=lesion.index)
    for mod in ("clin", "derm"):
        part = raw[raw["mod"] == mod].set_index("lesion_id").reindex(lesion_order)
        for key, column in monet_cols.items():
            monet[f"{mod}_monet_{key}"] = pd.to_numeric(part[column], errors="coerce")
        monet[f"{mod}_monet_missing"] = part[list(monet_cols.values())].isna().any(axis=1).astype(np.float32)
    return demo, monet


def build(repo_root=".", data_root=None):
    split = pd.read_csv(Path(repo_root) / "splits" / "split_v1.csv",
                        usecols=["lesion_id"], dtype={"lesion_id": str})
    order = split["lesion_id"].tolist()  # contract: same order as split_v1.csv
    raw = load_training_input(data_root)
    demo, monet = build_tables(raw, order)
    full = pd.concat([demo, monet], axis=1)
    assert len(full) == len(order) == len(set(order))

    for name, table, meta in (
        ("tab_demo", demo, "demographics: age, sex, skin tone, site (one-hot) + missing flags"),
        ("tab_monet", monet, "7 MONET scores per image (clin + derm) + missing flags"),
        ("tab_all", full, "tab_demo + tab_monet"),
    ):
        path = save_feature(repo_root, name, order, table.to_numpy(np.float32), meta, table.columns)
        nan_share = float(table.isna().to_numpy().mean())
        print(f"{path}  shape={table.shape}  NaN share={nan_share:.3f}")


# ============================== XGBoost ==============================

def _make_xgb(params, n_estimators, early_stopping):
    from xgboost import XGBClassifier
    return XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASSES),
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=GLOBAL_SEED,
        n_jobs=-1,
        **params,
    )


def _fit_fold(X_tr, y_tr, params, cfg):
    """Fit on training folds; early stopping uses an inner split OF THE TRAINING FOLDS."""
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_tr, y_tr, test_size=cfg.get("inner_val", 0.1),
        stratify=y_tr, random_state=GLOBAL_SEED,
    )
    weight = compute_sample_weight("balanced", y_fit) if cfg.get("class_weight") == "balanced" else None
    model = _make_xgb(params, cfg.get("max_estimators", 2000), cfg.get("early_stopping", 50))
    model.fit(X_fit, y_fit, sample_weight=weight, eval_set=[(X_es, y_es)], verbose=False)
    return model


def run_cv(X, y, folds, params, cfg):
    oof = np.zeros((len(y), len(CLASSES)))
    best_iters = []
    for k in range(5):
        train, valid = folds != k, folds == k
        model = _fit_fold(X[train], y[train], params, cfg)
        oof[valid] = model.predict_proba(X[valid])
        best_iters.append(int(model.best_iteration) + 1)
    return oof, best_iters


def train(config_path, repo_root="."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    folds = trainval["fold"].to_numpy()

    X_tv = align_features(repo_root, cfg["features"], trainval["lesion_id"].tolist())
    X_te = align_features(repo_root, cfg["features"], test["lesion_id"].tolist())
    print(f"[{cfg['exp_id']}] features={cfg['features']} X={X_tv.shape}")

    # Small grid, scored on the 5 frozen folds only (mean AUC, the contract's selection metric).
    grid = cfg.get("grid") or {}
    keys = sorted(grid)
    best = None
    for values in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
        params = {**cfg.get("params", {}), **dict(zip(keys, values))}
        oof, iters = run_cv(X_tv, y, folds, params, cfg)
        scores = cv_scores(y, oof, folds)
        print(f"  {params}  best_iter={iters}  {format_scores(scores)}")
        if best is None or scores["auc"][0] > best["scores"]["auc"][0]:
            best = {"params": params, "oof": oof, "iters": iters, "scores": scores}

    # Test predictions: retrain on ALL trainval, number of trees = mean early-stopping point.
    n_trees = int(round(np.mean(best["iters"])))
    weight = compute_sample_weight("balanced", y) if cfg.get("class_weight") == "balanced" else None
    final = _make_xgb(best["params"], n_trees, None)
    final.fit(X_tv, y, sample_weight=weight, verbose=False)
    test_prob = final.predict_proba(X_te)

    notes = {
        "features": cfg["features"],
        "params": best["params"],
        "n_trees_final": n_trees,
        "fold_best_iterations": best["iters"],
        "cv": {k: {"mean": m, "std": s} for k, (m, s) in best["scores"].items()},
    }
    out = write_predictions(repo_root, cfg["exp_id"], trainval["lesion_id"], best["oof"],
                            test["lesion_id"], test_prob, notes)
    print(f"[{cfg['exp_id']}] BEST {best['params']}  {format_scores(best['scores'])}  -> {out}")
    return best["scores"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data-root", default=None, help="else MILK10K_DATA_ROOT env var")
    t = sub.add_parser("train")
    t.add_argument("configs", nargs="+")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.repo_root, data_root=args.data_root)
    else:
        for path in args.configs:
            train(path, args.repo_root)


if __name__ == "__main__":
    main()
