
"""Step 3 - classifiers on the 5 fixed folds  ->  predictions/<exp_id>/{oof.csv,test.csv}

For every grid point: fit on 4 folds, predict the 5th (out-of-fold). The best grid point
(select_metric, mean over folds) gives oof.csv; it is then retrained on ALL trainval lesions
to predict the test lesions (test.csv). No test score is computed here.
Scaler and PCA are fitted inside the training folds only.

    python -m src.hand.run --config configs/khelfa_hand_svm_01.yaml
    python -m src.hand.run --config configs/khelfa_hand_rf_01.yaml --features hand_color_derm --exp-id khelfa_hand_rf_color_derm
"""


from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.common.classes import CLASSES
from src.common.io import load_split, load_test_ids
from src.common.metrics import compute_metrics
from src.common.seed import seed_everything
from src.hand.features import load_features

N_CLASSES = len(CLASSES)
METRICS = ("argmax_macro_f1", "auc", "average_precision", "balanced_accuracy")


def build_pipeline(model: str, params: dict, pca, seed: int, n_jobs: int) -> Pipeline:
    params = dict(params)
    steps = [("scaler", StandardScaler())]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=seed)))
    if model == "logreg":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", **params)
    elif model == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, **params)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=n_jobs, random_state=seed, **params)
    elif model == "knn":
        clf = KNeighborsClassifier(weights="distance", n_jobs=n_jobs, **params)
    else:
        raise ValueError(f"Unknown model {model}")
    steps.append(("clf", clf))
    return Pipeline(steps)


def full_proba(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    p = pipe.predict_proba(X)
    out = np.zeros((len(X), N_CLASSES))
    out[:, pipe.classes_.astype(int)] = p
    return out


def grid_points(grid: dict, fixed: dict, pca) -> List[Tuple[dict, object]]:
    grid = dict(grid or {})
    keys = list(grid)
    pts = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(fixed or {})
        p.update(dict(zip(keys, vals)))
        pc = p.pop("pca", pca)
        pts.append((p, pc))
    return pts or [(dict(fixed or {}), pca)]


def fold_metrics(y, prob, folds) -> List[dict]:
    out = []
    for k in sorted(np.unique(folds)):
        m = folds == k
        rep = compute_metrics(y[m], prob[m])
        out.append({"fold": int(k), "argmax_macro_f1": rep.argmax_macro_f1,
                    "auc": rep.macro_mean["auc"], "average_precision": rep.macro_mean["average_precision"],
                    "balanced_accuracy": rep.balanced_accuracy})
    return out


def summarize(per_fold: List[dict]) -> Dict[str, Dict[str, float]]:
    return {m: {"mean": float(np.nanmean([f[m] for f in per_fold])),
                "std": float(np.nanstd([f[m] for f in per_fold]))} for m in METRICS}


def _to_df(ids, prob) -> pd.DataFrame:
    df = pd.DataFrame(prob, columns=list(CLASSES))
    df.insert(0, "lesion_id", list(ids))
    return df


def run_experiment(cfg: dict, repo_root: str = ".", features: Optional[str] = None,
                   exp_id: Optional[str] = None, write_predictions: bool = True,
                   verbose: bool = True) -> dict:
    features = features or cfg["features"]
    exp_id = exp_id or cfg["exp_id"]
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    model, n_jobs = cfg["model"], int(cfg.get("n_jobs", -1))
    select = cfg.get("select_metric", "argmax_macro_f1")
    if select not in METRICS:
        raise ValueError(f"select_metric must be in {METRICS}")

    ids, X = load_features(features, repo_root)
    pos = {i: k for k, i in enumerate(ids)}
    tv, te = load_split(repo_root), load_test_ids(repo_root)
    miss = [i for i in list(tv.lesion_id) + list(te.lesion_id) if i not in pos]
    if miss:
        raise ValueError(f"{len(miss)} lesion_ids missing in {features}.npz (e.g. {miss[:3]})")
    Xtv = X[[pos[i] for i in tv.lesion_id]]
    Xte = X[[pos[i] for i in te.lesion_id]]
    y = np.array([CLASSES.index(l) for l in tv.label])
    folds = tv.fold.values

    pts = grid_points(cfg.get("grid"), cfg.get("fixed"), cfg.get("pca"))
    if len(pts) > 8:
        raise ValueError(f"Grid has {len(pts)} points; keep it small (<= 8).")
    t0 = time.time()
    best = None
    results = []
    for params, pca in pts:
        oof = np.zeros((len(Xtv), N_CLASSES))
        for k in sorted(np.unique(folds)):
            tr, va = folds != k, folds == k
            pipe = build_pipeline(model, params, pca, seed, n_jobs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(Xtv[tr], y[tr])
            oof[va] = full_proba(pipe, Xtv[va])
        pf = fold_metrics(y, oof, folds)
        sm = summarize(pf)
        results.append({"params": params, "pca": pca, "cv": sm})
        if verbose:
            print(f"[{exp_id}] params={params} pca={pca}  "
                  f"F1={sm['argmax_macro_f1']['mean']:.3f}  AUC={sm['auc']['mean']:.3f}  AP={sm['average_precision']['mean']:.3f}")
        score = sm[select]["mean"]
        if best is None or score > best["score"]:
            best = {"score": score, "params": params, "pca": pca, "oof": oof, "per_fold": pf, "cv": sm}

    summary = {"exp_id": exp_id, "features": features, "model": model, "select_metric": select,
               "best_params": best["params"], "best_pca": best["pca"], "n_grid": len(pts),
               "cv": best["cv"], "per_fold": best["per_fold"], "grid": results,
               "seconds": round(time.time() - t0, 1), "seed": seed}

    if write_predictions:
        out = Path(repo_root) / "predictions" / exp_id
        out.mkdir(parents=True, exist_ok=True)
        _to_df(tv.lesion_id, best["oof"]).to_csv(out / "oof.csv", index=False, float_format="%.6f")
        pipe = build_pipeline(model, best["params"], best["pca"], seed, n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(Xtv, y)  # all trainval lesions
        _to_df(te.lesion_id, full_proba(pipe, Xte)).to_csv(out / "test.csv", index=False, float_format="%.6f")
        if verbose:
            print(f"[{exp_id}] wrote {out}/oof.csv and test.csv")

    log = Path(repo_root) / "logs" / "hand"
    log.mkdir(parents=True, exist_ok=True)
    with open(log / f"{exp_id}_cv.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", default=None, help="override the feature file name")
    ap.add_argument("--exp-id", default=None, help="override the experiment id")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--no-predictions", action="store_true", help="CV only (no oof/test csv)")
    a = ap.parse_args()
    with open(a.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    s = run_experiment(cfg, a.repo_root, a.features, a.exp_id, write_predictions=not a.no_predictions)
    c = s["cv"]
    print(f"\n{s['exp_id']}  best={s['best_params']} pca={s['best_pca']}\n"
          f"  macro-F1 {c['argmax_macro_f1']['mean']:.3f} +/- {c['argmax_macro_f1']['std']:.3f} | "
          f"AUC {c['auc']['mean']:.3f} | AP {c['average_precision']['mean']:.3f}   ({s['seconds']} s)")
    print("Next: python -m src.eval.score", s["exp_id"], "(Adel's tool) and python -m src.hand.check_outputs")


if __name__ == "__main__":
    main()

    