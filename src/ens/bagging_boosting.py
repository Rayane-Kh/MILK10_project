"""Bagging with OOB error and boosting on [PCA(emb_clin), PCA(emb_derm), tab_all] (Islam).

    python -m src.ens.bagging_boosting configs/islam_bag_rf_01.yaml configs/islam_boost_ada_01.yaml ...

Input: each embedding block is reduced with PCA, fitted INSIDE the training folds, then
concatenated with the tabular block. Models:
  rf  : Random Forest (bagging of trees), with out-of-bag (OOB) estimate
  ada : AdaBoost on shallow trees
  gb  : gradient boosting (sklearn HistGradientBoostingClassifier)
  xgb : XGBoost (early stopping on an inner split of the training folds)

OOB vs CV: in each fold the forest is trained on 4 folds. Its OOB estimate (trees scored on
the training lesions they did not see in their bootstrap sample) is compared with the score
on the held-out 5th fold, i.e. the CV estimate, for the same model.
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.common.metrics import evaluate_predictions
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens.common import (
    align_features, cv_scores, format_scores, full_proba, load_config, oof_and_test,
    trainval_and_test, write_predictions,
)
from src.ens.tabular import _fit_fold


class BlockPCA:
    """PCA per embedding block and median imputation of the tabular block (missing flags are
    already columns), both fitted only on the rows given to fit()."""

    def __init__(self, block_sizes, n_components, n_tab):
        self.block_sizes, self.n_components, self.n_tab = block_sizes, n_components, n_tab

    def fit(self, X):
        self.pcas, start = [], 0
        for size in self.block_sizes:
            pca = PCA(n_components=self.n_components, random_state=GLOBAL_SEED)
            self.pcas.append(pca.fit(X[:, start:start + size]))
            start += size
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[:, start:start + self.n_tab])
        return self

    def transform(self, X):
        parts, start = [], 0
        for size, pca in zip(self.block_sizes, self.pcas):
            parts.append(pca.transform(X[:, start:start + size]))
            start += size
        parts.append(self.imputer.transform(X[:, start:start + self.n_tab]))
        return np.hstack(parts).astype(np.float32)

    def explained(self):
        return [round(float(p.explained_variance_ratio_.sum()), 3) for p in self.pcas]


def make_fit_predict(cfg, block_sizes, n_tab):
    kind = cfg["model"]
    p = cfg.get("params", {})

    def fit_predict(X_tr, y_tr, X_preds):
        reducer = BlockPCA(block_sizes, cfg.get("pca_components", 32), n_tab).fit(X_tr)
        Z_tr = reducer.transform(X_tr)
        Z_preds = [reducer.transform(X) for X in X_preds]
        info = {"pca_explained": reducer.explained()}
        weight = compute_sample_weight("balanced", y_tr)

        if kind == "rf":
            model = RandomForestClassifier(
                n_estimators=p.get("n_estimators", 500), max_features=p.get("max_features", "sqrt"),
                min_samples_leaf=p.get("min_samples_leaf", 2), class_weight="balanced_subsample",
                oob_score=True, bootstrap=True, n_jobs=-1, random_state=GLOBAL_SEED,
            ).fit(Z_tr, y_tr)
            oob = np.nan_to_num(model.oob_decision_function_)
            rep = evaluate_predictions(y_tr, oob)
            info.update(oob_accuracy=float(model.oob_score_), oob_auc=rep["mean"]["auc"],
                        oob_macro_f1=rep["argmax_macro_f1"], oob_error=1.0 - float(model.oob_score_))
        elif kind == "ada":
            model = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=p.get("max_depth", 2), random_state=GLOBAL_SEED),
                n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.5),
                random_state=GLOBAL_SEED,
            ).fit(Z_tr, y_tr, sample_weight=weight)
        elif kind == "gb":
            model = HistGradientBoostingClassifier(
                learning_rate=p.get("learning_rate", 0.05), max_iter=p.get("max_iter", 1000),
                max_depth=p.get("max_depth", 4), l2_regularization=p.get("l2_regularization", 1.0),
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                class_weight="balanced", random_state=GLOBAL_SEED,
            ).fit(Z_tr, y_tr)
            info["n_iter"] = int(model.n_iter_)
        elif kind == "xgb":
            model = _fit_fold(Z_tr, y_tr, p, {**cfg, "class_weight": "balanced"})
            info["best_iteration"] = int(model.best_iteration) + 1
        else:
            raise ValueError(f"Unknown model: {kind}")
        return [full_proba(model, Z) for Z in Z_preds], info

    return fit_predict


def run(config_path, repo_root="."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    folds = trainval["fold"].to_numpy()
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()

    blocks_tv = [align_features(repo_root, [n], tv_ids) for n in cfg["embeddings"]]
    blocks_te = [align_features(repo_root, [n], te_ids) for n in cfg["embeddings"]]
    tab_tv = align_features(repo_root, cfg["tabular"], tv_ids)
    tab_te = align_features(repo_root, cfg["tabular"], te_ids)
    X_tv, X_te = np.hstack(blocks_tv + [tab_tv]), np.hstack(blocks_te + [tab_te])
    sizes = [b.shape[1] for b in blocks_tv]
    print(f"[{cfg['exp_id']}] model={cfg['model']} blocks={sizes}+tab{tab_tv.shape[1]} "
          f"-> PCA {cfg.get('pca_components', 32)} per embedding")

    fit_predict = make_fit_predict(cfg, sizes, tab_tv.shape[1])
    oof, test_prob, infos = oof_and_test(fit_predict, X_tv, y, folds, X_te)
    scores = cv_scores(y, oof, folds)
    notes = {"model": cfg["model"], "params": cfg.get("params", {}), "embeddings": cfg["embeddings"],
             "tabular": cfg["tabular"], "pca_components": cfg.get("pca_components", 32),
             "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()},
             "fold_info": infos[:-1], "final_fit_info": infos[-1]}

    if cfg["model"] == "rf":
        # OOB estimate (inside each training fit) vs CV estimate (on the held-out fold).
        cv_acc = [accuracy_score(y[folds == k], oof[folds == k].argmax(1)) for k in range(5)]
        cv_auc = [evaluate_predictions(y[folds == k], oof[folds == k])["mean"]["auc"] for k in range(5)]
        comparison = {
            "oob_accuracy": [i["oob_accuracy"] for i in infos[:-1]], "cv_accuracy": cv_acc,
            "oob_auc": [i["oob_auc"] for i in infos[:-1]], "cv_auc": cv_auc,
            "oob_error_full_trainval": infos[-1]["oob_error"],
        }
        notes["oob_vs_cv"] = comparison
        print(f"  OOB accuracy {np.mean(comparison['oob_accuracy']):.4f} vs CV accuracy {np.mean(cv_acc):.4f} | "
              f"OOB AUC {np.mean(comparison['oob_auc']):.4f} vs CV AUC {np.mean(cv_auc):.4f} | "
              f"OOB error (all trainval) {comparison['oob_error_full_trainval']:.4f}")

    out = write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, test_prob, notes)
    print(f"  {format_scores(scores)}  -> {out}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    for path in args.configs:
        run(path, args.repo_root)


if __name__ == "__main__":
    main()
