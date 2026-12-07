"""Early fusion by concatenation: [emb_clin, emb_derm, tab_all] -> one model (Islam).

    python -m src.ens.concat_fusion configs/islam_concat_lr_01.yaml configs/islam_concat_mlp_01.yaml

This is the competitor of the stack (late fusion). Models:
  lr  : median imputation + standardization + multinomial logistic regression,
        C chosen on the 5 frozen folds (mean AUC)
  mlp : same preprocessing + small PyTorch MLP (hidden layers, dropout, class-weighted
        cross-entropy, early stopping on an inner split of the training folds)
All preprocessing is fitted inside the training folds.
(XGBoost on the PCA-reduced concatenation is islam_boost_xgb_01, same input.)
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.common.classes import CLASSES
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens.common import (
    align_features, cv_scores, format_scores, full_proba, load_config, oof_and_test,
    trainval_and_test, write_predictions,
)


def preprocess(X_tr):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(X_tr)


def lr_fit_predict(C):
    def fit_predict(X_tr, y_tr, X_preds):
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=GLOBAL_SEED),
        ).fit(X_tr, y_tr)
        return [full_proba(model, X) for X in X_preds], {"C": C}
    return fit_predict


def mlp_fit_predict(p):
    import torch
    from torch import nn

    def build(n_in):
        layers, width = [], n_in
        for h in p.get("hidden", [256]):
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(p.get("dropout", 0.3))]
            width = h
        layers.append(nn.Linear(width, len(CLASSES)))
        return nn.Sequential(*layers)

    def fit_predict(X_tr, y_tr, X_preds):
        torch.manual_seed(GLOBAL_SEED)
        prep = preprocess(X_tr)
        X_fit, X_es, y_fit, y_es = train_test_split(
            prep.transform(X_tr), y_tr, test_size=p.get("inner_val", 0.1),
            stratify=y_tr, random_state=GLOBAL_SEED)
        present = np.unique(y_fit)
        weights = np.ones(len(CLASSES))
        weights[present] = compute_class_weight("balanced", classes=present, y=y_fit)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

        model = build(X_fit.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-4))
        Xf, yf = torch.tensor(X_fit, dtype=torch.float32), torch.tensor(y_fit)
        Xe, ye = torch.tensor(X_es, dtype=torch.float32), torch.tensor(y_es)
        gen = torch.Generator().manual_seed(GLOBAL_SEED)
        best, best_state, patience, epoch = np.inf, None, 0, 0
        for epoch in range(p.get("max_epochs", 200)):
            model.train()
            for idx in torch.randperm(len(Xf), generator=gen).split(p.get("batch_size", 128)):
                opt.zero_grad()
                loss_fn(model(Xf[idx]), yf[idx]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val = float(loss_fn(model(Xe), ye))
            if val < best - 1e-4:
                best, patience = val, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= p.get("patience", 15):
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            probs = [torch.softmax(model(torch.tensor(prep.transform(X), dtype=torch.float32)), 1).numpy()
                     for X in X_preds]
        return probs, {"epochs": epoch + 1, "best_inner_val_loss": best}
    return fit_predict


def run(config_path, repo_root="."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    folds = trainval["fold"].to_numpy()
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()
    names = cfg["embeddings"] + cfg["tabular"]
    X_tv, X_te = align_features(repo_root, names, tv_ids), align_features(repo_root, names, te_ids)
    print(f"[{cfg['exp_id']}] model={cfg['model']} input={names} X={X_tv.shape}")

    if cfg["model"] == "lr":
        best = None
        for C in cfg.get("C_grid", [0.01, 0.1, 1.0]):
            oof, test_prob, infos = oof_and_test(lr_fit_predict(C), X_tv, y, folds, X_te)
            scores = cv_scores(y, oof, folds)
            print(f"  C={C:<6} {format_scores(scores)}")
            if best is None or scores["auc"][0] > best[2]["auc"][0]:
                best = (oof, test_prob, scores, infos)
        oof, test_prob, scores, infos = best
    elif cfg["model"] == "mlp":
        oof, test_prob, infos = oof_and_test(mlp_fit_predict(cfg.get("params", {})), X_tv, y, folds, X_te)
        scores = cv_scores(y, oof, folds)
    else:
        raise ValueError(cfg["model"])

    notes = {"model": cfg["model"], "input": names, "params": cfg.get("params", {}),
             "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()},
             "fold_info": infos[:-1], "final_fit_info": infos[-1]}
    out = write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, test_prob, notes)
    print(f"  BEST {infos[-1]}  {format_scores(scores)}  -> {out}")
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
