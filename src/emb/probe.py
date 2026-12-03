"""src/emb/probe.py - linear probing sur embeddings gelés (Raid).

Exemple :
  python -m src.emb.probe --feat features/emb_dinov2s_clin.npz --exp raid_emb_dinov2s_lp_clin_01

Protocole (contrat) :
  - StandardScaler + LogisticRegression(class_weight='balanced') DANS chaque fold
  - C choisi sur les 5 folds (AUC macro OOF)
  - oof.csv : chaque lesion trainval prédite par un modèle qui ne l'a pas vue
  - test.csv : modèle réentraîné sur tout trainval, prédit le test (jamais utilisé pour choisir C)
  - pas de métriques officielles ici : c'est metrics.py d'Adel qui les calcule
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.common.classes import CLASSES
except Exception:  # repli si classes.py a un autre nom de variable
    CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
               "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]

SEED = 42


def make_model(C):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED),
    )


def to_11(model, X):
    """predict_proba -> matrice N x 11 dans l'ordre officiel (colonnes absentes = 0)."""
    P = np.zeros((len(X), len(CLASSES)), dtype=np.float32)
    clf = model[-1]
    proba = model.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        P[:, c] = proba[:, j]
    return P


def macro_auc(y, P):
    aucs = []
    for k in range(len(CLASSES)):
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            aucs.append(roc_auc_score(yk, P[:, k]))
    return float(np.mean(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--exp", required=True, help="ex: raid_emb_dinov2s_lp_clin_01")
    ap.add_argument("--split", default="splits/split_v1.csv")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--grid", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    a = ap.parse_args()

    z = np.load(a.feat, allow_pickle=True)
    split = pd.read_csv(a.split)
    assert (z["lesion_id"].astype(str) == split["lesion_id"].astype(str).values).all(), \
        "ordre des lesion_id different de split_v1.csv"
    X = z["X"]
    cls2i = {c: i for i, c in enumerate(CLASSES)}
    y = split["label"].map(cls2i).values
    assert not np.isnan(y.astype(float)).any(), "label inconnu : verifie classes.py"
    y = y.astype(int)

    tv = (split["set"] == "trainval").values
    te = (split["set"] == "test").values
    fold = split["fold"].values

    # 1) choix de C par OOF sur les 5 folds
    best = None
    for C in a.grid:
        oof = np.zeros((len(split), len(CLASSES)), dtype=np.float32)
        for f in range(5):
            tr = tv & (fold != f)
            va = tv & (fold == f)
            m = make_model(C).fit(X[tr], y[tr])
            oof[va] = to_11(m, X[va])
        auc = macro_auc(y[tv], oof[tv])
        print(f"C={C:<7} AUC macro OOF = {auc:.4f}", flush=True)
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    auc, C, oof = best
    print(f"==> meilleur C = {C} (AUC macro {auc:.4f})")

    # 2) test : modele entraine sur tout trainval
    m = make_model(C).fit(X[tv], y[tv])
    P_test = to_11(m, X[te])

    ids = split["lesion_id"].values
    d = os.path.join(a.out, a.exp)
    os.makedirs(d, exist_ok=True)
    pd.concat([pd.DataFrame({"lesion_id": ids[tv]}),
               pd.DataFrame(oof[tv], columns=CLASSES)], axis=1).to_csv(os.path.join(d, "oof.csv"), index=False)
    pd.concat([pd.DataFrame({"lesion_id": ids[te]}),
               pd.DataFrame(P_test, columns=CLASSES)], axis=1).to_csv(os.path.join(d, "test.csv"), index=False)
    print("ecrit :", d, "| oof", tv.sum(), "lignes | test", te.sum(), "lignes")


if __name__ == "__main__":
    main()
