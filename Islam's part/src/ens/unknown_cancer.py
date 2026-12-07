"""MAL_OTH as "none of the known classes": submission file of the hidden-cancer experiment (Islam).

    python -I src/ens/unknown_cancer.py        # needs official_test.py prepare, predict and submit first

Rule (fixed on trainval by hiding MEL, SCCKA, AKIEC and BCC in turn): a 10-class model never sees MAL_OTH; the 1% of
lesions with the weakest top class are answered MAL_OTH; every other lesion keeps stack 10's answer.
It did NOT help in cross-validation (0/8 MAL_OTH found, macro-F1 0.5477 -> 0.5464). Nothing here uses official results.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.classes import CLASSES
from src.ens.common import align_features, read_predictions, trainval_and_test

OFF, WORK = ROOT / "official_test", ROOT / "official_test" / "work"
M, K, SHARE = CLASSES.index("MAL_OTH"), len(CLASSES), 0.01
nrm = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6))
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def features(ids):
    return (np.hstack([nrm(align_features(WORK, [e], ids)) for e in ("emb_omake_clin", "emb_omake_derm")]),
            align_features(WORK, ["tab_all"], ids))


def weak_top_class(train, y, new):
    """1 - probability of the best class, from a model trained without any MAL_OTH lesion."""
    keep = y != M
    sc = StandardScaler().fit(train[0][keep])
    pc = PCA(256, random_state=0).fit(sc.transform(train[0][keep]))
    ti = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(train[1][keep])
    Z = lambda e, t: np.hstack([pc.transform(sc.transform(e)), ti.transform(t)])
    model = LogisticRegression(C=0.003, class_weight="balanced", max_iter=3000).fit(Z(train[0][keep], train[1][keep]), y[keep])
    return 1 - model.predict_proba(Z(*new)).max(1)


def flagged(s):
    return np.argsort(np.argsort(-s)) / len(s) < SHARE


def main():
    trainval, y, _ = trainval_and_test(WORK)
    ids, f = trainval.lesion_id.tolist(), trainval.fold.to_numpy()
    E, T = features(ids)

    # 1) Same numbers as the experiment, on trainval.
    s, flag = np.zeros(len(y)), np.zeros(len(y), bool)
    for k in range(5):
        tr, va = f != k, f == k
        s[va] = weak_top_class((E[tr], T[tr]), y[tr], (E[va], T[va]))
        flag[va] = flagged(s[va])
    base = read_predictions(ROOT, "islam_stack_lr_10", "oof").set_index("lesion_id").loc[ids, list(CLASSES)].to_numpy().argmax(1)
    mf = lambda p: np.mean([f1_score(y[f == k], p[f == k], average="macro", labels=range(K), zero_division=0) for k in range(5)])
    print(f"CHECK trainval: AUC {roc_auc_score(y == M, s):.3f}  found {(flag & (y == M)).sum()}/8 with {flag.sum()} flagged  "
          f"macro-F1 {mf(base):.4f} -> {mf(np.where(flag, M, base)):.4f}")

    # 2) Official lesions: the model is trained on all trainval lesions except MAL_OTH.
    old = pd.read_csv(OFF / "submission_stack10_v2.csv", dtype={"lesion_id": str})
    V = old[list(CLASSES)].to_numpy()
    s = weak_top_class((E, T), y, features(old.lesion_id.tolist()))
    flag = flagged(s)
    cut = (s[flag].min() + s[~flag].max()) / 2
    W = V.copy()
    Z = logit(V[flag])
    Z[:, M] = -np.inf
    W[flag] = sigmoid(Z - Z.max(1, keepdims=True) + logit(0.49))      # stack 10's answer drops just below 0.5
    W[:, M] = sigmoid(logit(s) - logit(cut))                          # MAL_OTH column = the new score, cut-off at 0.5

    out = OFF / "submission_hidden_cancer.csv"
    new = pd.DataFrame(W, columns=list(CLASSES))
    new.insert(0, "lesion_id", old.lesion_id)
    new.to_csv(out, index=False, float_format="%.6f")

    back = pd.read_csv(out, dtype={"lesion_id": str})
    B = back[list(CLASSES)].to_numpy()
    assert list(back.columns) == ["lesion_id", *CLASSES] and len(back) == 479 and back.lesion_id.is_unique
    assert np.isfinite(B).all() and B.min() >= 0 and B.max() <= 1 and ((B >= 0.5).sum(1) == 1).all()
    assert ((B[:, M] >= 0.5) == flag).all() and (B[~flag].argmax(1) == V[~flag].argmax(1)).all()
    others = [c for c in range(K) if c != M]
    assert np.allclose(B[~flag][:, others], V[~flag][:, others])
    print(f"{out}  rows {len(back)}, answers changed to MAL_OTH: {flag.sum()}")
    for i in np.flatnonzero(flag):
        print(f"  {old.lesion_id[i]}: {CLASSES[V[i].argmax()]} -> MAL_OTH")


if __name__ == "__main__":
    main()
