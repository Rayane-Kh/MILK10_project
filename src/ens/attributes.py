"""Group (attribute) decomposition for rare classes - dataset-agnostic (Islam).

    python -m src.ens.attributes configs/islam_attr_manual_01.yaml configs/islam_attr_auto_01.yaml

Why: a rare class is too small to learn on its own (MILK10k MAL_OTH: 8 lesions), but it is usually
the INTERSECTION of broad, well-populated groups. MAL_OTH = "other proliferation" (BEN_OTH + MAL_OTH,
45 lesions) AND "malignant" (~3,200 lesions). Learn one binary detector per group, then score every
class by how well an input matches the class's membership pattern (Direct Attribute Prediction,
Lampert et al., CVPR 2009 / TPAMI 2014):

    log s_c(x) = sum_g [ A[c,g] * log p_g(x) + (1 - A[c,g]) * log(1 - p_g(x)) ],  P = softmax(log s)

Where the groups come from (config key `taxonomy`):
  * a dict {group_name: [class, ...]}  - written from the dataset's official class definitions;
  * "auto"                             - no domain knowledge: agglomerative clustering of the class
                                         centroids, computed on the TRAINING rows only; every internal
                                         node of the dendrogram (except the root) becomes a group.
`include_leaves: true` adds one one-vs-rest detector per class, so two classes never share a pattern.

Everything that sees labels (scaler, PCA, centroids, dendrogram, detectors) is fitted inside each
training fold. The core (`fit_attribute_model`, `auto_taxonomy`) only needs numpy arrays and integer
labels, so it works for any dataset; `run()` is the MILK10k contract wrapper.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6


# ------------------------------ generic core ------------------------------

def auto_taxonomy(Z, y, n_classes):
    """Groups = internal nodes of an average-linkage dendrogram over class centroids (cosine).

    Z: features of the TRAINING rows (already preprocessed), y: their integer labels.
    Returns {name: sorted list of class indices}, root excluded. A class absent from y is skipped.
    """
    present = [c for c in range(n_classes) if (y == c).any()]
    cent = np.stack([Z[y == c].mean(0) for c in present])
    members = {i: [c] for i, c in enumerate(present)}
    groups = {}
    for step, (a, b, _, _) in enumerate(linkage(cent, method="average", metric="cosine")):
        node = len(present) + step
        members[node] = sorted(members[int(a)] + members[int(b)])
        if len(members[node]) < len(present):
            groups[f"auto{step}"] = members[node]
    return groups


def attribute_matrix(groups, n_classes, include_leaves=True):
    """A[c, g] = 1 if class c belongs to group g. Columns: given/auto groups, then one per class."""
    cols = [list(m) for m in groups.values()]
    names = list(groups)
    if include_leaves:
        cols += [[c] for c in range(n_classes)]
        names += [f"leaf{c}" for c in range(n_classes)]
    A = np.zeros((n_classes, len(cols)))
    for g, m in enumerate(cols):
        A[m, g] = 1.0
    return A, names


def fit_attribute_model(X, y, n_classes, taxonomy="auto", include_leaves=True, n_pca=64, C=0.01,
                        seed=0):
    """Fit preprocessing + one balanced binary detector per group. Returns a predict(X) function
    that gives (n, n_classes) probabilities, and an info dict (groups actually used)."""
    prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         PCA(min(n_pca, X.shape[1], len(X) - 1), random_state=seed)).fit(X)
    Z = prep.transform(X)
    groups = auto_taxonomy(Z, y, n_classes) if taxonomy == "auto" else dict(taxonomy)
    A, names = attribute_matrix(groups, n_classes, include_leaves)
    detectors = []
    for g in range(A.shape[1]):
        t = A[y, g]
        if t.min() == t.max():          # group empty or covering every training row: no information
            detectors.append(None)
            continue
        detectors.append(LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                            random_state=seed).fit(Z, t))

    def predict(X_new):
        Zn = prep.transform(X_new)
        logs = np.zeros((len(Zn), n_classes))
        for g, det in enumerate(detectors):
            if det is None:
                continue
            p = np.clip(det.predict_proba(Zn)[:, 1], EPS, 1 - EPS)
            logs += np.outer(np.log(p), A[:, g]) + np.outer(np.log1p(-p), 1 - A[:, g])
        return softmax(logs, axis=1)

    return predict, {"groups": {n: [int(c) for c in m] for n, m in groups.items()}}


# ------------------------------ MILK10k contract wrapper ------------------------------

def run(config_path, repo_root="."):
    from src.common.classes import CLASSES
    from src.common.seed import GLOBAL_SEED, seed_everything
    from src.ens.common import (align_features, cv_scores, format_scores, load_config, oof_and_test,
                                trainval_and_test, write_predictions)

    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()
    folds = trainval["fold"].to_numpy()
    names = cfg["embeddings"] + cfg.get("tabular", [])
    X_tv, X_te = align_features(repo_root, names, tv_ids), align_features(repo_root, names, te_ids)

    tax = cfg["taxonomy"]
    if tax != "auto":
        unknown = {c for m in tax.values() for c in m} - set(CLASSES)
        assert not unknown, f"taxonomy names unknown classes: {unknown}"
        tax = {g: [CLASSES.index(c) for c in m] for g, m in tax.items()}

    def fit_predict(X_tr, y_tr, X_preds):
        predict, info = fit_attribute_model(X_tr, y_tr, len(CLASSES), tax, cfg.get("include_leaves", True),
                                            cfg.get("n_pca", 64), cfg.get("C", 0.01), cfg.get("seed", 42))
        info["groups"] = {g: [CLASSES[c] for c in m] for g, m in info["groups"].items()}
        return [predict(X) for X in X_preds], info

    oof, test_prob, infos = oof_and_test(fit_predict, X_tv, y, folds, X_te)
    scores = cv_scores(y, oof, folds)
    print(f"[{cfg['exp_id']}] {format_scores(scores)}")
    counts = np.bincount(y, minlength=len(CLASSES))
    rare = [c for c in range(len(CLASSES)) if counts[c] < cfg.get("rare_below", 50)]
    per_class = {CLASSES[c]: float(roc_auc_score(y == c, oof[:, c])) for c in range(len(CLASSES))}
    print("  per-class OOF AUC (rare marked *): " + "  ".join(
        f"{n}{'*' if CLASSES.index(n) in rare else ''}={v:.3f}" for n, v in per_class.items()))
    print("  groups (test refit): " + "; ".join(f"{g}={'+'.join(m)}" for g, m in infos[-1]["groups"].items()))
    notes = {
        "method": "group/attribute decomposition (DAP), one balanced LR detector per group on PCA features",
        "features": names, "taxonomy": cfg["taxonomy"] if cfg["taxonomy"] == "auto" else cfg["taxonomy"],
        "include_leaves": cfg.get("include_leaves", True), "n_pca": cfg.get("n_pca", 64), "C": cfg.get("C", 0.01),
        "groups_per_fold": [i["groups"] for i in infos[:-1]], "groups_test_refit": infos[-1]["groups"],
        "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()}, "per_class_auc": per_class,
    }
    write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, test_prob, notes)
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
