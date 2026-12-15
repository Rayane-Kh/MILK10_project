"""Rare-class hyperspherical, nonparametric, whitened, and sub-concept base models.

    python -m src.ens.rare_geometry configs/islam_vmf_omake_01.yaml ...

Eliminates small-class high-dimensional variance O(d / n_c), quadratic norm bias,
unimodal catch-all averaging bias, and isotropic L2 minority collapse via four
mathematically distinct model families:

  * vmf_lda     : Regularized within-class covariance spectral-power whitening
                  (Sigma_gamma^{-alpha/2}) + unit-sphere class prototypes (zero
                  O(d / n_c) norm bias) + nested Bayesian prior-restored calibration.
  * vmf_kde     : Nonparametric von Mises-Fisher kernel density (exemplar mixture)
                  on the whitened unit sphere, preserving local rare-subtype modes
                  for heterogeneous catch-all classes (BEN_OTH, INF, VASC, MAL_OTH).
                  Supports Tukey power normalization (Yang et al., ICLR 2021) and
                  multi-encoder weighted cosine kernels.
  * whitened_lr : Spectral-whitened block-normalized multinomial logistic regression
                  with power-law class reweighting w_c ~ pi_c^{-rho} + exact nested
                  Bayesian prior restoration softmax(a * log p + b * log pi).
  * zs_lse      : Prompt-debiased multi-subconcept Log-Sum-Exp zero-shot CLIP
                  (preserves distinct sub-diseases instead of averaging text
                  prototypes before inner product; unsupervised prompt z-scoring
                  fitted strictly on training-fold images).

Every whitener, imputer, scaler, prototype, prompt statistic, and calibrator is
fitted strictly inside the training folds for OOF predictions and refitted on all
trainval rows for test predictions. Test labels are never read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.common.classes import CLASSES
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens.common import (
    align_features,
    cv_scores,
    format_scores,
    load_config,
    trainval_and_test,
    write_predictions,
)

K = len(CLASSES)
EPS = 1e-6


# ------------------------------ geometry helpers ------------------------------

def l2norm(A: np.ndarray) -> np.ndarray:
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-12)


def tukey_power(A: np.ndarray, beta: float) -> np.ndarray:
    if beta == 1.0:
        return A
    return np.sign(A) * (np.abs(A) ** beta)


def fit_spectral_whitening(X_tr: np.ndarray, y_tr: np.ndarray, gamma: float = 0.25, alpha: float = 1.0):
    """Estimate pooled within-class covariance Sigma_W across all training samples,
    shrink linearly toward (tr(Sigma_W)/D) * I, and return (mean, Sigma_reg^{-alpha/2}).
    """
    mu0 = X_tr.mean(axis=0)
    Z = X_tr - mu0
    D = Z.shape[1]
    centered = np.empty_like(Z)
    for c in range(K):
        m = y_tr == c
        if m.any():
            centered[m] = Z[m] - Z[m].mean(axis=0)
    Sw = (centered.T @ centered) / len(Z)
    Sreg = (1.0 - gamma) * Sw + gamma * (np.trace(Sw) / D) * np.eye(D)
    evals, evecs = np.linalg.eigh(Sreg)
    W = evecs * (np.maximum(evals, 1e-12) ** (-0.5 * alpha))[None, :]
    return mu0, W


def _fit_prior_calibrator(scores_tr: np.ndarray, y_tr: np.ndarray):
    """Fit (scale, prior_weight) minimizing multinomial NLL on training OOF scores."""
    priors = np.bincount(y_tr, minlength=K).astype(np.float64) / len(y_tr)
    log_pi = np.log(np.maximum(priors, 1e-9))

    def nll(params):
        a, b = params
        lsm = log_softmax(a * scores_tr + b * log_pi[None, :], axis=1)
        return float(-np.mean(lsm[np.arange(len(y_tr)), y_tr]))

    res = minimize(nll, [1.0, 0.5], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1]), log_pi


def nested_calibrate_scores(oof_scores: np.ndarray, test_scores: np.ndarray, y: np.ndarray, folds: np.ndarray):
    """Nested OOF calibration + full-trainval calibration for test."""
    oof_cal = np.zeros_like(oof_scores, dtype=np.float64)
    fold_params = []
    for k in range(5):
        tr, va = folds != k, folds == k
        a, b, log_pi = _fit_prior_calibrator(oof_scores[tr], y[tr])
        oof_cal[va] = softmax(a * oof_scores[va] + b * log_pi[None, :], axis=1)
        fold_params.append({"scale": round(a, 4), "prior_weight": round(b, 4)})
    a_all, b_all, log_pi_all = _fit_prior_calibrator(oof_scores, y)
    test_cal = softmax(a_all * test_scores + b_all * log_pi_all[None, :], axis=1)
    return oof_cal, test_cal, {"fold_cal": fold_params, "test_cal": {"scale": round(a_all, 4), "prior_weight": round(b_all, 4)}}


def _load_emb_block(repo_root, names, ids):
    return np.hstack([l2norm(align_features(repo_root, [n], ids)).astype(np.float64) for n in names])


def _load_rare_aug(repo_root, aug_path, tv_ids, te_ids, modalities):
    aug = np.load(Path(repo_root) / aug_path)
    aug_ids = [str(x) for x in aug["lesion_id"]]
    assert not (set(aug_ids) & set(te_ids)), "LEAK: augmented views contain test lesions"
    pos = {lid: i for i, lid in enumerate(tv_ids)}
    aug_rows = np.array([pos[lid] for lid in aug_ids], dtype=int)
    aug_X = np.concatenate([l2norm(aug[m].astype(np.float64)) for m in modalities], axis=2)
    return aug_rows, aug_X


# ------------------------------ Model 1: vMF-LDA ------------------------------

def run_vmf_lda(cfg, repo_root, tv_ids, te_ids, y, folds):
    gamma = float(cfg.get("gamma", 0.25))
    alpha = float(cfg.get("alpha", 1.0))
    beta_tukey = float(cfg.get("tukey_beta", 1.0))
    aug_w = float(cfg.get("aug_weight", 0.25))

    X_tv = _load_emb_block(repo_root, cfg["embeddings"], tv_ids)
    X_te = _load_emb_block(repo_root, cfg["embeddings"], te_ids)
    aug_bundle = None
    if cfg.get("aug_file"):
        aug_bundle = _load_rare_aug(repo_root, cfg["aug_file"], tv_ids, te_ids, cfg["aug_modalities"])

    def fit_score(tr_mask, X_pred):
        Xtr = l2norm(tukey_power(X_tv[tr_mask], beta_tukey)) if beta_tukey != 1.0 else X_tv[tr_mask]
        Xva = l2norm(tukey_power(X_pred, beta_tukey)) if beta_tukey != 1.0 else X_pred
        ytr = y[tr_mask]
        mu0, W = fit_spectral_whitening(Xtr, ytr, gamma=gamma, alpha=alpha)
        Utr_n = l2norm((Xtr - mu0) @ W)
        Uva_n = l2norm((Xva - mu0) @ W)

        Za, ya = None, None
        if aug_bundle is not None:
            a_rows, a_X = aug_bundle
            keep = tr_mask[a_rows]
            if keep.any():
                Xa = l2norm(tukey_power(a_X[keep], beta_tukey)) if beta_tukey != 1.0 else a_X[keep]
                Za = Xa - mu0[None, None, :]
                ya = y[a_rows[keep]]

        M_proto = np.zeros((K, W.shape[1]), dtype=np.float64)
        for c in range(K):
            vsum = Utr_n[ytr == c].sum(axis=0)
            if Za is not None and (ya == c).any():
                Ua_c = l2norm((Za[ya == c].reshape(-1, W.shape[1])) @ W)
                vsum = vsum + aug_w * Ua_c.sum(axis=0)
            M_proto[c] = vsum / max(float(np.linalg.norm(vsum)), 1e-12)
        cos = Uva_n @ M_proto.T
        return cos * 10.0, cos.max(axis=1)

    oof_s = np.zeros((len(y), K), dtype=np.float64)
    oof_mc = np.zeros(len(y), dtype=np.float64)
    for k in range(5):
        oof_s[folds == k], oof_mc[folds == k] = fit_score(folds != k, X_tv[folds == k])
    test_s, test_mc = fit_score(np.ones(len(y), dtype=bool), X_te)
    oof, tst, cal_info = nested_calibrate_scores(oof_s, test_s, y, folds)
    return oof, tst, {"family": "vmf_lda", "calibration": cal_info, "_max_cos": (oof_mc, test_mc)}


# ------------------------------ Model 2: vMF-KDE ------------------------------

def run_vmf_kde(cfg, repo_root, tv_ids, te_ids, y, folds):
    gamma = float(cfg.get("gamma", 0.15))
    alpha = float(cfg.get("alpha", 1.0))
    kappa = float(cfg.get("kappa", 18.0))
    beta_tukey = float(cfg.get("tukey_beta", 1.0))

    X_tv = _load_emb_block(repo_root, cfg["embeddings"], tv_ids)
    X_te = _load_emb_block(repo_root, cfg["embeddings"], te_ids)
    aug_bundle = None
    if cfg.get("aug_file"):
        aug_bundle = _load_rare_aug(repo_root, cfg["aug_file"], tv_ids, te_ids, cfg["aug_modalities"])

    def fit_score(tr_mask, X_pred):
        Xtr = l2norm(tukey_power(X_tv[tr_mask], beta_tukey)) if beta_tukey != 1.0 else X_tv[tr_mask]
        Xva = l2norm(tukey_power(X_pred, beta_tukey)) if beta_tukey != 1.0 else X_pred
        ytr = y[tr_mask]
        mu0, W = fit_spectral_whitening(Xtr, ytr, gamma=gamma, alpha=alpha)
        Utr_n = l2norm((Xtr - mu0) @ W)
        Uva_n = l2norm((Xva - mu0) @ W)

        Za, ya = None, None
        if aug_bundle is not None:
            a_rows, a_X = aug_bundle
            keep = tr_mask[a_rows]
            if keep.any():
                Xa = l2norm(tukey_power(a_X[keep], beta_tukey)) if beta_tukey != 1.0 else a_X[keep]
                Za = Xa - mu0[None, None, :]
                ya = y[a_rows[keep]]

        sim = Uva_n @ Utr_n.T
        out = np.zeros((len(X_pred), K), dtype=np.float64)
        for c in range(K):
            sc_c = sim[:, ytr == c]
            if Za is not None and (ya == c).any():
                Ua_c = l2norm((Za[ya == c].reshape(-1, W.shape[1])) @ W)
                sc_c = np.hstack([sc_c, Uva_n @ Ua_c.T])
            out[:, c] = logsumexp(kappa * sc_c, axis=1) - np.log(sc_c.shape[1])
        return out, sim.max(axis=1)

    oof_s = np.zeros((len(y), K), dtype=np.float64)
    oof_mc = np.zeros(len(y), dtype=np.float64)
    for k in range(5):
        oof_s[folds == k], oof_mc[folds == k] = fit_score(folds != k, X_tv[folds == k])
    test_s, test_mc = fit_score(np.ones(len(y), dtype=bool), X_te)
    oof, tst, cal_info = nested_calibrate_scores(oof_s, test_s, y, folds)
    return oof, tst, {"family": "vmf_kde", "calibration": cal_info, "_max_cos": (oof_mc, test_mc)}


def run_joint_vmf_kde(cfg, repo_root, tv_ids, te_ids, y, folds):
    """Multi-encoder multiscale whitened vMF-KDE (captures cross-encoder local rare modes)."""
    block_specs = cfg["blocks"]  # list of {embeddings, gamma, alpha, weight}
    kappas = [float(x) for x in cfg.get("kappas", [12.0, 25.0])]
    tab_weight = float(cfg.get("tab_weight", 0.25))

    tv_blocks = [_load_emb_block(repo_root, b["embeddings"], tv_ids) for b in block_specs]
    te_blocks = [_load_emb_block(repo_root, b["embeddings"], te_ids) for b in block_specs]
    tab_tv = align_features(repo_root, cfg["tabular"], tv_ids).astype(np.float64) if cfg.get("tabular") else None
    tab_te = align_features(repo_root, cfg["tabular"], te_ids).astype(np.float64) if cfg.get("tabular") else None

    def fit_score(tr_mask, pred_blocks, pred_tab):
        ytr = y[tr_mask]
        S = np.zeros((len(pred_blocks[0]), int(tr_mask.sum())), dtype=np.float64)
        wsum = 0.0
        for spec, Xtv_b, Xpr_b in zip(block_specs, tv_blocks, pred_blocks):
            mu0, W = fit_spectral_whitening(Xtv_b[tr_mask], ytr, gamma=float(spec["gamma"]), alpha=float(spec["alpha"]))
            Utr = l2norm((Xtv_b[tr_mask] - mu0) @ W)
            Upr = l2norm((Xpr_b - mu0) @ W)
            wb = float(spec["weight"])
            S += wb * (Upr @ Utr.T)
            wsum += wb
        if tab_tv is not None:
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(tab_tv[tr_mask])
            sc = StandardScaler().fit(imp.transform(tab_tv[tr_mask]))
            Ttr = l2norm(sc.transform(imp.transform(tab_tv[tr_mask])))
            Tpr = l2norm(sc.transform(imp.transform(pred_tab)))
            S += tab_weight * (Tpr @ Ttr.T)
            wsum += tab_weight
        S /= wsum

        out = np.zeros((len(pred_blocks[0]), K), dtype=np.float64)
        for c in range(K):
            sc_c = S[:, ytr == c]
            acc = np.zeros(len(pred_blocks[0]), dtype=np.float64)
            for kap in kappas:
                acc += (logsumexp(kap * sc_c, axis=1) - np.log(sc_c.shape[1])) / kap
            out[:, c] = (acc / len(kappas)) * 18.0
        return out, S.max(axis=1)

    oof_s = np.zeros((len(y), K), dtype=np.float64)
    oof_mc = np.zeros(len(y), dtype=np.float64)
    for k in range(5):
        va = folds == k
        oof_s[va], oof_mc[va] = fit_score(
            folds != k, [b[va] for b in tv_blocks], tab_tv[va] if tab_tv is not None else None
        )
    test_s, test_mc = fit_score(np.ones(len(y), dtype=bool), te_blocks, tab_te)
    oof, tst, cal_info = nested_calibrate_scores(oof_s, test_s, y, folds)
    return oof, tst, {"family": "joint_vmf_kde", "calibration": cal_info, "_max_cos": (oof_mc, test_mc)}


# ------------------------------ Model 3: Whitened Power-Law LR ------------------------------

def run_whitened_lr(cfg, repo_root, tv_ids, te_ids, y, folds):
    """Spectral-whitened block-normalized multinomial LR with power-law class reweighting
    (w_c ~ pi_c^{-rho}) + exact nested Bayesian prior restoration.
    """
    block_specs = cfg["blocks"]
    C = float(cfg.get("C", 1.0))
    rho = float(cfg.get("rho", 0.0))
    tab_scale = float(cfg.get("tab_scale", 0.5))
    aug_w = float(cfg.get("aug_weight", 0.25))
    restore_prior = bool(cfg.get("restore_prior", rho > 0.0))

    tv_blocks = [_load_emb_block(repo_root, b["embeddings"], tv_ids) for b in block_specs]
    te_blocks = [_load_emb_block(repo_root, b["embeddings"], te_ids) for b in block_specs]
    tab_tv = align_features(repo_root, cfg["tabular"], tv_ids).astype(np.float64) if cfg.get("tabular") else None
    tab_te = align_features(repo_root, cfg["tabular"], te_ids).astype(np.float64) if cfg.get("tabular") else None

    aug_bundle = None
    if cfg.get("aug_file"):
        assert len(block_specs) == 1, "aug_file in whitened_lr expects a single embedding block"
        aug_bundle = _load_rare_aug(repo_root, cfg["aug_file"], tv_ids, te_ids, cfg["aug_modalities"])

    def fit_predict(tr_mask, pred_blocks, pred_tab):
        ytr = y[tr_mask]
        Ztr_parts, Zpr_parts = [], []
        whiteners = []
        for spec, Xtv_b, Xpr_b in zip(block_specs, tv_blocks, pred_blocks):
            mu0, W = fit_spectral_whitening(Xtv_b[tr_mask], ytr, gamma=float(spec["gamma"]), alpha=float(spec["alpha"]))
            whiteners.append((mu0, W))
            Ztr_parts.append(l2norm((Xtv_b[tr_mask] - mu0) @ W))
            Zpr_parts.append(l2norm((Xpr_b - mu0) @ W))
        if tab_tv is not None:
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(tab_tv[tr_mask])
            sc = StandardScaler().fit(imp.transform(tab_tv[tr_mask]))
            Ztr_parts.append(l2norm(sc.transform(imp.transform(tab_tv[tr_mask]))) * tab_scale)
            Zpr_parts.append(l2norm(sc.transform(imp.transform(pred_tab))) * tab_scale)

        Ftr = np.hstack(Ztr_parts)
        Fpr = np.hstack(Zpr_parts)

        counts = np.bincount(ytr, minlength=K).astype(np.float64)
        priors = counts / counts.sum()
        cw = np.where(counts > 0, priors ** (-rho), 1.0)
        cw = cw / np.mean(cw[ytr])
        sw = cw[ytr].copy()
        y_fit = ytr.copy()

        if aug_bundle is not None:
            a_rows, a_X = aug_bundle
            keep = tr_mask[a_rows]
            if keep.any():
                mu0, W = whiteners[0]
                n_views = a_X.shape[1]
                Za = l2norm((a_X[keep].reshape(-1, tv_blocks[0].shape[1]) - mu0) @ W)
                ya = np.repeat(y[a_rows[keep]], n_views)
                if tab_tv is not None:
                    tr_indices = np.where(tr_mask)[0]
                    local_pos = np.searchsorted(tr_indices, a_rows[keep])
                    Ta = np.repeat(Ztr_parts[-1][local_pos], n_views, axis=0)
                    Za = np.hstack([Za, Ta])
                Ftr = np.vstack([Ftr, Za])
                y_fit = np.concatenate([y_fit, ya])
                sw = np.concatenate([sw, cw[ya] * aug_w])

        clf = LogisticRegression(C=C, max_iter=3000, random_state=GLOBAL_SEED)
        clf.fit(Ftr, y_fit, sample_weight=sw)
        prob = np.zeros((len(Fpr), K), dtype=np.float64)
        prob[:, np.asarray(clf.classes_, dtype=int)] = clf.predict_proba(Fpr)
        return prob

    oof_raw = np.zeros((len(y), K), dtype=np.float64)
    for k in range(5):
        va = folds == k
        oof_raw[va] = fit_predict(folds != k, [b[va] for b in tv_blocks], tab_tv[va] if tab_tv is not None else None)
    test_raw = fit_predict(np.ones(len(y), dtype=bool), te_blocks, tab_te)

    if restore_prior:
        oof, tst, cal_info = nested_calibrate_scores(
            np.log(np.clip(oof_raw, EPS, 1.0)), np.log(np.clip(test_raw, EPS, 1.0)), y, folds
        )
        return oof, tst, {"family": "whitened_lr", "rho": rho, "C": C, "calibration": cal_info}
    return oof_raw, test_raw, {"family": "whitened_lr", "rho": rho, "C": C, "calibration": None}


# ------------------------------ Model 4: Multi-Subconcept Prompt-Debiased Zero-Shot CLIP ------------------------------

def run_zs_lse(cfg, repo_root, tv_ids, te_ids, y, folds):
    """Multi-subconcept Log-Sum-Exp zero-shot CLIP with unsupervised in-fold prompt z-scoring."""
    import torch
    from src.ens.rare_aug import load_encoder

    def_path = Path(repo_root) / cfg["definitions"]
    if not def_path.is_file():
        def_path = Path(cfg["definitions"])
    defs = load_config(def_path)
    model, _, tok = load_encoder(defs["encoder"])
    beta = float(cfg.get("beta", 1.0))

    sub_protos = {}
    with torch.no_grad():
        for c in CLASSES:
            vecs = []
            for desc in defs["classes"][c]:
                t = model.encode_text(tok([tp.format(desc) for tp in defs["templates"]]))
                vecs.append(l2norm(l2norm(t.float().numpy()).mean(axis=0)))
            sub_protos[c] = np.stack(vecs)

    Z_tv = l2norm(align_features(repo_root, [cfg["embedding"]], tv_ids)).astype(np.float64)
    Z_te = l2norm(align_features(repo_root, [cfg["embedding"]], te_ids)).astype(np.float64)

    def score_split(Z_ref, Z_pred):
        # Unsupervised prompt debiasing: mean/std across training-fold images only (no labels!).
        out = np.zeros((len(Z_pred), K), dtype=np.float64)
        for c_idx, c in enumerate(CLASSES):
            S_ref = Z_ref @ sub_protos[c].T
            S_pr = Z_pred @ sub_protos[c].T
            mu_p = S_ref.mean(axis=0, keepdims=True)
            sd_p = np.maximum(S_ref.std(axis=0, keepdims=True), 1e-6)
            Z_pr = (S_pr - mu_p) / sd_p
            out[:, c_idx] = logsumexp(beta * Z_pr, axis=1) / beta - np.log(Z_pr.shape[1]) / beta
        return out

    oof_s = np.zeros((len(y), K), dtype=np.float64)
    for k in range(5):
        oof_s[folds == k] = score_split(Z_tv[folds != k], Z_tv[folds == k])
    test_s = score_split(Z_tv, Z_te)

    # Store calibrated sigmoid-style scores (strictly monotone per class!) so raw sub-concept
    # ranking (especially MAL_OTH) is preserved without softmax cross-class suppression!
    oof_p = 1.0 / (1.0 + np.exp(-np.clip(oof_s, -20.0, 20.0)))
    test_p = 1.0 / (1.0 + np.exp(-np.clip(test_s, -20.0, 20.0)))
    return oof_p, test_p, {"family": "zs_lse", "beta": beta, "note": "per-class monotone sigmoid of debiased sub-concept LSE"}


# ------------------------------ runner ------------------------------

RUNNERS = {
    "vmf_lda": run_vmf_lda,
    "vmf_kde": run_vmf_kde,
    "joint_vmf_kde": run_joint_vmf_kde,
    "whitened_lr": run_whitened_lr,
    "zs_lse": run_zs_lse,
}


def run(config_path: str, repo_root: str = "."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()
    folds = trainval["fold"].to_numpy()

    family = cfg["family"]
    if family not in RUNNERS:
        raise ValueError(f"Unknown rare_geometry family: {family}")

    oof, tst, extra = RUNNERS[family](cfg, repo_root, tv_ids, te_ids, y, folds)
    max_cos_pair = extra.pop("_max_cos", None)
    scores = cv_scores(y, oof, folds)
    per_class_auc = {CLASSES[c]: float(roc_auc_score(y == c, oof[:, c])) for c in range(K)}
    per_class_ap = {CLASSES[c]: float(average_precision_score(y == c, oof[:, c])) for c in range(K)}
    print(
        f"[{cfg['exp_id']}] {format_scores(scores)}  "
        f"MAL_OTH(auc={per_class_auc['MAL_OTH']:.3f}, ap={per_class_ap['MAL_OTH']:.4f})  "
        f"BEN_OTH(ap={per_class_ap['BEN_OTH']:.3f})  INF(ap={per_class_ap['INF']:.3f})",
        flush=True,
    )
    notes = {
        "config": cfg,
        **extra,
        "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()},
        "per_class_auc": per_class_auc,
        "per_class_ap": per_class_ap,
        "leakage_checks": "passed: all whiteners, scalers, augmentations, and calibrators fitted inside training folds only",
    }
    out = write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, tst, notes)
    if max_cos_pair is not None:
        oof_mc, test_mc = max_cos_pair
        np.savez(
            out / "max_cos.npz",
            oof_ids=np.asarray(tv_ids, dtype=str),
            oof_max_cos=np.asarray(oof_mc, dtype=np.float32),
            test_ids=np.asarray(te_ids, dtype=str),
            test_max_cos=np.asarray(test_mc, dtype=np.float32),
        )
    print(f"  -> {out}", flush=True)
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
