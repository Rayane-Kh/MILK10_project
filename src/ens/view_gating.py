"""Per-lesion confidence, OOD, and MONET-artifact convex gated view fusion (Idea 1).

    python -m src.ens.view_gating configs/islam_gated_kde_joint_01.yaml ...

Combines paired clinical (`clin_model`) and dermoscopic (`derm_model`) view-specific
experts via a strictly convex per-lesion log-opinion gate:

    g_{i, c} = sigmoid(b_c + w^T z_i)  in (0, 1),
    logits_{i, c} = s * (g_{i, c} * L_clin_{i, c} + (1 - g_{i, c}) * L_derm_{i, c}) + beta_c,

where z_i contains per-lesion view-quality features (zero labels):
  - predictive entropy difference: H(P_derm) - H(P_clin)
  - max-confidence difference: max(P_clin) - max(P_derm)
  - optional hyperspherical OOD proximity difference: max_cos_clin - max_cos_derm
  - MONET artifact differences (derm - clin) for hair, gel/water/fluid, pen ink, ulceration.

Because g_{i,c} + (1 - g_{i,c}) == 1 identically for every lesion and class, total logit
scale is preserved without per-sample temperature distortion. Every imputer, scaler,
and gate parameter is fitted strictly inside training folds for OOF predictions and
refitted on all trainval rows for test predictions. Test labels are never read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common.classes import CLASSES
from src.common.seed import GLOBAL_SEED, seed_everything
from src.ens import stack as st
from src.ens.common import (
    align_features,
    cv_scores,
    format_scores,
    load_config,
    read_predictions,
    trainval_and_test,
    write_predictions,
)

K = len(CLASSES)
EPS = 1e-6
REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
MONET_ARTIFACTS = (
    "hair",
    "gel_water_drop_fluid",
    "skin_markings_pen_ink",
    "ulceration_crust",
)


def predictive_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), EPS, 1.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), EPS)
    return -np.sum(p * np.log(p), axis=1)


def centered_log_prob(prob: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(np.asarray(prob, dtype=np.float64), EPS, 1.0))
    return lp - lp.mean(axis=1, keepdims=True)


def load_max_cos(repo_root: str | Path, exp_id: str, tv_ids: list[str], te_ids: list[str]):
    """Load aligned (oof_max_cos, test_max_cos) from predictions/<exp_id>/max_cos.npz."""
    path = Path(repo_root) / "predictions" / exp_id / "max_cos.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    oof_idx = pd.Index(pd.Series(data["oof_ids"]).astype(str))
    te_idx = pd.Index(pd.Series(data["test_ids"]).astype(str))
    assert set(oof_idx) == set(tv_ids), f"{exp_id}/max_cos.npz: OOF lesion_id mismatch"
    assert set(te_idx) == set(te_ids), f"{exp_id}/max_cos.npz: test lesion_id mismatch"
    oof_mc = data["oof_max_cos"].astype(np.float64)[oof_idx.get_indexer(tv_ids)]
    te_mc = data["test_max_cos"].astype(np.float64)[te_idx.get_indexer(te_ids)]
    return oof_mc, te_mc


def _load_tab_columns(repo_root: str | Path, tab_name: str) -> list[str]:
    for base in (Path(repo_root), REPO_ROOT_DEFAULT):
        col_path = base / "features" / f"{tab_name}.columns.json"
        if col_path.is_file():
            return json.loads(col_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Could not locate features/{tab_name}.columns.json")


def build_gate_features(
    repo_root: str | Path,
    p_clin: np.ndarray,
    p_derm: np.ndarray,
    ids: list[str],
    mc_clin: np.ndarray | None = None,
    mc_derm: np.ndarray | None = None,
    tab_name: str | None = "tab_all",
    artifacts: tuple[str, ...] = MONET_ARTIFACTS,
) -> tuple[np.ndarray, list[str]]:
    """Construct unlabeled per-lesion view-quality features (clin vs derm)."""
    feats: list[np.ndarray] = [
        predictive_entropy(p_derm) - predictive_entropy(p_clin),
        np.max(p_clin, axis=1) - np.max(p_derm, axis=1),
    ]
    names: list[str] = ["ent_derm_minus_clin", "maxp_clin_minus_derm"]

    if mc_clin is not None and mc_derm is not None:
        feats.append(np.asarray(mc_clin, dtype=np.float64) - np.asarray(mc_derm, dtype=np.float64))
        names.append("maxcos_clin_minus_derm")

    if tab_name and artifacts:
        cols = _load_tab_columns(repo_root, tab_name)
        X_tab = align_features(repo_root, [tab_name], ids).astype(np.float64)
        for art in artifacts:
            ci = cols.index(f"clin_monet_{art}")
            di = cols.index(f"derm_monet_{art}")
            feats.append(X_tab[:, di] - X_tab[:, ci])
            names.append(f"monet_diff_{art}")

    return np.column_stack(feats), names


def _fit_impute_scale(Z_tr: np.ndarray, Z_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute and z-score strictly using training rows."""
    med = np.nanmedian(Z_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Atr = np.where(np.isfinite(Z_tr), Z_tr, med[None, :])
    Aev = np.where(np.isfinite(Z_eval), Z_eval, med[None, :])
    mu = Atr.mean(axis=0)
    sd = np.maximum(Atr.std(axis=0), 1e-6)
    return (Atr - mu) / sd, (Aev - mu) / sd


def fit_convex_gated_fusion(
    L_clin_tr: np.ndarray,
    L_derm_tr: np.ndarray,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    lam_w: float = 10.0,
    lam_b: float = 20.0,
    class_bias: bool = True,
):
    """Fit convex per-lesion gated log-opinion pool on training rows."""
    Nt, n_classes = L_clin_tr.shape
    D = Z_tr.shape[1]
    nb = n_classes if class_bias else 1
    Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]

    def unpack(th):
        return (
            th[0],
            th[1 : 1 + n_classes],
            th[1 + n_classes : 1 + n_classes + nb],
            th[1 + n_classes + nb :],
        )

    def obj_grad(th):
        s, beta, bg, w = unpack(th)
        eta_g = (bg[None, :] if class_bias else bg[0]) + (Z_tr @ w)[:, None]
        g = expit(np.clip(eta_g, -15.0, 15.0))
        L_mix = g * L_clin_tr + (1.0 - g) * L_derm_tr
        logits = s * L_mix + beta[None, :]
        lsm = log_softmax(logits, axis=1)
        probs = np.exp(lsm)
        nll = -np.mean(lsm[np.arange(Nt), y_tr])
        reg = 0.5 * (lam_w / Nt) * np.sum(w ** 2)
        if class_bias:
            bg_c = bg - bg.mean()
            reg += 0.5 * (lam_b / Nt) * np.sum(bg_c ** 2)
        diff = (probs - Y_oh) / Nt
        gs = float(np.sum(diff * L_mix))
        gbeta = diff.sum(axis=0)
        d_eta = diff * s * (L_clin_tr - L_derm_tr) * g * (1.0 - g)
        if class_bias:
            gbg = d_eta.sum(axis=0) + (lam_b / Nt) * (bg - bg.mean())
        else:
            gbg = np.array([d_eta.sum()], dtype=np.float64)
        gw = Z_tr.T @ d_eta.sum(axis=1) + (lam_w / Nt) * w
        return float(nll + reg), np.concatenate([[gs], gbeta, gbg, gw])

    th0 = np.zeros(1 + n_classes + nb + D, dtype=np.float64)
    th0[0] = 1.0
    bounds = [(0.05, 10.0)] + [(None, None)] * (n_classes + nb + D)
    res = minimize(obj_grad, th0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    return unpack(res.x)


def predict_convex_gated_fusion(
    L_clin: np.ndarray,
    L_derm: np.ndarray,
    Z: np.ndarray,
    params,
    class_bias: bool = True,
) -> np.ndarray:
    s, beta, bg, w = params
    eta_g = (bg[None, :] if class_bias else bg[0]) + (Z @ w)[:, None]
    g = expit(np.clip(eta_g, -15.0, 15.0))
    return softmax(s * (g * L_clin + (1.0 - g) * L_derm) + beta[None, :], axis=1)


def run(config_path: str, repo_root: str = "."):
    cfg = load_config(config_path)
    seed_everything(cfg.get("seed", GLOBAL_SEED))
    trainval, y, test = trainval_and_test(repo_root)
    tv_ids, te_ids = trainval["lesion_id"].tolist(), test["lesion_id"].tolist()
    folds = trainval["fold"].to_numpy()

    clin_id = cfg["clin_model"]
    derm_id = cfg["derm_model"]
    (p_clin_oof, p_derm_oof), (p_clin_te, p_derm_te) = st.load_base_models(
        repo_root, [clin_id, derm_id], tv_ids, te_ids
    )

    mc_clin_oof = mc_clin_te = mc_derm_oof = mc_derm_te = None
    if cfg.get("use_ood", True):
        c_mc = load_max_cos(repo_root, clin_id, tv_ids, te_ids)
        d_mc = load_max_cos(repo_root, derm_id, tv_ids, te_ids)
        if c_mc is not None and d_mc is not None:
            mc_clin_oof, mc_clin_te = c_mc
            mc_derm_oof, mc_derm_te = d_mc

    tab_name = cfg.get("tabular", "tab_all")
    artifacts = tuple(cfg.get("artifacts", MONET_ARTIFACTS))
    Z_oof, feat_names = build_gate_features(
        repo_root, p_clin_oof, p_derm_oof, tv_ids, mc_clin_oof, mc_derm_oof, tab_name, artifacts
    )
    Z_te, _ = build_gate_features(
        repo_root, p_clin_te, p_derm_te, te_ids, mc_clin_te, mc_derm_te, tab_name, artifacts
    )

    Lc_oof, Ld_oof = centered_log_prob(p_clin_oof), centered_log_prob(p_derm_oof)
    Lc_te, Ld_te = centered_log_prob(p_clin_te), centered_log_prob(p_derm_te)

    lam_w = float(cfg.get("lam_w", 10.0))
    lam_b = float(cfg.get("lam_b", 20.0))
    class_bias = bool(cfg.get("class_bias", True))

    oof = np.zeros((len(y), K), dtype=np.float64)
    fold_ws = []
    for k in range(5):
        tr, va = folds != k, folds == k
        assert not (set(trainval.lesion_id[tr]) & set(trainval.lesion_id[va]))
        Z_tr_s, Z_va_s = _fit_impute_scale(Z_oof[tr], Z_oof[va])
        pars = fit_convex_gated_fusion(
            Lc_oof[tr], Ld_oof[tr], Z_tr_s, y[tr], lam_w=lam_w, lam_b=lam_b, class_bias=class_bias
        )
        oof[va] = predict_convex_gated_fusion(Lc_oof[va], Ld_oof[va], Z_va_s, pars, class_bias=class_bias)
        fold_ws.append(pars[3])

    Z_all_s, Z_te_s = _fit_impute_scale(Z_oof, Z_te)
    pars_all = fit_convex_gated_fusion(
        Lc_oof, Ld_oof, Z_all_s, y, lam_w=lam_w, lam_b=lam_b, class_bias=class_bias
    )
    tst = predict_convex_gated_fusion(Lc_te, Ld_te, Z_te_s, pars_all, class_bias=class_bias)

    scores = cv_scores(y, oof, folds)
    nll_val = st.nll(y, oof)
    per_class_auc = {CLASSES[c]: float(roc_auc_score(y == c, oof[:, c])) for c in range(K)}
    per_class_ap = {CLASSES[c]: float(average_precision_score(y == c, oof[:, c])) for c in range(K)}
    mean_w = dict(zip(feat_names, np.round(np.mean(fold_ws, axis=0), 4).tolist()))
    print(
        f"[{cfg['exp_id']}] {format_scores(scores)}  nll={nll_val:.4f}  w={mean_w}",
        flush=True,
    )

    notes = {
        "config": cfg,
        "family": "convex_gated_view_fusion",
        "gate_features": feat_names,
        "mean_fold_gate_weights": mean_w,
        "test_gate_weights": dict(zip(feat_names, np.round(pars_all[3], 4).tolist())),
        "test_class_gate_bias": dict(zip(CLASSES, np.round(pars_all[2], 4).tolist())) if class_bias else float(pars_all[2][0]),
        "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()},
        "nll_oof": nll_val,
        "per_class_auc": per_class_auc,
        "per_class_ap": per_class_ap,
        "leakage_checks": "passed: all imputers, scalers, and gate weights fitted inside training folds only",
    }
    out = write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, tst, notes)
    written_oof = read_predictions(repo_root, cfg["exp_id"], "oof")
    written_test = read_predictions(repo_root, cfg["exp_id"], "test")
    assert not (set(written_oof.lesion_id) & set(written_test.lesion_id)), "LEAK in written files"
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
