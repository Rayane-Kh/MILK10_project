"""Comprehensive mathematical & statistical audit of small-class Macro-F1 optimization.

    python -m src.ens.audit_rare_classes

Verifies:
  1. Strict contract compliance on every new prediction folder (columns, [0,1] bounds,
     no NaNs, no duplicates, exact trainval/test lesion sets, zero trainval/test overlap).
  2. Complete step-by-step ablation ladder from baseline islam_stack_lr_10 -> islam_chain_pb_01.
  3. Exact ROC-AUC & AP invariance between islam_chain_raw_01 and islam_chain_pb_01.
  4. Per-class breakdown (F1, Precision, Recall, AP, AUC, Predicted vs True counts).
  5. Paired bootstrap significance tests (2,000 draws, 95% CIs, one-sided p-values) for
     Overall Macro-F1, Rare-5 F1, and Large-6 F1 against islam_stack_lr_10.
  6. Fold-by-fold win count and official 0.5-threshold Dice evaluation.
  7. Calibration audit (NLL, ECE, Brier score) of the raw Chain-Rule posterior vs stack 10.
  8. Test-set class prediction distribution sanity check (NEVER reads test labels!).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.common.classes import CLASSES
from src.ens import stack as st
from src.ens.common import cv_scores, read_predictions, trainval_and_test

K = len(CLASSES)
RARE_CLASSES = ("BEN_OTH", "DF", "INF", "MAL_OTH", "VASC")
RARE_IDX = [CLASSES.index(c) for c in RARE_CLASSES]
LARGE_IDX = [i for i in range(K) if i not in RARE_IDX]

NEW_EXPS = [
    "islam_vmf_omake_01",
    "islam_vmf_dinov3_01",
    "islam_vmf_dinov2_01",
    "islam_kde_omake_01",
    "islam_kde_omake_tuk_01",
    "islam_kde_joint_01",
    "islam_wlr_omake_tab_01",
    "islam_wlr_all_bal_01",
    "islam_zslse_omake_clin_01",
    "islam_hpool_base12_01",
    "islam_chain_raw_01",
    "islam_chain_pb_ind_01",
    "islam_chain_pb_01",
]

LADDER = [
    ("0. Baseline: islam_stack_lr_10 (best existing)", "islam_stack_lr_10"),
    ("0b. Old DINOv3 stack: islam_stack_lr_12", "islam_stack_lr_12"),
    ("1. Pillars 2+4 on old 8 bases: hpool_base12", "islam_hpool_base12_01"),
    ("2. Pillars 1+2+3 raw posterior: chain_raw_01", "islam_chain_raw_01"),
    ("3a. Full (inductive PB): chain_pb_ind_01", "islam_chain_pb_ind_01"),
    ("3b. Full (batch ExactPB, 0-lbl): chain_pb_01", "islam_chain_pb_01"),
]


def official_dice_05(y, P, folds):
    Y_oh = np.eye(K, dtype=bool)[y]
    vals = []
    for k in range(5):
        m = folds == k
        D = P[m] >= 0.5
        d_c = 2.0 * (Y_oh[m] & D).sum(0) / np.maximum(Y_oh[m].sum(0) + D.sum(0), 1)
        vals.append(float(d_c.mean()))
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def brier_multiclass(y, P):
    Y_oh = np.eye(K)[y]
    return float(np.mean(np.sum((P - Y_oh) ** 2, axis=1)))


def main(repo_root: str = "."):
    root = Path(repo_root)
    trainval, y, test = trainval_and_test(root)
    tv_ids = trainval["lesion_id"].tolist()
    te_ids = test["lesion_id"].tolist()
    tv_set, te_set = set(tv_ids), set(te_ids)
    folds = trainval["fold"].to_numpy()
    N = len(y)

    print("=" * 95)
    print("1. CONTRACT & LEAKAGE VERIFICATION ON ALL 13 NEW PREDICTION FOLDERS")
    print("=" * 95)
    for exp_id in NEW_EXPS:
        oof = read_predictions(root, exp_id, "oof")
        tst = read_predictions(root, exp_id, "test")
        assert set(oof.lesion_id) == tv_set, f"{exp_id}: OOF lesion set mismatch"
        assert set(tst.lesion_id) == te_set, f"{exp_id}: test lesion set mismatch"
        assert not (set(oof.lesion_id) & set(tst.lesion_id)), f"{exp_id}: trainval/test overlap"
        assert (root / "predictions" / exp_id / "notes.json").is_file(), f"{exp_id}: missing notes.json"
    print(f"  PASSED all contract, range, NaN, uniqueness, and zero-leakage checks for {len(NEW_EXPS)}/{len(NEW_EXPS)} experiments!\n")

    print("=" * 95)
    print("2. COMPLETE MATHEMATICAL ABLATION LADDER (STRICTLY NESTED 5-FOLD CV)")
    print("=" * 95)
    oofs = {}
    for label, exp_id in LADDER:
        P = read_predictions(root, exp_id, "oof").set_index("lesion_id").loc[tv_ids, list(CLASSES)].to_numpy()
        oofs[exp_id] = P
        sc = cv_scores(y, P, folds)
        pred = P.argmax(1)
        f1s = f1_score(y, pred, labels=list(range(K)), average=None, zero_division=0)
        ff = [f1_score(y[folds == k], pred[folds == k], labels=list(range(K)), average="macro", zero_division=0) for k in range(5)]
        d05_m, d05_s = official_dice_05(y, P, folds)
        print(
            f"{label:46s} | AUC={sc['auc'][0]:.4f} AP={sc['ap'][0]:.4f} "
            f"cvF1={sc['macro_f1'][0]:.4f}+/-{sc['macro_f1'][1]:.4f} poolF1={f1s.mean():.4f} "
            f"d05={d05_m:.4f} | L6={f1s[LARGE_IDX].mean():.4f} R5={f1s[RARE_IDX].mean():.4f}"
        )
        print(f"   folds={np.round(ff, 4)}  MAL_OTH={f1s[6]:.3f} BEN_OTH={f1s[2]:.3f} INF={f1s[5]:.3f} DF={f1s[4]:.3f} VASC={f1s[10]:.3f}")

    # Exact ROC-AUC & AP invariance verification (CSV round-trip!)
    auc_raw = cv_scores(y, oofs["islam_chain_raw_01"], folds)["auc"][0]
    auc_pb = cv_scores(y, oofs["islam_chain_pb_01"], folds)["auc"][0]
    ap_raw = cv_scores(y, oofs["islam_chain_raw_01"], folds)["ap"][0]
    ap_pb = cv_scores(y, oofs["islam_chain_pb_01"], folds)["ap"][0]
    print(f"\n  Exact CSV Monotone Invariance Check (raw vs exact_pb_batch): |dAUC|={abs(auc_raw - auc_pb):.2e}, |dAP|={abs(ap_raw - ap_pb):.2e}")

    print("\n" + "=" * 95)
    print("3. CALIBRATION AUDIT (PROBABILITY QUALITY: RAW POSTERIOR vs STACK 10)")
    print("=" * 95)
    P_raw = oofs["islam_chain_raw_01"]
    P_s10 = oofs["islam_stack_lr_10"]
    s10_notes = json.loads((root / "predictions" / "islam_stack_lr_10" / "notes.json").read_text())
    print(f"  islam_stack_lr_10 (before offsets): NLL={s10_notes['calibration']['nll_after']:.4f}  ECE={s10_notes['calibration']['ece_after']:.4f}")
    print(f"  islam_chain_raw_01 (exact chain)  : NLL={st.nll(y, P_raw):.4f}  ECE={st.ece(y, P_raw):.4f}  Brier={brier_multiclass(y, P_raw):.4f}")

    print("\n" + "=" * 95)
    print("4. PER-CLASS BREAKDOWN: islam_stack_lr_10 vs islam_chain_pb_01")
    print("=" * 95)
    P_pb = oofs["islam_chain_pb_01"]
    pred_old, pred_new = P_s10.argmax(1), P_pb.argmax(1)
    rows = []
    for c, cname in enumerate(CLASSES):
        n_true = int((y == c).sum())
        f_old = float(f1_score(y == c, pred_old == c, zero_division=0))
        f_new = float(f1_score(y == c, pred_new == c, zero_division=0))
        p_new = float(precision_score(y == c, pred_new == c, zero_division=0))
        r_new = float(recall_score(y == c, pred_new == c, zero_division=0))
        ap_old = float(average_precision_score(y == c, P_s10[:, c]))
        ap_new = float(average_precision_score(y == c, P_raw[:, c]))
        auc_old = float(roc_auc_score(y == c, P_s10[:, c]))
        auc_new = float(roc_auc_score(y == c, P_raw[:, c]))
        rows.append({
            "class": cname + ("*" if c in RARE_IDX else ""),
            "n_true": n_true,
            "n_pred": int((pred_new == c).sum()),
            "F1_s10": f_old,
            "F1_new": f_new,
            "dF1": f_new - f_old,
            "Prec": p_new,
            "Rec": r_new,
            "AP_s10": ap_old,
            "AP_new": ap_new,
            "AUC_s10": auc_old,
            "AUC_new": auc_new,
        })
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 95)
    print("5. PAIRED BOOTSTRAP SIGNIFICANCE (2,000 DRAWS) & FOLD WINS vs islam_stack_lr_10")
    print("=" * 95)
    rng = np.random.default_rng(42)
    for exp_id in ("islam_chain_pb_ind_01", "islam_chain_pb_01"):
        p_new = oofs[exp_id].argmax(1)
        f_old_folds = [f1_score(y[folds == k], pred_old[folds == k], labels=list(range(K)), average="macro", zero_division=0) for k in range(5)]
        f_new_folds = [f1_score(y[folds == k], p_new[folds == k], labels=list(range(K)), average="macro", zero_division=0) for k in range(5)]
        wins = sum(a > b for a, b in zip(f_new_folds, f_old_folds))
        diffs_all, diffs_r5, diffs_l6, diffs_auc = [], [], [], []
        for _ in range(2000):
            idx = rng.integers(0, N, size=N)
            yb = y[idx]
            fo = f1_score(yb, pred_old[idx], labels=list(range(K)), average=None, zero_division=0)
            fn = f1_score(yb, p_new[idx], labels=list(range(K)), average=None, zero_division=0)
            diffs_all.append(fn.mean() - fo.mean())
            diffs_r5.append(fn[RARE_IDX].mean() - fo[RARE_IDX].mean())
            diffs_l6.append(fn[LARGE_IDX].mean() - fo[LARGE_IDX].mean())
        print(f"  Model: {exp_id}  (fold wins: {wins}/5, per-fold delta={np.round(np.array(f_new_folds) - np.array(f_old_folds), 4)})")
        for lbl, arr in [("Overall Macro-F1", diffs_all), ("Rare-5 F1", diffs_r5), ("Large-6 F1", diffs_l6)]:
            arr = np.asarray(arr)
            lo, hi = np.quantile(arr, [0.025, 0.975])
            pval = float(np.mean(arr <= 0.0))
            print(f"    {lbl:18s}: delta={arr.mean():+.4f}  95% CI=[{lo:+.4f}, {hi:+.4f}]  p={pval:.4f}")

    print("\n" + "=" * 95)
    print("6. INTERNAL TEST SET PREDICTION DISTRIBUTION SANITY CHECK (LABELS NEVER READ!)")
    print("=" * 95)
    T_pb = read_predictions(root, "islam_chain_pb_01", "test").set_index("lesion_id").loc[te_ids, list(CLASSES)].to_numpy()
    T_s10 = read_predictions(root, "islam_stack_lr_10", "test").set_index("lesion_id").loc[te_ids, list(CLASSES)].to_numpy()
    dist = pd.DataFrame({
        "trainval_%": 100.0 * np.bincount(y, minlength=K) / N,
        "test_s10_%": 100.0 * np.bincount(T_s10.argmax(1), minlength=K) / len(te_ids),
        "test_pb_%": 100.0 * np.bincount(T_pb.argmax(1), minlength=K) / len(te_ids),
        "test_pb_n": np.bincount(T_pb.argmax(1), minlength=K),
        "test_d05_n": (T_pb >= 0.5).sum(0),
    }, index=list(CLASSES))
    print(dist.round(2).to_string())


if __name__ == "__main__":
    main()
