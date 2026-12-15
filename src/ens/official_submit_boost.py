"""Generate verified official MILK10k submission CSVs (479 lesions) for Idea 1, Idea 2, and Combined.

    python -m src.ens.official_submit_boost

Models produced (all fitted strictly inside 5-fold trainval CV; internal test labels never read):
  1. Idea 1 (`islam_idea1_gated_pb_01`) -> official_test/submission_idea1_gated_pb_01.csv
     Per-lesion confidence, OOD & MONET-artifact convex gated view fusion + single-view
     vMF-LDA / vMF-KDE / joint vMF-KDE experts + Exact Independent (>= 0.5) PB solver.
  2. Idea 2 (`islam_idea2_disagree_pb_01`) -> official_test/submission_idea2_disagree_pb_01.csv
     Cross-modal disagreement (JSD + OOD) disjunctive prior-preserving rare-class updates
     for collision/rare classes (MAL_OTH, BEN_OTH) on baseline Base-16 + Exact Indep PB solver.
  3. Combined (`islam_boost_both_pb_01`) -> official_test/submission_boost_both_pb_01.csv
     Idea 1 + Idea 2 combined + Exact Independent (>= 0.5) PB solver.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.classes import CLASSES
from src.ens import macro_f1_opt, rare_geometry, view_gating
from src.ens.common import read_predictions, trainval_and_test
from src.ens.official_submit_chain import OFF, ROOT, WORK, official_meta

K = len(CLASSES)

SINGLE_VIEW_MODELS = [
    "islam_vmf_omake_clin_01",
    "islam_vmf_omake_derm_01",
    "islam_kde_omake_clin_01",
    "islam_kde_omake_derm_01",
    "islam_vmf_dinov3_clin_01",
    "islam_vmf_dinov3_derm_01",
    "islam_kde_dinov3_clin_01",
    "islam_kde_dinov3_derm_01",
    "islam_vmf_dinov2_clin_01",
    "islam_vmf_dinov2_derm_01",
    "islam_kde_joint_clin_01",
    "islam_kde_joint_derm_01",
]

GATED_MODELS = [
    "islam_gated_kde_joint_01",
    "islam_gated_kde_omake_01",
    "islam_gated_kde_dinov3_01",
    "islam_gated_vmf_omake_01",
    "islam_gated_vmf_dinov3_01",
    "islam_gated_vmf_dinov2_01",
    "islam_gated_lp_omake_01",
    "islam_gated_lp_dinov3_01",
]

META_SPECS = [
    ("islam_idea1_gated_raw_01", "islam_idea1_gated_pb_01", "submission_idea1_gated_pb_01.csv"),
    ("islam_idea2_disagree_raw_01", "islam_idea2_disagree_pb_01", "submission_idea2_disagree_pb_01.csv"),
    ("islam_boost_both_raw_01", "islam_boost_both_pb_01", "submission_boost_both_pb_01.csv"),
]


def _ensure_model(runner, exp_id: str, target_root: Path, require_max_cos: bool = False):
    pred_dir = target_root / "predictions" / exp_id
    ready = (pred_dir / "oof.csv").is_file() and (pred_dir / "test.csv").is_file()
    if require_max_cos:
        ready = ready and (pred_dir / "max_cos.npz").is_file()
    if not ready:
        runner(f"configs/{exp_id}.yaml", str(target_root))


def verify_submission_csv(csv_path: Path, V_expected: np.ndarray, official_ids: list[str]) -> np.ndarray:
    """Strict ISIC MILK10k format and %.6f round-trip verification."""
    back = pd.read_csv(csv_path, dtype={"lesion_id": str})
    W = back[list(CLASSES)].to_numpy(dtype=np.float64)
    assert list(back.columns) == ["lesion_id", *CLASSES], f"{csv_path}: invalid columns"
    assert len(back) == 479, f"{csv_path}: expected 479 rows, got {len(back)}"
    assert back.lesion_id.is_unique, f"{csv_path}: duplicate lesion_id"
    assert list(back.lesion_id) == list(official_ids), f"{csv_path}: lesion_id order mismatch"
    assert np.isfinite(W).all(), f"{csv_path}: non-finite values"
    assert W.min() >= 0.0 and W.max() <= 1.0, f"{csv_path}: values outside [0, 1]"
    assert ((W >= 0.5) == (V_expected >= 0.5)).all(), f"{csv_path}: %.6f rounding flipped a >= 0.5 decision"
    assert (W.argmax(axis=1) == V_expected.argmax(axis=1)).all(), f"{csv_path}: %.6f rounding flipped an argmax decision"
    return W


def run_all():
    os.chdir(ROOT)

    print("=== [1/5] Building 12 single-view rare-class geometric experts (ROOT + WORK) ===", flush=True)
    for exp_id in SINGLE_VIEW_MODELS:
        _ensure_model(rare_geometry.run, exp_id, ROOT, require_max_cos=True)
        _ensure_model(rare_geometry.run, exp_id, WORK, require_max_cos=True)

    print("\n=== [2/5] Building 8 per-lesion confidence/OOD/MONET-artifact gated experts (ROOT + WORK) ===", flush=True)
    for exp_id in GATED_MODELS:
        _ensure_model(view_gating.run, exp_id, ROOT, require_max_cos=False)
        _ensure_model(view_gating.run, exp_id, WORK, require_max_cos=False)

    print("\n=== [3/5] Verifying bit-level consistency between ROOT and WORK (OOF + 786 internal test) ===", flush=True)
    for exp_id in (*SINGLE_VIEW_MODELS, *GATED_MODELS):
        diffs = {}
        for which in ("oof", "test"):
            old = read_predictions(ROOT, exp_id, which).set_index("lesion_id")
            now = read_predictions(WORK, exp_id, which).set_index("lesion_id").loc[old.index]
            diffs[which] = float(np.abs(old.to_numpy() - now.to_numpy()).max())
        assert diffs["oof"] < 1e-5 and diffs["test"] < 1e-5, f"Mismatch in {exp_id}: {diffs}"
        print(f"  OK {exp_id:28s} oof_diff={diffs['oof']:.6f}  internal_test_diff={diffs['test']:.6f}", flush=True)

    print("\n=== [4/5] Running meta-models (5-fold CV on ROOT + raw posterior on WORK) ===", flush=True)
    for raw_id, pb_id, _ in META_SPECS:
        macro_f1_opt.run(f"configs/{raw_id}.yaml", str(ROOT))
        macro_f1_opt.run(f"configs/{pb_id}.yaml", str(ROOT))
        macro_f1_opt.run(f"configs/{raw_id}.yaml", str(WORK))
        # Verify raw meta-model OOF and internal test match between ROOT and WORK
        for which in ("oof", "test"):
            old = read_predictions(ROOT, raw_id, which).set_index("lesion_id")
            now = read_predictions(WORK, raw_id, which).set_index("lesion_id").loc[old.index]
            diff = float(np.abs(old.to_numpy() - now.to_numpy()).max())
            assert diff < 1e-5, f"Meta mismatch in {raw_id} ({which}): {diff}"

    print("\n=== [5/5] Solving Exact Independent (>= 0.5) PB on 479 official lesions & writing CSVs ===", flush=True)
    _, official_ids = official_meta()
    trainval, y, _ = trainval_and_test(ROOT)
    base_sub = pd.read_csv(OFF / "submission_chain_pb_01.csv", dtype={"lesion_id": str})[list(CLASSES)].to_numpy()

    cv_rows = []
    # Load baseline notes for comparison
    base_notes = json.loads((ROOT / "predictions" / "islam_chain_pb_01" / "notes.json").read_text(encoding="utf-8"))
    cv_rows.append(
        {
            "exp_id": "islam_chain_pb_01 (BASELINE)",
            "AUC": base_notes["cv"]["auc"]["mean"],
            "AP": base_notes["cv"]["ap"]["mean"],
            "NLL": base_notes["calibration"]["nll_cal_oof"],
            "argmax_F1": base_notes["cv"]["macro_f1"]["mean"],
            "official_d05": base_notes["official_d05_cv"]["mean"],
            "d05_std": base_notes["official_d05_cv"]["std"],
            "MAL_AP": base_notes["per_class_ap_cal"]["MAL_OTH"],
            "BEN_AP": base_notes["per_class_ap_cal"]["BEN_OTH"],
            "INF_AP": base_notes["per_class_ap_cal"]["INF"],
        }
    )

    for raw_id, pb_id, csv_name in META_SPECS:
        P_off_raw = (
            read_predictions(WORK, raw_id, "test")
            .set_index("lesion_id")
            .loc[official_ids, list(CLASSES)]
            .to_numpy()
        )
        a_off, d_off, ef1_off = macro_f1_opt.solve_exact_indep_pb_macro_f1(P_off_raw)
        V_off = macro_f1_opt.apply_exact_monotone(P_off_raw, a_off, d_off)

        out_path = OFF / csv_name
        frame = pd.DataFrame(V_off, columns=list(CLASSES))
        frame.insert(0, "lesion_id", official_ids)
        frame.to_csv(out_path, index=False, float_format="%.6f")
        W = verify_submission_csv(out_path, V_off, official_ids)

        diff_d05 = int(((W >= 0.5) != (base_sub >= 0.5)).any(axis=1).sum())
        diff_arg = int((W.argmax(axis=1) != base_sub.argmax(axis=1)).sum())
        print(
            f"\nWROTE VERIFIED SUBMISSION: {out_path}\n"
            f"  rows=479 | expected_indep_F1={ef1_off:.4f} | "
            f"changed_lesions_vs_baseline: d05={diff_d05}/479, argmax={diff_arg}/479",
            flush=True,
        )
        share = pd.DataFrame(
            {
                "base_d05_n": (base_sub >= 0.5).sum(axis=0),
                "new_d05_n": (W >= 0.5).sum(axis=0),
                "new_d05_%": 100.0 * (W >= 0.5).mean(axis=0),
                "train_%": 100.0 * np.bincount(y, minlength=K) / len(y),
            },
            index=list(CLASSES),
        )
        print(share.round(2).to_string(), flush=True)

        notes = json.loads((ROOT / "predictions" / pb_id / "notes.json").read_text(encoding="utf-8"))
        nll_val = notes["calibration"].get("nll_after_disagreement_oof", notes["calibration"]["nll_cal_oof"])
        cv_rows.append(
            {
                "exp_id": pb_id,
                "AUC": notes["cv"]["auc"]["mean"],
                "AP": notes["cv"]["ap"]["mean"],
                "NLL": nll_val,
                "argmax_F1": notes["cv"]["macro_f1"]["mean"],
                "official_d05": notes["official_d05_cv"]["mean"],
                "d05_std": notes["official_d05_cv"]["std"],
                "MAL_AP": notes["per_class_ap_cal"]["MAL_OTH"],
                "BEN_AP": notes["per_class_ap_cal"]["BEN_OTH"],
                "INF_AP": notes["per_class_ap_cal"]["INF"],
            }
        )

    print("\n=== 5-FOLD CV SUMMARY (4,454 trainval lesions, leak-free) ===", flush=True)
    summary_df = pd.DataFrame(cv_rows).set_index("exp_id")
    print(summary_df.round(4).to_string(), flush=True)


if __name__ == "__main__":
    run_all()
