import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

# Verify these 3 function names match src/common/metrics.py in MILK10_project
from src.common.metrics import (
    compute_argmax_macro_f1,
    compute_macro_ap,
    compute_macro_auc,
)

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF",
    "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]


def load_ground_truth_and_folds(split_path: Path) -> pd.DataFrame:
    """Load trainval lesion_ids, fold assignments, and string labels."""
    df = pd.read_csv(split_path)
    if "set" in df.columns:
        df = df[df["set"] == "trainval"].copy()
    elif "split" in df.columns:
        df = df[df["split"] == "trainval"].copy()
    return df


def score_experiment(
    exp_id: str,
    preds_dir: Path = Path("predictions"),
    split_path: Path = Path("splits/split_v1.csv"),
    results_dir: Path = Path("results"),
) -> dict:
    oof_path = preds_dir / exp_id / "oof.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"OOF file not found: {oof_path}")

    oof_df = pd.read_csv(oof_path)
    gt_df = load_ground_truth_and_folds(split_path)

    # 1. Strict ID & leakage assertions
    assert "lesion_id" in oof_df.columns, f"'lesion_id' column missing in {oof_path}"
    assert len(oof_df) == len(oof_df["lesion_id"].unique()), f"Duplicate lesion_ids in {oof_path}"
    assert set(oof_df["lesion_id"]) == set(gt_df["lesion_id"]), (
        f"lesion_id mismatch between {oof_path} and {split_path}"
    )

    # 2. Probability sanity checks
    missing_cols = [c for c in CLASSES if c not in oof_df.columns]
    assert not missing_cols, f"Missing class columns in {oof_path}: {missing_cols}"
    pred_vals = oof_df[CLASSES].to_numpy(dtype=np.float64)
    assert not np.isnan(pred_vals).any(), f"NaN values found in {oof_path}"
    assert np.all((pred_vals >= 0.0) & (pred_vals <= 1.0)), f"Probabilities out of [0, 1] in {oof_path}"

    # 3. Merge & compute per-fold metrics
    merged = gt_df.merge(oof_df, on="lesion_id", suffixes=("_true", "_pred"))
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    folds = sorted(merged["fold"].unique())
    fold_metrics = []

    for fold in folds:
        sub = merged[merged["fold"] == fold]
        pred_cols = [f"{c}_pred" if f"{c}_pred" in sub.columns else c for c in CLASSES]
        y_pred = sub[pred_cols].to_numpy(dtype=np.float64)

        if "label" in sub.columns:
            unknown = set(sub["label"]) - set(CLASSES)
            assert not unknown, f"Unknown labels in split file: {unknown}"
            indices = sub["label"].map(class_to_idx).to_numpy(dtype=np.int64)
            y_true = np.eye(len(CLASSES), dtype=np.int64)[indices]
        elif all(f"{c}_true" in sub.columns for c in CLASSES):
            y_true = sub[[f"{c}_true" for c in CLASSES]].to_numpy(dtype=np.int64)
        else:
            raise ValueError("Could not find 'label' or one-hot class columns in split file")

        fold_metrics.append({
            "fold": int(fold),
            "n_samples": int(len(sub)),
            "mean_auc": float(compute_macro_auc(y_true, y_pred)),
            "mean_ap": float(compute_macro_ap(y_true, y_pred)),
            "argmax_macro_f1": float(compute_argmax_macro_f1(y_true, y_pred)),
        })

    aucs = [m["mean_auc"] for m in fold_metrics]
    aps = [m["mean_ap"] for m in fold_metrics]
    f1s = [m["argmax_macro_f1"] for m in fold_metrics]

    result = {
        "exp_id": exp_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_lesions": int(len(merged)),
        "mean_auc_mean": float(np.mean(aucs)),
        "mean_auc_std": float(np.std(aucs, ddof=1)),
        "mean_ap_mean": float(np.mean(aps)),
        "mean_ap_std": float(np.std(aps, ddof=1)),
        "argmax_macro_f1_mean": float(np.mean(f1s)),
        "argmax_macro_f1_std": float(np.std(f1s, ddof=1)),
        "folds": fold_metrics,
    }

    # 4. Write results/<exp_id>.json
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"{exp_id}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # 5. Upsert results/summary.csv
    summary_path = results_dir / "summary.csv"
    summary_row = {
        "exp_id": exp_id,
        "mean_auc": f"{result['mean_auc_mean']:.4f} +/- {result['mean_auc_std']:.4f}",
        "mean_ap": f"{result['mean_ap_mean']:.4f} +/- {result['mean_ap_std']:.4f}",
        "argmax_macro_f1": f"{result['argmax_macro_f1_mean']:.4f} +/- {result['argmax_macro_f1_std']:.4f}",
        "mean_auc_mean": round(result["mean_auc_mean"], 6),
        "mean_ap_mean": round(result["mean_ap_mean"], 6),
        "argmax_macro_f1_mean": round(result["argmax_macro_f1_mean"], 6),
        "timestamp": result["timestamp"],
    }

    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        summary_df = summary_df[summary_df["exp_id"] != exp_id]
        summary_df = pd.concat([summary_df, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        summary_df = pd.DataFrame([summary_row])

    summary_df.to_csv(summary_path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score an experiment's OOF predictions.")
    parser.add_argument("exp_id", type=str, help="Experiment folder name inside predictions/")
    parser.add_argument("--preds-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--split-path", type=Path, default=Path("splits/split_v1.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    res = score_experiment(
        exp_id=args.exp_id,
        preds_dir=args.preds_dir,
        split_path=args.split_path,
        results_dir=args.results_dir,
    )
    print(
        f"[{res['exp_id']}] "
        f"AUC: {res['mean_auc_mean']:.4f} +/- {res['mean_auc_std']:.4f} | "
        f"AP: {res['mean_ap_mean']:.4f} +/- {res['mean_ap_std']:.4f} | "
        f"Macro-F1: {res['argmax_macro_f1_mean']:.4f} +/- {res['argmax_macro_f1_std']:.4f}"
    )


if __name__ == "__main__":
    main()
