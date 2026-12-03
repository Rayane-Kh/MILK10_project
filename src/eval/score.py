import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

# Adjust these imports to match your actual function names in src/common/
from src.common.metrics import (
    compute_macro_auc,
    compute_macro_ap,
    compute_argmax_macro_f1,
)

CLASSES = [
    "MEL", "NV", "BCC", "AKIEC", "BKL", "DF",
    "VASC", "SCC", "BEN_OTH", "MAL_OTH", "INF"
]  # Replace with your exact 11 class column names from the contract


def load_ground_truth_and_folds(split_path: Path) -> pd.DataFrame:
    """Load lesion_id, fold, and ground-truth labels (either one-hot or integer target)."""
    df = pd.read_csv(split_path)
    # Keep only trainval rows (exclude the locked 15% test split)
    if "split" in df.columns:
        df = df[df["split"] == "trainval"].copy()
    return df


def score_experiment(
    exp_id: str,
    preds_dir: Path = Path("predictions"),
    split_path: Path = Path("data/split_v1.csv"),
    results_dir: Path = Path("results"),
) -> dict:
    oof_path = preds_dir / exp_id / "oof.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"OOF file not found: {oof_path}")

    oof_df = pd.read_csv(oof_path)
    gt_df = load_ground_truth_and_folds(split_path)

    # Strict alignment & leakage check
    assert set(oof_df["lesion_id"]) == set(gt_df["lesion_id"]), (
        f"lesion_id mismatch between {oof_path} and {split_path}"
    )
    merged = gt_df.merge(oof_df, on="lesion_id", suffixes=("_true", "_pred"))

    folds = sorted(merged["fold"].unique())
    fold_metrics = []

    for fold in folds:
        sub = merged[merged["fold"] == fold]

        # Extract y_pred: shape (N_fold, 11)
        pred_cols = [f"{c}_pred" if f"{c}_pred" in sub.columns else c for c in CLASSES]
        y_pred = sub[pred_cols].to_numpy(dtype=np.float64)

        # Extract y_true: adjust depending on whether split_v1.csv stores one-hot cols or class index/name
        if all(f"{c}_true" in sub.columns for c in CLASSES):
            y_true = sub[[f"{c}_true" for c in CLASSES]].to_numpy(dtype=np.int64)
        else:
            # Example if ground truth is stored as integer column 'target' (0..10)
            y_true = np.eye(len(CLASSES), dtype=np.int64)[sub["target"].to_numpy()]

        auc = float(compute_macro_auc(y_true, y_pred))
        ap = float(compute_macro_ap(y_true, y_pred))
        f1 = float(compute_argmax_macro_f1(y_true, y_pred))

        fold_metrics.append({
            "fold": int(fold),
            "mean_auc": auc,
            "mean_ap": ap,
            "argmax_macro_f1": f1,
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

    # 1. Write results/<exp_id>.json
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{exp_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # 2. Upsert row into results/summary.csv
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
    parser.add_argument("exp_id", type=str, help="Experiment ID (folder name under predictions/)")
    parser.add_argument("--preds-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--split-path", type=Path, default=Path("data/split_v1.csv"))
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
