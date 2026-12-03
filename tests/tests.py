import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

from src.eval.score import CLASSES, score_experiment


@pytest.fixture
def synthetic_workspace(tmp_path):
    rng = np.random.default_rng(42)
    n_trainval = 100
    n_test = 20

    train_ids = [f"IL_{i:07d}" for i in range(n_trainval)]
    test_ids = [f"IL_TEST_{i:05d}" for i in range(n_test)]

    targets_tv = rng.integers(0, len(CLASSES), size=n_trainval)
    folds_tv = np.arange(n_trainval) % 5

    rows = []
    for lid, fold, t in zip(train_ids, folds_tv, targets_tv):
        rows.append({
            "lesion_id": lid,
            "label": CLASSES[t],
            "set": "trainval",
            "fold": int(fold),
        })

    for lid in test_ids:
        rows.append({
            "lesion_id": lid,
            "label": CLASSES[0],
            "set": "test",
            "fold": -1,
        })

    split_path = tmp_path / "split_v1.csv"
    pd.DataFrame(rows).to_csv(split_path, index=False)

    preds_dir = tmp_path / "predictions"
    (preds_dir / "dummy_rand").mkdir(parents=True)
    raw = rng.random((n_trainval, len(CLASSES)))
    probs_rand = raw / raw.sum(axis=1, keepdims=True)
    df_rand = pd.DataFrame(probs_rand, columns=CLASSES)
    df_rand.insert(0, "lesion_id", train_ids)
    df_rand.to_csv(preds_dir / "dummy_rand" / "oof.csv", index=False)

    (preds_dir / "dummy_good").mkdir(parents=True)
    probs_good = np.full((n_trainval, len(CLASSES)), 0.01)
    probs_good[np.arange(n_trainval), targets_tv] = 0.90
    df_good = pd.DataFrame(probs_good, columns=CLASSES)
    df_good.insert(0, "lesion_id", train_ids)
    df_good.to_csv(preds_dir / "dummy_good" / "oof.csv", index=False)

    return {
        "split_path": split_path,
        "preds_dir": preds_dir,
        "results_dir": tmp_path / "results",
        "df_good": df_good,
        "test_ids": test_ids,
    }


def test_score_outputs_and_sanity(synthetic_workspace):
    ws = synthetic_workspace
    res_rand = score_experiment("dummy_rand", ws["preds_dir"], ws["split_path"], ws["results_dir"])
    res_good = score_experiment("dummy_good", ws["preds_dir"], ws["split_path"], ws["results_dir"])

    assert res_good["mean_auc_mean"] > 0.99
    assert res_good["argmax_macro_f1_mean"] > 0.99
    assert res_good["mean_auc_mean"] > res_rand["mean_auc_mean"]
    assert len(res_good["folds"]) == 5

    json_file = ws["results_dir"] / "dummy_good.json"
    assert json_file.exists()
    assert json.loads(json_file.read_text(encoding="utf-8"))["exp_id"] == "dummy_good"

    summary_df = pd.read_csv(ws["results_dir"] / "summary.csv")
    assert len(summary_df) == 2


def test_shuffled_rows_and_upsert_idempotency(synthetic_workspace):
    ws = synthetic_workspace
    res_orig = score_experiment("dummy_good", ws["preds_dir"], ws["split_path"], ws["results_dir"])

    shuffled = ws["df_good"].sample(frac=1.0, random_state=99).reset_index(drop=True)
    shuffled.to_csv(ws["preds_dir"] / "dummy_good" / "oof.csv", index=False)

    res_shuf = score_experiment("dummy_good", ws["preds_dir"], ws["split_path"], ws["results_dir"])
    assert np.isclose(res_orig["mean_auc_mean"], res_shuf["mean_auc_mean"])
    assert np.isclose(res_orig["mean_ap_mean"], res_shuf["mean_ap_mean"])
    assert np.isclose(res_orig["argmax_macro_f1_mean"], res_shuf["argmax_macro_f1_mean"])

    summary_df = pd.read_csv(ws["results_dir"] / "summary.csv")
    assert len(summary_df[summary_df["exp_id"] == "dummy_good"]) == 1


def test_rejects_test_leakage(synthetic_workspace):
    ws = synthetic_workspace
    bad_df = ws["df_good"].copy()
    bad_df.loc[0, "lesion_id"] = ws["test_ids"][0]
    bad_df.to_csv(ws["preds_dir"] / "dummy_good" / "oof.csv", index=False)

    with pytest.raises(AssertionError, match="lesion_id mismatch"):
        score_experiment("dummy_good", ws["preds_dir"], ws["split_path"], ws["results_dir"])


def test_cli_help():
    proc = subprocess.run([sys.executable, "-m", "src.eval.score", "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
