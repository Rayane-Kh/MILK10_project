"""Apply stack 10 to the official MILK10k Benchmark test set (479 lesions, no labels) (Islam).

    python -I src/ens/official_test.py prepare    # embeddings + tabular features of the official lesions
    python -I src/ens/official_test.py predict    # rerun stack 10 unchanged, with the official lesions added to "test"
    python -I src/ens/official_test.py rules      # compare decision rules at 0.5 on OOF rows only (nested)
    python -I src/ens/official_test.py submit --rule single|raw|thresholds

Everything is written under official_test/ (not in Git). The project's data, features and predictions are only read.
"predict" uses the normal modules on a work folder whose split has the SAME trainval rows and folds, and whose test
set is our 786 internal lesions + the 479 official ones. Labels of the internal test lesions are blanked there.
The 786 internal predictions must match the saved ones: that checks the whole chain.
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.common.classes import CLASSES
from src.ens.common import cv_scores, format_scores, load_config, load_feature, read_predictions, trainval_and_test
from src.ens.tabular import DEMO_COLUMNS, build_tables

OFF = ROOT / "official_test"
IMAGES = OFF / "images"
WORK = OFF / "work"
EMB = ("emb_omake_clin", "emb_omake_derm")
STACK = "islam_stack_lr_10"
L = list(range(len(CLASSES)))


def official_meta():
    raw = pd.read_csv(OFF / "download" / "MILK10k_Test_Metadata.csv", dtype={"lesion_id": str, "isic_id": str})
    return raw, raw.lesion_id.drop_duplicates().tolist()


def tabular(raw, order):
    """Same 31 columns as features/tab_all.npz, in the same order."""
    columns = json.loads((ROOT / "features" / "tab_all.columns.json").read_text())
    table = pd.concat(build_tables(raw, order), axis=1)
    print("  columns not seen in training (dropped):", [c for c in table if c not in columns])
    print("  training columns absent here (set to 0):", [c for c in columns if c not in table])
    return table.reindex(columns=columns, fill_value=0).to_numpy(np.float32)


def prepare():
    import torch
    from PIL import Image
    from src.ens.rare_aug import load_encoder

    raw, ids = official_meta()
    split_ids = set(pd.read_csv(ROOT / "splits" / "split_v1.csv", usecols=["lesion_id"], dtype=str).lesion_id)
    assert len(ids) == 479 and len(raw) == 958 and not raw.isic_id.duplicated().any()
    assert not set(ids) & split_ids, "official lesions overlap our dataset"

    IMAGES.mkdir(exist_ok=True)
    with zipfile.ZipFile(OFF / "download" / "MILK10k_Test_Input.zip") as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        print("  files in the zip that are not jpg:", [n for n in names if not n.endswith(".jpg")])
        inside = {Path(n).stem: n for n in names if n.endswith(".jpg")}
        assert set(inside) == set(raw.isic_id), "images and metadata differ"
        for isic, lesion in zip(raw.isic_id, raw.lesion_id):
            assert Path(inside[isic]).parent.name == lesion, (isic, lesion)
            (IMAGES / f"{isic}.jpg").write_bytes(z.read(inside[isic]))

    for c in DEMO_COLUMNS:
        print(f"  {c}: missing {raw[c].isna().mean():.3f}")
    X_tab = tabular(raw, ids)

    # Same function on known rows must give the stored features.
    known_raw = pd.read_csv(next(p for p in (ROOT / "data/training_input.csv", ROOT / "data/supplements/training_input.csv")
                                 if p.is_file()), dtype={"lesion_id": str, "isic_id": str})
    trainval, _, _ = trainval_and_test(ROOT)
    some = trainval.lesion_id.tolist()[::220]
    fid, fX = load_feature(ROOT, "tab_all")
    stored = fX[pd.Index(fid).get_indexer(some)]
    again = tabular(known_raw[known_raw.lesion_id.isin(some)], some)
    assert np.allclose(stored, again, equal_nan=True, atol=1e-6)
    print(f"  CHECK tabular: {len(some)} known lesions identical to features/tab_all.npz")

    model, preprocess, _ = load_encoder("hf-hub:Xieji-Li/MAGEN-O-MAKE")

    def embed(folder, isic_ids, bs=32):
        out = []
        for i in range(0, len(isic_ids), bs):
            batch = torch.stack([preprocess(Image.open(folder / f"{x}.jpg").convert("RGB")) for x in isic_ids[i:i + bs]])
            with torch.no_grad():
                out.append(model.encode_image(batch).float().numpy())
        return np.vstack(out).astype(np.float32)

    pick = lambda frame, kind, order: (frame[frame.image_type.str.startswith(kind)].set_index("lesion_id")
                                       .loc[order, "isic_id"].tolist())
    new = {"tab_all": X_tab}
    for name, kind in zip(EMB, ("clinical", "dermoscop")):
        fid, fX = load_feature(ROOT, name)
        stored = fX[pd.Index(fid).get_indexer(some)]
        again = embed(ROOT / "data" / "images", pick(known_raw, kind, some))
        cos = (stored * again).sum(1) / np.linalg.norm(stored, axis=1) / np.linalg.norm(again, axis=1)
        assert cos.min() > 0.9999, cos.min()
        print(f"  CHECK {name}: {len(some)} known images re-embedded, min cosine {cos.min():.6f}", flush=True)
        new[name] = embed(IMAGES, pick(raw, kind, ids))
        assert new[name].shape == (479, fX.shape[1]) and np.isfinite(new[name]).all()

    # Work folder = our features and split + the official lesions as extra test rows.
    for d in ("features", "splits", "predictions"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    for name, X in new.items():
        fid, fX = load_feature(ROOT, name)
        np.savez(WORK / "features" / f"{name}.npz", lesion_id=np.array([*fid, *ids], dtype=str), X=np.vstack([fX, X]),
                 meta=np.asarray(f"{name} + official test lesions"))
    shutil.copy(ROOT / "features" / "aug_omake_rare.npz", WORK / "features")
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv", dtype=str)
    split.loc[split["set"] != "trainval", "label"] = ""
    extra = pd.DataFrame({"lesion_id": ids, "label": "", "set": "test", "fold": split.fold[split["set"] == "test"].iloc[0]})
    pd.concat([split, extra]).to_csv(WORK / "splits" / "split_v1.csv", index=False)
    print("  work folder ready")


def predict():
    import os
    os.chdir(ROOT)                                    # configs use paths relative to the repo
    from src.ens import concat_fusion, rare_aug, stack, tabular as tab
    cfg = lambda e: f"configs/{e}.yaml"
    for e in ("islam_omake_lp_clin_01", "islam_omake_lp_derm_01"):
        concat_fusion.run(cfg(e), WORK)
    tab.train(cfg("islam_tab_xgb_01"), WORK)
    for e in ("islam_zs_omake_clin_01", "islam_zs_omake_derm_01"):
        rare_aug.zeroshot(cfg(e), WORK)
    rare_aug.probe(cfg("islam_augdef_lp_01"), WORK)
    stack.run(cfg(STACK), WORK)

    print("\nCHECK against the saved project predictions (largest absolute difference):")
    for e in (*load_config(cfg(STACK))["base_models"], STACK):
        diff = {}
        for which in ("oof", "test"):
            old = read_predictions(ROOT, e, which).set_index("lesion_id")
            now = read_predictions(WORK, e, which).set_index("lesion_id").loc[old.index]
            diff[which] = float(np.abs(old.to_numpy() - now.to_numpy()).max())
        print(f"  {e:26s} oof {diff['oof']:.6f}   internal test {diff['test']:.6f}")


# ------------------------------ decision rules at the official 0.5 cut-off ------------------------------

def stack_before_offsets():
    """Stack 10 probabilities before the class offsets: (OOF, official test)."""
    from src.ens import stack
    cfg = load_config(ROOT / "configs" / f"{STACK}.yaml")
    trainval, y, _ = trainval_and_test(WORK)
    _, ids = official_meta()
    tv, folds = trainval.lesion_id.tolist(), trainval.fold.to_numpy()
    get = lambda which, order: stack.to_meta_input(
        [read_predictions(WORK, e, which).set_index("lesion_id").loc[order, list(CLASSES)].to_numpy()
         for e in cfg["base_models"]], cfg["transform"])
    X, X_off = get("oof", tv), get("test", ids)
    meta = {"C": 0.01, "class_weight": None}          # the setting the stack 10 grid picked (notes.json)
    notes = json.loads((WORK / "predictions" / STACK / "notes.json").read_text())
    assert "C=0.01, class_weight=None" in notes["meta_learner"], notes["meta_learner"]
    oof = np.zeros((len(y), len(CLASSES)))
    for k in range(5):
        oof[folds == k] = stack.predict_full(stack.make_meta(meta).fit(X[folds != k], y[folds != k]), X[folds == k])
    off = stack.predict_full(stack.make_meta(meta).fit(X, y), X_off)
    T = notes["calibration"]["temperature"]
    return y, folds, stack.apply_temperature(oof, T), ids, stack.apply_temperature(off, T)


def fit_rule(rule, P, y):
    """Learn the rule on (P, y) only; return a function P -> values to cut at 0.5."""
    from src.ens import stack
    if rule == "thresholds":                          # one cut-off per class with the best F1, moved to 0.5
        shift = np.zeros(len(CLASSES))
        for c in L:
            s = np.sort(P[:, c])[::-1]
            order = np.argsort(-P[:, c])
            tp = np.cumsum(y[order] == c)
            f1 = 2 * tp / (np.arange(1, len(y) + 1) + (y == c).sum())
            i = int(f1.argmax())
            shift[c] = -stack._logit(np.array([(s[i] + s[min(i + 1, len(s) - 1)]) / 2]))[0]
        return lambda Q: stack.apply_bias(Q, shift)
    bias = stack.tune_bias(P, y)                      # stack 10's own class offsets
    if rule == "raw":
        return lambda Q: stack.apply_bias(Q, bias)

    def single(Q):                                    # "single": exactly the stack's answer (the top class) is >= 0.5
        Z = stack._logit(Q) + bias
        top2 = np.sort(Z, axis=1)[:, -2:]
        return 1 / (1 + np.exp(-(Z - top2.mean(1, keepdims=True))))
    return single


def dice(y, V):
    Y, D = np.eye(len(CLASSES), dtype=bool)[y], V >= 0.5
    return 2 * (Y & D).sum(0) / np.maximum(Y.sum(0) + D.sum(0), 1)


def rules():
    y, folds, P, _, _ = stack_before_offsets()
    for rule in ("raw", "single", "thresholds"):
        V = np.zeros_like(P)
        for k in range(5):
            V[folds == k] = fit_rule(rule, P[folds != k], y[folds != k])(P[folds == k])
        per_fold = [dice(y[folds == k], V[folds == k]).mean() for k in range(5)]
        pos = (V >= 0.5).sum(1)
        print(f"{rule:10s} official macro-F1 per fold {np.mean(per_fold):.4f}+/-{np.std(per_fold, ddof=1):.4f} "
              f"{np.round(per_fold, 3)}  pooled {dice(y, V).mean():.4f}  | {format_scores(cv_scores(y, V, folds))}")
        print(f"{'':10s} positives per lesion: 0 -> {(pos == 0).mean():.1%}, 1 -> {(pos == 1).mean():.1%}, 2+ -> {(pos > 1).mean():.1%}  "
              + " ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, dice(y, V))))


def submit(rule):
    y, _, P, ids, Q = stack_before_offsets()
    V = fit_rule(rule, P, y)(Q)
    out = OFF / "submission_stack10_v2.csv"
    frame = pd.DataFrame(V, columns=list(CLASSES))
    frame.insert(0, "lesion_id", ids)  # the site rejects "lesion", the name on its rules page
    frame.to_csv(out, index=False, float_format="%.6f")

    back = pd.read_csv(out, dtype={"lesion_id": str})
    W = back[list(CLASSES)].to_numpy()
    assert list(back.columns) == ["lesion_id", *CLASSES] and len(back) == 479 and back.lesion_id.is_unique
    assert set(back.lesion_id) == set(official_meta()[1]) and np.isfinite(W).all() and W.min() >= 0 and W.max() <= 1
    assert ((W >= 0.5) == (V >= 0.5)).all(), "rounding changed a decision"
    if rule == "single":
        assert ((W >= 0.5).sum(1) == 1).all()
        # Same answers as the stack 10 file itself.
        S = read_predictions(WORK, STACK, "test").set_index("lesion_id").loc[ids, list(CLASSES)].to_numpy()
        print("  same answer as stack 10's own file:", f"{(S.argmax(1) == W.argmax(1)).sum()}/479")
    print(f"  {out}  rule={rule}  rows={len(back)}")
    share = pd.DataFrame({"official %": 100 * (W >= 0.5).mean(0), "training %": 100 * np.bincount(y, minlength=11) / len(y)},
                         index=list(CLASSES))
    print(share.round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "predict", "rules", "submit"])
    p.add_argument("--rule", choices=["raw", "single", "thresholds"], default="single")
    a = p.parse_args()
    submit(a.rule) if a.command == "submit" else globals()[a.command]()
