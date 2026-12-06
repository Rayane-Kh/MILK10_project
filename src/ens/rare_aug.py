"""Small classes: augmented views of existing images + class definitions (Islam).

    python -m src.ens.rare_aug extract                                   # features/aug_omake_rare.npz (~10 min CPU)
    python -m src.ens.rare_aug zeroshot configs/islam_zs_omake_clin_01.yaml configs/islam_zs_omake_derm_01.yaml
    python -m src.ens.rare_aug probe configs/islam_augdef_lp_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_10.yaml

Only content already in the dataset is used:
  * extract  : 8 extra views (flips, rotations, 2 seeded crops + mild colour jitter) of BOTH images of every
               trainval lesion whose class has < rare_below trainval lesions, embedded with MAGEN-O-MAKE.
               Images are only read. Test lesions are never augmented.
  * zeroshot : P(class | image) from the cosine between the image embedding and the text description of
               each class (configs/islam_class_definitions.yaml). No labels used -> OOF = the scores.
  * probe    : StandardScaler + balanced LR on [clin, derm] (unit-normalized MAGEN-O-MAKE embeddings), with
               - the augmented views of the lesions that are IN THE TRAINING FOLDS added as extra rows;
               - "definition anchors": each class description moved across the image/text modality gap
                 (t - mean text + mean training image), jittered with the training within-class spread,
                 added as n_anchor extra rows per class.
               Fold k is predicted by a model that never saw fold k (nor its augmented views).
               Test: refit on all trainval (+ all augmented views + anchors).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.common.classes import CLASSES
from src.ens.common import align_features, load_config, trainval_and_test, write_predictions, cv_scores, format_scores

K = len(CLASSES)
AUG_FILE = "features/aug_omake_rare.npz"
nrm = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)


def load_encoder(name):
    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(name)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(name)


# ------------------------------ extract ------------------------------

def extract(repo_root=".", rare_below=50, encoder="hf-hub:Xieji-Li/MAGEN-O-MAKE"):
    import torch
    import torchvision.transforms as T
    from PIL import Image, ImageOps

    model, preprocess, _ = load_encoder(encoder)
    trainval, y, _ = trainval_and_test(repo_root)
    counts = np.bincount(y, minlength=K)
    les = trainval.lesion_id[counts[y] < rare_below].tolist()
    pairs = pd.read_csv(f"{repo_root}/splits/pairs.csv", dtype=str).set_index("lesion_id").loc[les]
    crop = T.Compose([T.RandomResizedCrop(448, scale=(0.6, 1.0)), T.ColorJitter(0.1, 0.1, 0.1, 0.02)])

    def views(img):
        v = [ImageOps.mirror(img), ImageOps.flip(img), img.rotate(90, expand=True), img.rotate(180),
             img.rotate(270, expand=True), img.transpose(Image.TRANSPOSE)]
        torch.manual_seed(len(v) + hash(img.size) % 1000)
        return v + [crop(img), crop(img)]

    out = {"clin": [], "derm": []}
    for n, lid in enumerate(les):
        for mod, col in (("clin", "isic_clin"), ("derm", "isic_derm")):
            img = Image.open(f"{repo_root}/data/images/{pairs.loc[lid, col]}.jpg").convert("RGB")
            with torch.no_grad():
                out[mod].append(model.encode_image(torch.stack([preprocess(v) for v in views(img)])).float().numpy())
        if n % 20 == 0:
            print(f"  {n + 1}/{len(les)}", flush=True)
    np.savez(f"{repo_root}/{AUG_FILE}", lesion_id=np.array(les), clin=np.stack(out["clin"]),
             derm=np.stack(out["derm"]), meta=np.asarray(f"MAGEN-O-MAKE, 8 views, trainval classes < {rare_below}"))


# ------------------------------ class definitions -> text prototypes ------------------------------

def text_prototypes(defs_path):
    import torch
    defs = load_config(defs_path)
    model, _, tok = load_encoder(defs["encoder"])
    protos = []
    with torch.no_grad():
        for c in CLASSES:
            t = model.encode_text(tok([tp.format(d) for d in defs["classes"][c] for tp in defs["templates"]]))
            protos.append(nrm(nrm(t.float().numpy()).mean(0)))
        scale = float(model.logit_scale.exp())
    return np.stack(protos), scale


def zeroshot(config_path, repo_root="."):
    cfg = load_config(config_path)
    proto, scale = text_prototypes(cfg["definitions"])
    trainval, y, test = trainval_and_test(repo_root)
    folds = trainval.fold.to_numpy()

    def prob(ids):
        L = nrm(align_features(repo_root, [cfg["embedding"]], ids)) @ proto.T * scale
        P = np.exp(L - L.max(1, keepdims=True))
        return P / P.sum(1, keepdims=True)

    oof, tst = prob(trainval.lesion_id.tolist()), prob(test.lesion_id.tolist())
    scores = cv_scores(y, oof, folds)
    print(f"[{cfg['exp_id']}] {format_scores(scores)}")
    write_predictions(repo_root, cfg["exp_id"], trainval.lesion_id.tolist(), oof, test.lesion_id.tolist(), tst, {
        "model": "zero-shot text prototypes (no training, no labels)", "embedding": cfg["embedding"],
        "definitions": cfg["definitions"], "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()}})


# ------------------------------ augmented + definition-anchored probe ------------------------------

def probe(config_path, repo_root="."):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = load_config(config_path)
    trainval, y, test = trainval_and_test(repo_root)
    tv_ids, te_ids = trainval.lesion_id.tolist(), test.lesion_id.tolist()
    folds = trainval.fold.to_numpy()
    emb = lambda ids: np.hstack([nrm(align_features(repo_root, [e], ids)) for e in cfg["embeddings"]])
    X_tv, X_te = emb(tv_ids), emb(te_ids)

    aug_rows = aug_X = None
    if cfg.get("augment", True):
        aug = np.load(f"{repo_root}/{AUG_FILE}")
        pos = {l: i for i, l in enumerate(tv_ids)}
        assert not set(aug["lesion_id"]) & set(te_ids), "LEAK: augmented views of test lesions"
        aug_rows = np.array([pos[l] for l in aug["lesion_id"]])
        aug_X = np.concatenate([nrm(aug["clin"]), nrm(aug["derm"])], axis=2)
    anchors = cfg.get("definition_anchors", 0)
    if anchors:
        proto, _ = text_prototypes(cfg["definitions"])

    def fit_predict(tr, X_pred):
        rng = np.random.default_rng(cfg.get("seed", 42))
        Xs, ys = [X_tv[tr]], [y[tr]]
        if aug_X is not None:
            keep = tr[aug_rows]                                   # views of training lesions only
            Xs.append(aug_X[keep].reshape(-1, X_tv.shape[1]))
            ys.append(np.repeat(y[aug_rows[keep]], aug_X.shape[1]))
        if anchors:
            ytr, Xtr = y[tr], X_tv[tr]
            sd = np.mean([Xtr[ytr == c].std(0).mean() for c in range(K) if (ytr == c).sum() > 1])
            A = np.hstack([nrm(proto - proto.mean(0) + Xtr[:, i:i + proto.shape[1]].mean(0))
                           for i in range(0, X_tv.shape[1], proto.shape[1])])
            Xs.append(np.repeat(A, anchors, 0) + rng.normal(0, sd, (K * anchors, A.shape[1])))
            ys.append(np.repeat(np.arange(K), anchors))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=cfg.get("C", 0.003), class_weight="balanced",
                                                               max_iter=5000)).fit(np.vstack(Xs), np.concatenate(ys))
        P = np.zeros((len(X_pred), K))
        P[:, m.classes_] = m.predict_proba(X_pred)
        return P

    oof = np.zeros((len(y), K))
    for k in range(5):
        oof[folds == k] = fit_predict(folds != k, X_tv[folds == k])
    tst = fit_predict(np.ones(len(y), bool), X_te)
    scores = cv_scores(y, oof, folds)
    print(f"[{cfg['exp_id']}] {format_scores(scores)}")
    write_predictions(repo_root, cfg["exp_id"], tv_ids, oof, te_ids, tst, {
        "model": "StandardScaler + balanced LR, augmented small-class views + definition anchors",
        "config": cfg, "cv": {k: {"mean": m, "std": s} for k, (m, s) in scores.items()}})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "zeroshot", "probe"])
    p.add_argument("configs", nargs="*")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--rare-below", type=int, default=50)
    a = p.parse_args()
    if a.command == "extract":
        extract(a.repo_root, a.rare_below)
    for path in a.configs:
        (zeroshot if a.command == "zeroshot" else probe)(path, a.repo_root)


if __name__ == "__main__":
    main()
