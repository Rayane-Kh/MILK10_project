"""Generate the official MILK10k Benchmark submission CSV (479 lesions) for islam_chain_pb_01.

    python -m src.ens.official_submit_chain

Steps (all written under official_test/, never modifying project data/features/predictions):
  1. Verify DINOv3 (vit_base_patch16_dinov3.lvd1689m CLS token) and DINOv2 (vit_small_patch14_dinov2)
     reproduce stored features/emb_{dinov3b,dinov2s}_{clin,derm}.npz to min_cos > 0.9999.
  2. Embed the 479 official test lesions (958 images) into official_test/work/features/.
  3. Run all base models + islam_chain_pb_01 on official_test/work/ (786 internal + 479 official).
  4. Verify all 16 base models match saved project predictions on OOF and internal test.
  5. Write official_test/submission_chain_pb_01.csv in exact ISIC MILK10k submission format.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T
from PIL import Image

from src.common.classes import CLASSES
from src.ens import concat_fusion, macro_f1_opt, rare_geometry
from src.ens.common import load_config, load_feature, read_predictions, trainval_and_test

ROOT = Path(__file__).resolve().parents[2]
OFF = ROOT / "official_test"
IMAGES = OFF / "images"
WORK = OFF / "work"


def official_meta():
    raw = pd.read_csv(OFF / "download" / "MILK10k_Test_Metadata.csv", dtype={"lesion_id": str, "isic_id": str})
    return raw, raw.lesion_id.drop_duplicates().tolist()


def _pick(frame, kind, order):
    return frame[frame.image_type.str.startswith(kind)].set_index("lesion_id").loc[order, "isic_id"].tolist()


def _embed_batch(model, tf, folder, isic_ids, use_cls_token=False, bs=32):
    out = []
    t0 = time.time()
    for i in range(0, len(isic_ids), bs):
        batch = torch.stack([tf(Image.open(folder / f"{x}.jpg").convert("RGB")) for x in isic_ids[i : i + bs]])
        with torch.no_grad():
            feat = model.forward_features(batch)[:, 0, :] if use_cls_token else model(batch)
            out.append(feat.float().numpy())
        if (i // bs) % 10 == 0:
            print(f"    {min(i + bs, len(isic_ids))}/{len(isic_ids)} ({time.time() - t0:.1f}s)", flush=True)
    return np.vstack(out).astype(np.float32)


def prepare_extra_embeddings():
    raw, ids = official_meta()
    known_raw = pd.read_csv(
        next(p for p in (ROOT / "data/training_input.csv", ROOT / "data/supplements/training_input.csv") if p.is_file()),
        dtype={"lesion_id": str, "isic_id": str},
    )
    trainval, _, _ = trainval_and_test(ROOT)
    some = trainval.lesion_id.tolist()[::550]  # ~9 known lesions for exact transform verification

    # 1. DINOv3 ViT-B/16 (CLS token, 256px)
    if not (WORK / "features" / "emb_dinov3b_derm.npz").is_file():
        print("[1/2] Loading DINOv3 ViT-B/16...", flush=True)
        m3 = timm.create_model("hf_hub:timm/vit_base_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).eval()
        tf3 = timm.data.create_transform(**timm.data.resolve_model_data_config(m3), is_training=False)
        for name, kind in (("emb_dinov3b_clin", "clinical"), ("emb_dinov3b_derm", "dermoscop")):
            fid, fX = load_feature(ROOT, name)
            stored = fX[pd.Index(fid).get_indexer(some)]
            again = _embed_batch(m3, tf3, ROOT / "data" / "images", _pick(known_raw, kind, some), use_cls_token=True, bs=16)
            cos = (stored * again).sum(1) / np.linalg.norm(stored, axis=1) / np.linalg.norm(again, axis=1)
            assert cos.min() > 0.9999, f"{name} mismatch: min_cos={cos.min()}"
            print(f"  CHECK {name}: min_cos={cos.min():.6f} -> embedding 479 official images...", flush=True)
            new_X = _embed_batch(m3, tf3, IMAGES, _pick(raw, kind, ids), use_cls_token=True, bs=32)
            assert new_X.shape == (479, fX.shape[1]) and np.isfinite(new_X).all()
            np.savez(
                WORK / "features" / f"{name}.npz",
                lesion_id=np.array([*fid, *ids], dtype=str),
                X=np.vstack([fX, new_X]),
                meta=np.asarray(f"{name} + official test lesions"),
            )
    else:
        print("[1/2] DINOv3 official embeddings already present in official_test/work/features/", flush=True)

    # 2. DINOv2 ViT-S/14 (224px bicubic center crop)
    if not (WORK / "features" / "emb_dinov2s_derm.npz").is_file():
        print("[2/2] Loading DINOv2 ViT-S/14...", flush=True)
        m2 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
        tf2 = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        for name, kind in (("emb_dinov2s_clin", "clinical"), ("emb_dinov2s_derm", "dermoscop")):
            fid, fX = load_feature(ROOT, name)
            stored = fX[pd.Index(fid).get_indexer(some)]
            again = _embed_batch(m2, tf2, ROOT / "data" / "images", _pick(known_raw, kind, some), use_cls_token=False, bs=16)
            cos = (stored * again).sum(1) / np.linalg.norm(stored, axis=1) / np.linalg.norm(again, axis=1)
            assert cos.min() > 0.9999, f"{name} mismatch: min_cos={cos.min()}"
            print(f"  CHECK {name}: min_cos={cos.min():.6f} -> embedding 479 official images...", flush=True)
            new_X = _embed_batch(m2, tf2, IMAGES, _pick(raw, kind, ids), use_cls_token=False, bs=32)
            assert new_X.shape == (479, fX.shape[1]) and np.isfinite(new_X).all()
            np.savez(
                WORK / "features" / f"{name}.npz",
                lesion_id=np.array([*fid, *ids], dtype=str),
                X=np.vstack([fX, new_X]),
                meta=np.asarray(f"{name} + official test lesions"),
            )
    else:
        print("[2/2] DINOv2 official embeddings already present in official_test/work/features/", flush=True)


def run_models_and_submit():
    os.chdir(ROOT)
    # DINOv3 linear probes
    for e in ("islam_dinov3b_lp_clin_01", "islam_dinov3b_lp_derm_01"):
        if not (WORK / "predictions" / e / "test.csv").is_file():
            concat_fusion.run(f"configs/{e}.yaml", WORK)

    # All 9 Pillar-1 rare_geometry models
    rg_models = [
        "islam_vmf_omake_01",
        "islam_vmf_dinov3_01",
        "islam_vmf_dinov2_01",
        "islam_kde_omake_01",
        "islam_kde_omake_tuk_01",
        "islam_kde_joint_01",
        "islam_wlr_omake_tab_01",
        "islam_wlr_all_bal_01",
        "islam_zslse_omake_clin_01",
    ]
    for e in rg_models:
        if not (WORK / "predictions" / e / "test.csv").is_file():
            rare_geometry.run(f"configs/{e}.yaml", WORK)

    # Verify all 16 base models match saved project predictions on OOF and 786 internal test!
    cfg = load_config("configs/islam_chain_pb_01.yaml")
    print("\nCHECK base models against saved project predictions (max abs diff):", flush=True)
    for e in (*cfg["base_models"], "islam_zslse_omake_clin_01"):
        diffs = {}
        for which in ("oof", "test"):
            old = read_predictions(ROOT, e, which).set_index("lesion_id")
            now = read_predictions(WORK, e, which).set_index("lesion_id").loc[old.index]
            diffs[which] = float(np.abs(old.to_numpy() - now.to_numpy()).max())
        print(f"  {e:28s} oof={diffs['oof']:.6f}  internal_test={diffs['test']:.6f}", flush=True)

    # Run raw Chain-Rule posterior on WORK, then solve ExactPB ONLY on the 479 official lesions!
    # (Using macro_f1_opt on raw first ensures ExactPB solves at the exact official batch size N=479!)
    macro_f1_opt.run("configs/islam_chain_raw_01.yaml", WORK)

    _, ids = official_meta()
    trainval, y, _ = trainval_and_test(WORK)
    P_off_raw = (
        read_predictions(WORK, "islam_chain_raw_01", "test")
        .set_index("lesion_id")
        .loc[ids, list(CLASSES)]
        .to_numpy()
    )
    a_off, d_off, ef1_off = macro_f1_opt.solve_exact_pb_macro_f1(P_off_raw)
    V_off = macro_f1_opt.apply_exact_monotone(P_off_raw, a_off, d_off)

    out = OFF / "submission_chain_pb_01.csv"
    frame = pd.DataFrame(V_off, columns=list(CLASSES))
    frame.insert(0, "lesion_id", ids)
    frame.to_csv(out, index=False, float_format="%.6f")

    back = pd.read_csv(out, dtype={"lesion_id": str})
    W = back[list(CLASSES)].to_numpy()
    assert list(back.columns) == ["lesion_id", *CLASSES] and len(back) == 479 and back.lesion_id.is_unique
    assert set(back.lesion_id) == set(ids) and np.isfinite(W).all() and W.min() >= 0 and W.max() <= 1
    assert ((W >= 0.5) == (V_off >= 0.5)).all(), "rounding changed a 0.5 decision"
    assert (W.argmax(1) == V_off.argmax(1)).all(), "rounding changed an argmax decision"

    print(f"\nWROTE OFFICIAL SUBMISSION: {out}  (rows={len(back)}, expected_macro_f1={ef1_off:.4f})", flush=True)
    share = pd.DataFrame(
        {
            "official_argmax_%": 100.0 * np.bincount(W.argmax(1), minlength=len(CLASSES)) / len(W),
            "official_d05_%": 100.0 * (W >= 0.5).mean(0),
            "official_d05_n": (W >= 0.5).sum(0),
            "training_%": 100.0 * np.bincount(y, minlength=len(CLASSES)) / len(y),
        },
        index=list(CLASSES),
    )
    print(share.round(2).to_string(), flush=True)


if __name__ == "__main__":
    prepare_extra_embeddings()
    run_models_and_submit()
