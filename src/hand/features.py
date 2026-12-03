"""Step 2 - handcrafted descriptors  ->  features/hand_<desc>_<mod>.npz

Per image (224x224 processed crop):
    color   : RGB/HSV/Lab histograms (8 bins/channel) + mean/std per channel      -> 90 dims
    texture : uniform LBP (P=8,R=1) 10 + GLCM (4 props x 4 angles) 16 + HOG 324    -> 350 dims
    shape   : optional (Otsu mask: area ratio, compactness, solidity, eccentricity,
              left-right / up-down asymmetry)                                       -> 6 dims
Descriptor sets: color | texture | all (= color + texture) | shape | allshape
Modalities     : clin | derm | both (= clin and derm concatenated)

File format (contract): arrays  lesion_id (same order as splits/split_v1.csv),  X float32 (N x D),  meta str.

    python -m src.hand.features --variant base --workers 4
    python -m src.hand.features --variant base --workers 4 --with-shape
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from src.common.io import load_pairs
from src.common.seed import seed_everything
from src.hand.preprocess import load_cfg, load_processed

BINS = 8
GLCM_LEVELS = 32
HOG_SIZE = 128
HOG_CELL = 32

SETS: Dict[str, List[str]] = {
    "color": ["color"],
    "texture": ["texture"],
    "all": ["color", "texture"],
    "shape": ["shape"],
    "allshape": ["color", "texture", "shape"],
}
MODS = ("clin", "derm", "both")


# ----------------------------------------------------------------------------- descriptors
def color_features(arr: np.ndarray, bins: int = BINS) -> np.ndarray:
    spaces = [
        ("rgb", arr),
        ("hsv", cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)),
        ("lab", cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)),
    ]
    hists, stats = [], []
    for name, img in spaces:
        for c in range(3):
            ch = img[..., c]
            hi = 180 if (name == "hsv" and c == 0) else 256
            h, _ = np.histogram(ch, bins=bins, range=(0, hi))
            hists.append(h / ch.size)
            stats += [ch.mean() / hi, ch.std() / hi]
    return np.concatenate(hists + [np.array(stats)]).astype(np.float32)


def texture_features(arr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # LBP uniform, P=8, R=1  -> 10 bins
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_h, _ = np.histogram(lbp, bins=np.arange(0, 11))
    lbp_h = lbp_h / lbp.size
    # GLCM: 4 angles x 4 properties
    q = (gray // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    props = [graycoprops(glcm, p)[0, :] for p in ("contrast", "homogeneity", "energy", "correlation")]
    props[0] = props[0] / float((GLCM_LEVELS - 1) ** 2)
    glcm_f = np.concatenate(props)
    # HOG on a downsized grayscale image (large cells -> few hundred dims)
    small = cv2.resize(gray, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)
    hog_f = hog(small, orientations=9, pixels_per_cell=(HOG_CELL, HOG_CELL),
                cells_per_block=(2, 2), feature_vector=True)
    return np.concatenate([lbp_h, glcm_f, hog_f]).astype(np.float32)


def shape_features(arr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zeros = np.zeros(6, dtype=np.float32)
    if not cnts:
        return zeros
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 10:
        return zeros
    h, w = mask.shape
    per = cv2.arcLength(c, True)
    harea = cv2.contourArea(cv2.convexHull(c))
    solidity = area / harea if harea > 0 else 0.0
    compact = per ** 2 / (4 * np.pi * area)
    ecc = 0.0
    if len(c) >= 5:
        (_, (d1, d2), _) = cv2.fitEllipse(c)
        a, b = max(d1, d2), max(min(d1, d2), 1e-6)
        ecc = float(np.sqrt(max(0.0, 1 - (b / a) ** 2)))
    m = np.zeros_like(mask)
    cv2.drawContours(m, [c], -1, 255, -1)
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    s = np.roll(np.roll(m > 0, h // 2 - cy, axis=0), w // 2 - cx, axis=1)

    def iou(a_, b_):
        u = np.logical_or(a_, b_).sum()
        return np.logical_and(a_, b_).sum() / u if u else 1.0

    asym_lr = 1 - iou(s, s[:, ::-1])
    asym_ud = 1 - iou(s, s[::-1, :])
    return np.array([area / (h * w), compact, solidity, ecc, asym_lr, asym_ud], dtype=np.float32)


def image_blocks(arr: np.ndarray, with_shape: bool = False) -> Dict[str, np.ndarray]:
    out = {"color": color_features(arr), "texture": texture_features(arr)}
    if with_shape:
        out["shape"] = shape_features(arr)
    return out


def block_dims() -> Dict[str, int]:
    arr = (np.random.default_rng(0).random((224, 224, 3)) * 255).astype(np.uint8)
    t = texture_features(arr)
    return {"color": len(color_features(arr)), "lbp": 10, "glcm": 16,
            "hog": len(t) - 26, "texture": len(t), "shape": 6}


# ----------------------------------------------------------------------------- IO helpers
def all_lesion_ids(repo_root: str = ".") -> List[str]:
    """Lesion ids in split_v1.csv order (ids only, no labels are read)."""
    ids = pd.read_csv(Path(repo_root) / "splits" / "split_v1.csv", usecols=["lesion_id"], dtype=str)
    return ids["lesion_id"].tolist()


def load_features(name: str, repo_root: str = ".") -> Tuple[np.ndarray, np.ndarray]:
    name = name[:-4] if name.endswith(".npz") else name
    path = Path(repo_root) / "features" / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        return d["lesion_id"].astype(str), d["X"]


def _tag(desc: str, variant: str) -> str:
    return desc if variant == "base" else f"{desc}-{variant.replace('_', '')}"


def _extract(args):
    isic_id, variant, data_root, cache_root, cfg, with_shape = args
    arr = load_processed(isic_id, variant, data_root, cache_root, cfg, use_cache=True)
    return isic_id, image_blocks(arr, with_shape)


def build_features(
    repo_root: str = ".",
    data_root=None,
    variant: str = "base",
    sets: Optional[List[str]] = None,
    with_shape: bool = False,
    workers: int = 1,
    cfg: Optional[dict] = None,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> List[Path]:
    cfg = cfg or load_cfg(None)
    sets = sets or ["color", "texture", "all"] + (["shape", "allshape"] if with_shape else [])
    if any("shape" in SETS[s] for s in sets):
        with_shape = True
    ids = all_lesion_ids(repo_root)
    if limit:
        ids = ids[:limit]
        print(f"WARNING: --limit {limit}: files will NOT cover all lesions (test only).")
    pairs = load_pairs(repo_root).set_index("lesion_id").reindex(ids)
    if pairs["isic_clin"].isna().any():
        raise ValueError("Some lesion_ids of split_v1.csv are missing in pairs.csv")
    clin_ids, derm_ids = pairs["isic_clin"].tolist(), pairs["isic_derm"].tolist()
    unique = sorted(set(clin_ids) | set(derm_ids))
    cache_root = str(Path(repo_root) / cfg["paths"]["cache_root"])
    dr = str(data_root) if data_root else None
    jobs = [(i, variant, dr, cache_root, cfg, with_shape) for i in unique]

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731
    if workers <= 1:
        res = dict(_extract(j) for j in tqdm(jobs, desc="descriptors"))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = dict(tqdm(ex.map(_extract, jobs, chunksize=16), total=len(jobs), desc="descriptors"))

    blocks = ["color", "texture"] + (["shape"] if with_shape else [])
    Mc = {b: np.stack([res[i][b] for i in clin_ids]) for b in blocks}
    Md = {b: np.stack([res[i][b] for i in derm_ids]) for b in blocks}

    out_dir = Path(repo_root) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for desc in sets:
        use = SETS[desc]
        xc = np.hstack([Mc[b] for b in use])
        xd = np.hstack([Md[b] for b in use])
        for mod, X in (("clin", xc), ("derm", xd), ("both", np.hstack([xc, xd]))):
            X = X.astype(np.float32)
            if not np.isfinite(X).all():
                raise ValueError(f"Non-finite values in {desc}/{mod}")
            meta = (f"desc={desc};mod={mod};variant={variant};dim={X.shape[1]};bins={BINS};"
                    f"lbp=P8R1u;glcm=L{GLCM_LEVELS}x4ang;hog={HOG_SIZE}/c{HOG_CELL};seed=42")
            path = out_dir / f"hand_{_tag(desc, variant)}_{mod}.npz"
            np.savez_compressed(path, lesion_id=np.array(ids), X=X, meta=np.array(meta))
            written.append(path)
            if verbose:
                print(f"saved {path}  shape={X.shape}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="base", choices=["base", "hair", "cc", "hair_cc"])
    ap.add_argument("--sets", nargs="*", default=None, choices=list(SETS))
    ap.add_argument("--with-shape", action="store_true")
    ap.add_argument("--config", default="configs/khelfa_hand_preprocess.yaml")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = load_cfg(a.config if Path(a.config).is_file() else None)
    seed_everything(cfg["seed"])
    build_features(a.repo_root, a.data_root, a.variant, a.sets, a.with_shape, a.workers, cfg, a.limit)


if __name__ == "__main__":
    main()
