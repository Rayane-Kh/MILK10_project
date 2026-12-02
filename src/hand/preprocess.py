"""Step 1 - preprocessing for the handcrafted-descriptor baseline.

Pipeline (no label-dependent operation anywhere):
    load RGB -> resize 256x256 -> center crop 224x224
             -> [optional] hair removal -> [optional] color constancy (Shades of Gray)

Variants:  base | hair | cc | hair_cc

CLI:
    python -m src.hand.preprocess --variant base
    python -m src.hand.preprocess --variant hair_cc --workers 4
    python -m src.hand.preprocess --variant base --limit 50      # quick test
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from src.common.io import load_image, load_pairs
from src.common.seed import seed_everything

VARIANTS: Dict[str, Tuple[bool, bool]] = {
    "base": (False, False),
    "hair": (True, False),
    "cc": (False, True),
    "hair_cc": (True, True),
}

DEFAULT_CFG = {
    "seed": 42,
    "resize": 256,
    "crop": 224,
    "hair": {"kernel_size": 9, "threshold": 10, "dilate": 3, "inpaint_radius": 1},
    "color_constancy": {"p": 6},
    "paths": {"cache_root": "data/cache/hand"},
}


def load_cfg(path: Optional[str] = None) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
    if path:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def resize_and_crop(img: Image.Image, resize: int = 256, crop: int = 224) -> np.ndarray:
    img = img.convert("RGB").resize((resize, resize), Image.LANCZOS)
    left = (resize - crop) // 2
    img = img.crop((left, left, left + crop, left + crop))
    return np.asarray(img, dtype=np.uint8)


def remove_hair(
    arr: np.ndarray,
    kernel_size: int = 9,
    threshold: int = 10,
    dilate: int = 3,
    inpaint_radius: int = 1,
) -> Tuple[np.ndarray, float]:
    """DullRazor-like hair removal (black-hat + inpainting). Returns (image, masked fraction)."""
    import cv2

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    if dilate and dilate > 1:
        mask = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))
    out = cv2.inpaint(arr, mask, inpaint_radius, cv2.INPAINT_TELEA)
    return out, float(mask.mean() / 255.0)


def shades_of_gray(arr: np.ndarray, p: int = 6) -> np.ndarray:
    """Color constancy: Shades of Gray (Minkowski p-norm illuminant estimate)."""
    x = arr.astype(np.float64)
    illum = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)
    illum = np.maximum(illum, 1e-6)
    gain = illum.mean() / illum
    return np.clip(x * gain, 0, 255).astype(np.uint8)


def preprocess_image(
    img: Image.Image,
    hair: bool = False,
    cc: bool = False,
    cfg: Optional[dict] = None,
) -> np.ndarray:
    cfg = cfg or DEFAULT_CFG
    arr = resize_and_crop(img, cfg["resize"], cfg["crop"])
    if hair:
        arr, _ = remove_hair(arr, **cfg["hair"])
    if cc:
        arr = shades_of_gray(arr, **cfg["color_constancy"])
    return arr


def cache_path(isic_id: str, variant: str, cache_root) -> Path:
    return Path(cache_root) / variant / f"{isic_id}.npy"


def load_processed(
    isic_id: str,
    variant: str = "base",
    data_root=None,
    cache_root="data/cache/hand",
    cfg: Optional[dict] = None,
    use_cache: bool = True,
) -> np.ndarray:
    """Return the (224, 224, 3) uint8 processed image; read from cache when available."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}; choose from {list(VARIANTS)}")
    path = cache_path(isic_id, variant, cache_root)
    if use_cache and path.is_file():
        return np.load(path)
    hair, cc = VARIANTS[variant]
    arr = preprocess_image(load_image(isic_id, data_root), hair=hair, cc=cc, cfg=cfg)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
    return arr


def load_lesion(
    lesion_id: str,
    pairs,
    variant: str = "base",
    data_root=None,
    cache_root="data/cache/hand",
    cfg: Optional[dict] = None,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (clinical, dermoscopic) processed arrays for one lesion_id."""
    row = pairs.loc[pairs["lesion_id"] == lesion_id]
    if row.empty:
        raise KeyError(f"lesion_id not in pairs.csv: {lesion_id}")
    row = row.iloc[0]
    clin = load_processed(row["isic_clin"], variant, data_root, cache_root, cfg, use_cache)
    derm = load_processed(row["isic_derm"], variant, data_root, cache_root, cfg, use_cache)
    return clin, derm


def _job(args) -> str:
    isic_id, variant, data_root, cache_root, cfg, overwrite = args
    path = cache_path(isic_id, variant, cache_root)
    if path.is_file() and not overwrite:
        return "skipped"
    if path.is_file():
        path.unlink()
    load_processed(isic_id, variant, data_root, cache_root, cfg, use_cache=True)
    return "done"


def process_all(
    variant: str,
    repo_root: str = ".",
    data_root=None,
    cache_root: Optional[str] = None,
    cfg: Optional[dict] = None,
    workers: int = 1,
    limit: Optional[int] = None,
    overwrite: bool = False,
) -> None:
    cfg = cfg or DEFAULT_CFG
    cache_root = cache_root or str(Path(repo_root) / cfg["paths"]["cache_root"])
    pairs = load_pairs(repo_root)  # all 5,240 lesions, no labels needed
    if limit:
        pairs = pairs.head(limit)
    ids = list(pairs["isic_clin"]) + list(pairs["isic_derm"])
    dr = str(data_root) if data_root else None
    jobs = [(i, variant, dr, cache_root, cfg, overwrite) for i in ids]

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731

    if workers <= 1:
        results = [_job(j) for j in tqdm(jobs, desc=f"preprocess[{variant}]")]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(tqdm(ex.map(_job, jobs, chunksize=16), total=len(jobs), desc=f"preprocess[{variant}]"))
    print(f"variant={variant}  images={len(ids)}  done={results.count('done')}  skipped={results.count('skipped')}")
    print(f"cache: {Path(cache_root) / variant}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="base", choices=list(VARIANTS) + ["all"])
    ap.add_argument("--config", default="configs/khelfa_hand_preprocess.yaml")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--data-root", default=None, help="MILK10k folder (or set MILK10K_DATA_ROOT)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N lesions")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = load_cfg(a.config if Path(a.config).is_file() else None)
    seed_everything(cfg["seed"])
    variants = list(VARIANTS) if a.variant == "all" else [a.variant]
    for v in variants:
        process_all(v, a.repo_root, a.data_root, None, cfg, a.workers, a.limit, a.overwrite)


if __name__ == "__main__":
    main()
