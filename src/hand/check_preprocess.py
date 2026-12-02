"""Step 1 - visual check of the preprocessing on 20 trainval lesions.

Saves, for each modality, a grid  (rows = lesions, columns = variants):
    report/figures/fig_4_preprocess_clin.png
    report/figures/fig_4_preprocess_derm.png
and prints the share of pixels treated as hair for every lesion.

    python -m src.hand.check_preprocess
    python -m src.hand.check_preprocess --n 20 --dpi 300
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.io import load_image, load_pairs, load_split
from src.common.seed import seed_everything
from src.hand.preprocess import VARIANTS, load_cfg, remove_hair, resize_and_crop, preprocess_image


def pick_lesions(repo_root: str, n: int, seed: int):
    split = load_split(repo_root)  # trainval only
    parts = [g.sample(min(2, len(g)), random_state=seed) for _, g in split.groupby("label")]
    import pandas as pd

    sel = pd.concat(parts).sample(frac=1, random_state=seed).head(n)
    return sel.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default="configs/khelfa_hand_preprocess.yaml")
    ap.add_argument("--out-dir", default="report/figures")
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()

    cfg = load_cfg(a.config if Path(a.config).is_file() else None)
    seed_everything(cfg["seed"])
    pairs = load_pairs(a.repo_root).set_index("lesion_id")
    sel = pick_lesions(a.repo_root, a.n, cfg["seed"])
    out_dir = Path(a.repo_root) / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    names = list(VARIANTS)
    hair_stats = []
    for mod, col in (("clin", "isic_clin"), ("derm", "isic_derm")):
        fig, axes = plt.subplots(len(sel), len(names), figsize=(1.6 * len(names), 1.6 * len(sel) + 0.4))
        axes = np.atleast_2d(axes)
        for r, row in sel.iterrows():
            isic_id = pairs.loc[row["lesion_id"], col]
            img = load_image(isic_id, a.data_root)
            base = resize_and_crop(img, cfg["resize"], cfg["crop"])
            _, frac = remove_hair(base, **cfg["hair"])
            hair_stats.append((row["lesion_id"], mod, frac))
            for c, v in enumerate(names):
                h, cc = VARIANTS[v]
                axes[r, c].imshow(preprocess_image(img, hair=h, cc=cc, cfg=cfg))
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(v, fontsize=8)
            axes[r, 0].set_ylabel(row["label"], fontsize=6, rotation=0, labelpad=18, va="center")
        fig.tight_layout()
        out = out_dir / f"fig_4_preprocess_{mod}.png"
        fig.savefig(out, dpi=a.dpi)
        plt.close(fig)
        print("saved", out)

    print("\nhair-mask fraction (share of pixels inpainted):")
    for lid, mod, frac in hair_stats:
        print(f"  {lid}  {mod:<4}  {frac:6.2%}")
    fr = np.array([f for _, _, f in hair_stats])
    print(f"\nmean={fr.mean():.2%}  max={fr.max():.2%}")


if __name__ == "__main__":
    main()
