"""Build the photo pack of the online demo: every internal-test lesion + its 5 CBIR neighbours (both views).

Usage (from the milk10k_demo folder, with your full MILK10k images folder):
    python make_image_pack.py "C:\\path\\to\\MILK10k_pr\\images"

Writes small JPEGs (256 px, quality 85) to data/images/. Images already there (the 22 demo cases at 512 px) are kept.
"""
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

SIZE, QUALITY = 256, 85
HERE = Path(__file__).parent
OUT = HERE / "data" / "images"


def main(src):
    src = Path(src)
    if not src.is_dir():
        sys.exit(f"folder not found: {src}")
    pred = pd.read_csv(HERE / "data" / "demo_predictions.csv")
    neigh = pd.read_csv(HERE / "data" / "demo_neighbours.csv")
    need = set(pred.isic_clin) | set(pred.isic_derm) | set(neigh.neighbour_isic_clin) | set(neigh.neighbour_isic_derm)

    index = {}                                   # works for a flat folder or nested sub-folders
    for root, _, files in os.walk(src):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".jpg", ".jpeg", ".png") and stem in need:
                index.setdefault(stem, Path(root) / f)

    OUT.mkdir(parents=True, exist_ok=True)
    done = kept = 0
    missing = sorted(need - set(index))
    for i, isic in enumerate(sorted(index), 1):
        dst = OUT / f"{isic}.jpg"
        if dst.exists():
            kept += 1
            continue
        with Image.open(index[isic]) as im:
            im = im.convert("RGB")
            im.thumbnail((SIZE, SIZE))
            im.save(dst, quality=QUALITY, optimize=True)
        done += 1
        if i % 500 == 0:
            print(f"  {i}/{len(index)} images")
    size_mb = sum(p.stat().st_size for p in OUT.glob("*.jpg")) / 1e6
    print(f"needed {len(need)} | written {done} | already there {kept} | missing {len(missing)}")
    print(f"data/images now holds {len(list(OUT.glob('*.jpg')))} images, {size_mb:.0f} MB")
    if missing:
        print("missing examples:", missing[:5])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('usage: python make_image_pack.py "path/to/MILK10k_pr/images"')
    main(sys.argv[1])
