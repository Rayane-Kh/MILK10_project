"""src/emb/extract.py - embeddings gelés (Raid). Sortie: features/emb_<model>_<clin|derm|both>.npz"""
import argparse, hashlib, os
import numpy as np, pandas as pd, timm, torch
from PIL import Image
from timm.data import create_transform, resolve_data_config
from torch.utils.data import DataLoader, Dataset

SEED = 42
MODELS = {
    "dinov2s": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),  # 384 dims
    "dinov2b": ("vit_base_patch14_dinov2.lvd142m", {"img_size": 224}),   # 768 dims
    "resnet50": ("resnet50.a1_in1k", {}),                                 # 2048 dims
}

class ImgDS(Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))

@torch.no_grad()
def embed(model, paths, tf, device, bs, workers):
    dl = DataLoader(ImgDS(paths, tf), batch_size=bs, num_workers=workers, pin_memory=True)
    out = []
    for k, x in enumerate(dl):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = model(x)
        out.append(f.float().cpu().numpy())
        if k % 20 == 0: print(f"  batch {k}/{len(dl)}", flush=True)
    return np.concatenate(out).astype(np.float32)

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--images", required=True)
    ap.add_argument("--pairs", default="splits/pairs.csv")
    ap.add_argument("--split", default="splits/split_v1.csv")
    ap.add_argument("--out", default="features")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tname, kw = MODELS[a.model]
    model = timm.create_model(tname, pretrained=True, num_classes=0, **kw).eval().to(device)
    # DINOv2 : on force 224 px (sinon timm propose 518)
    over = {"input_size": (3, 224, 224)} if a.model.startswith("dinov2") else {}
    cfg = resolve_data_config(over, model=model)
    tf = create_transform(**cfg, is_training=False)  # resize + normalize, sans augmentation
    print("model", tname, "cfg", cfg)

    # index de TOUTES les images, quel que soit le sous-dossier
    index = {os.path.splitext(f)[0]: os.path.join(r, f)
             for r, _, fs in os.walk(a.images) for f in fs if f.lower().endswith(".jpg")}
    print("images trouvees:", len(index))
    assert len(index) > 0, f"aucune image sous {a.images}"

    split = pd.read_csv(a.split)
    pairs = pd.read_csv(a.pairs).set_index("lesion_id").loc[split["lesion_id"]].reset_index()
    assert len(pairs) == 5240, len(pairs)
    ids = pairs["lesion_id"].astype(str).values

    os.makedirs(a.out, exist_ok=True)
    feats = {}
    for mod, col in (("clin", "isic_clin"), ("derm", "isic_derm")):
        missing = [i for i in pairs[col] if i not in index]
        assert not missing, f"{len(missing)} images manquantes, ex: {missing[:3]}"
        paths = [index[i] for i in pairs[col]]
        print("extraction", mod)
        feats[mod] = embed(model, paths, tf, device, a.bs, a.workers)
    feats["both"] = np.concatenate([feats["clin"], feats["derm"]], axis=1)

    for mod, X in feats.items():
        assert np.isfinite(X).all()
        f = os.path.join(a.out, f"emb_{a.model}_{mod}.npz")
        np.savez(f, lesion_id=ids, X=X.astype(np.float32),
                 meta=f"{tname}; {mod}; 224px; no aug; frozen")
        print(f"{os.path.basename(f)} shape={X.shape} size={os.path.getsize(f)/1e6:.1f}MB md5={md5(f)}")

if __name__ == "__main__":
    main()
