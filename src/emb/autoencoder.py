"""src/emb/autoencoder.py - petit autoencodeur convolutionnel (Raid).
Entraine sur trainval seulement, SANS labels. Sorties:
  features/emb_ae_<clin|derm>.npz, checkpoints/ae_<mod>.pt, report/figures/fig_5_ae_recon_<mod>.png
"""
import argparse, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

SEED, S = 42, 128

class AE(nn.Module):
    def __init__(self, z=128):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.enc = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256))   # 128 -> 8
        self.fc_e = nn.Linear(256 * 8 * 8, z)
        self.fc_d = nn.Linear(z, 256 * 8 * 8)
        self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
    def encode(self, x): return self.fc_e(self.enc(x).flatten(1))
    def forward(self, x):
        z = self.encode(x)
        return self.dec(self.fc_d(z).view(-1, 256, 8, 8)), z

def load_all(paths):
    def f(p): return np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.BILINEAR))
    with ThreadPoolExecutor(8) as ex: arr = list(ex.map(f, paths))
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,S,S

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--mod", required=True, choices=["clin", "derm"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--pairs", default="splits/pairs.csv")
    ap.add_argument("--split", default="splits/split_v1.csv")
    a = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)

    index = {os.path.splitext(f)[0]: os.path.join(r, f)
             for r, _, fs in os.walk(a.images) for f in fs if f.lower().endswith(".jpg")}
    split = pd.read_csv(a.split)
    pairs = pd.read_csv(a.pairs).set_index("lesion_id").loc[split["lesion_id"]].reset_index()
    col = "isic_clin" if a.mod == "clin" else "isic_derm"
    X = load_all([index[i] for i in pairs[col]]); print("images:", tuple(X.shape))
    tv = np.where((split["set"] == "trainval").values)[0]          # entrainement: trainval SEULEMENT

    m = AE().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); lossf = nn.MSELoss()
    for ep in range(a.epochs):
        m.train(); perm = np.random.permutation(tv); tot = 0
        for k in range(0, len(perm), a.bs):
            x = X[perm[k:k + a.bs]].to(dev).float() / 255
            r, _ = m(x); loss = lossf(r, x)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(x)
        print(f"epoch {ep+1}/{a.epochs} loss={tot/len(tv):.5f}", flush=True)

    m.eval(); Z = []
    with torch.no_grad():
        for k in range(0, len(X), 256):
            Z.append(m.encode(X[k:k + 256].to(dev).float() / 255).cpu().numpy())
    Z = np.concatenate(Z).astype(np.float32)
    os.makedirs("features", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("report/figures", exist_ok=True)
    np.savez(f"features/emb_ae_{a.mod}.npz", lesion_id=pairs["lesion_id"].astype(str).values, X=Z,
             meta=f"conv AE 128-d latent; {a.mod}; 128px; trained on trainval, no labels")
    torch.save(m.state_dict(), f"checkpoints/ae_{a.mod}.pt")
    print("features/emb_ae_%s.npz" % a.mod, Z.shape)

    # figure de reconstruction (8 images de trainval)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    idx = np.random.RandomState(SEED).choice(tv, 8, replace=False)
    x = X[idx].to(dev).float() / 255
    with torch.no_grad(): r, _ = m(x)
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
    for j in range(8):
        ax[0, j].imshow(x[j].cpu().permute(1, 2, 0)); ax[1, j].imshow(r[j].cpu().permute(1, 2, 0))
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].set_title("original", loc="left"); ax[1, 0].set_title("reconstruction", loc="left")
    plt.tight_layout(); plt.savefig(f"report/figures/fig_5_ae_recon_{a.mod}.png", dpi=300)

if __name__ == "__main__":
    main()
