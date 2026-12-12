"""src/emb/finetune.py - fine-tuning ResNet-50 (Raid). Une modalite (clin|derm) a la fois.
Sorties: predictions/raid_ft_resnet50_<mod>_01/{oof,test}.csv, checkpoints/ft_<mod>_f<k>.pt
oof.csv = uniquement les folds lances; test.csv = moyenne des modeles de fold."""
import argparse, os
import numpy as np, pandas as pd, timm, torch, torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torchvision.transforms import v2

CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
SEED, S = 42, 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def load_all(paths):
    def f(p): return np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.BICUBIC))
    with ThreadPoolExecutor(8) as ex: arr = list(ex.map(f, paths))
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()  # uint8

class DS(torch.utils.data.Dataset):
    def __init__(self, X, y, train):
        self.X, self.y = X, y
        self.aug = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                               v2.RandomRotation(20), v2.ColorJitter(0.2, 0.2, 0.2, 0.02)]) if train else None
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = self.X[i]
        if self.aug is not None: x = self.aug(x)
        return x, self.y[i]

def norm(x, dev): return ((x.to(dev).float() / 255) - MEAN.to(dev)) / STD.to(dev)

@torch.no_grad()
def predict(m, X, dev, bs=128):
    m.eval(); out = []
    for k in range(0, len(X), bs):
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out.append(torch.softmax(m(norm(X[k:k + bs], dev)).float(), 1).cpu().numpy())
    return np.concatenate(out)

def run_phase(m, params, lr, epochs, dl, lossf, dev, tag):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    for ep in range(epochs):
        m.train(); tot = n = 0
        for x, y in dl:
            x, y = norm(x, dev), y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = lossf(m(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        print(f"  [{tag}] epoch {ep+1}/{epochs} loss={tot/n:.4f}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--mod", required=True, choices=["clin", "derm"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--head_epochs", type=int, default=3)
    ap.add_argument("--ft_epochs", type=int, default=7)
    ap.add_argument("--bs", type=int, default=32)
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
    y = torch.tensor(split["label"].map({c: i for i, c in enumerate(CLASSES)}).values, dtype=torch.long)
    tv = (split["set"] == "trainval").values
    te = np.where(split["set"] == "test")[0]
    fold = split["fold"].values
    ids = split["lesion_id"].values

    oof = np.zeros((len(split), len(CLASSES)), dtype=np.float32)
    done = np.zeros(len(split), bool)
    P_test = []
    os.makedirs("checkpoints", exist_ok=True)
    for f in a.folds:
        print(f"===== fold {f}")
        tr = np.where(tv & (fold != f))[0]
        va = np.where(tv & (fold == f))[0]
        cnt = np.bincount(y[tr].numpy(), minlength=len(CLASSES)).astype(float)
        w = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float32).to(dev)
        lossf = nn.CrossEntropyLoss(weight=w)
        dl = torch.utils.data.DataLoader(DS(X[tr], y[tr], True), batch_size=a.bs, shuffle=True,
                                         num_workers=2, drop_last=True)
        m = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=len(CLASSES)).to(dev)
        for p in m.parameters(): p.requires_grad = False
        for p in m.fc.parameters(): p.requires_grad = True
        run_phase(m, m.fc.parameters(), 1e-3, a.head_epochs, dl, lossf, dev, "tete")
        for p in m.layer4.parameters(): p.requires_grad = True
        run_phase(m, list(m.layer4.parameters()) + list(m.fc.parameters()), 1e-4, a.ft_epochs, dl, lossf, dev, "layer4")
        oof[va] = predict(m, X[va], dev); done[va] = True
        P_test.append(predict(m, X[te], dev))
        torch.save(m.state_dict(), f"checkpoints/ft_{a.mod}_f{f}.pt")
        print(f"  acc fold {f}: {(oof[va].argmax(1) == y[va].numpy()).mean():.3f}")

    d = f"predictions/raid_ft_resnet50_{a.mod}_01"
    os.makedirs(d, exist_ok=True)
    pd.concat([pd.DataFrame({"lesion_id": ids[done]}), pd.DataFrame(oof[done], columns=CLASSES)], axis=1).to_csv(f"{d}/oof.csv", index=False)
    pd.concat([pd.DataFrame({"lesion_id": ids[te]}), pd.DataFrame(np.mean(P_test, 0), columns=CLASSES)], axis=1).to_csv(f"{d}/test.csv", index=False)
    print("ecrit:", d, "| oof", int(done.sum()), "| test", len(te), "| folds", a.folds)

if __name__ == "__main__":
    main()
