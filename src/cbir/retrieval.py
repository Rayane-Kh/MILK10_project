import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from sklearn.neighbors import NearestNeighbors

WORK_DIR = "/kaggle/working"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Charger les embeddings DINOv2 déjà extraits et la galerie
emb_dinov2 = np.load(os.path.join(WORK_DIR, "emb_dinov2s_both.npz"))["embeddings"].astype(np.float32)
gallery_df = pd.read_csv(os.path.join(WORK_DIR, "gallery_metadata.csv"))
print(f"DINOv2 chargé : {emb_dinov2.shape}")

# 2. Extraire ResNet-50 sur les mêmes images (pour la comparaison)
resnet_path = os.path.join(WORK_DIR, "emb_resnet50.npz")
if os.path.exists(resnet_path):
    emb_resnet = np.load(resnet_path)["embeddings"].astype(np.float32)
else:
    print("Extraction ResNet-50 en cours...")
    weights = models.ResNet50_Weights.DEFAULT
    base = models.resnet50(weights=weights)
    resnet = torch.nn.Sequential(*list(base.children())[:-1]).to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    feats = []
    with torch.no_grad():
        for start in range(0, len(gallery_df), 64):
            paths = gallery_df["image_path"].iloc[start:start + 64]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths]).to(device)
            out = F.normalize(resnet(imgs).flatten(1), p=2, dim=1)
            feats.append(out.cpu().numpy())
    emb_resnet = np.vstack(feats).astype(np.float32)
    np.savez_compressed(resnet_path, embeddings=emb_resnet, ids=gallery_df["isic_id"].values, backbone="resnet50")
    print(f"ResNet-50 sauvegardé : {emb_resnet.shape}")

# 3. Évaluation identique (même requêtes, même similarité cosinus, exclusion du même lesion_id)
def evaluate_cbir(embeddings, df, query_indices, label_col="diagnosis_3", ks=(1, 5, 10)):
    knn = NearestNeighbors(n_neighbors=30, metric="cosine", algorithm="brute", n_jobs=-1)
    knn.fit(embeddings)
    _, indices = knn.kneighbors(embeddings[query_indices])

    labels_all = df[label_col].values
    lesions_all = df["lesion_id"].values if "lesion_id" in df.columns else None

    p_at_k = {k: [] for k in ks}
    ap_list = []

    for i, q_idx in enumerate(query_indices):
        q_label = labels_all[q_idx]
        q_lesion = lesions_all[q_idx] if lesions_all is not None else None

        filtered = []
        for n_idx in indices[i]:
            if n_idx == q_idx:
                continue
            if lesions_all is not None and pd.notna(q_lesion) and lesions_all[n_idx] == q_lesion:
                continue
            filtered.append(n_idx)
            if len(filtered) == max(ks):
                break

        hits = (labels_all[filtered] == q_label).astype(np.float32)
        for k in ks:
            p_at_k[k].append(hits[:k].mean())

        hits_10 = hits[:10]
        if hits_10.sum() > 0:
            prec_i = np.cumsum(hits_10) / np.arange(1, len(hits_10) + 1)
            ap_list.append((prec_i * hits_10).sum() / hits_10.sum())
        else:
            ap_list.append(0.0)

    return {
        "P@1 (%)": round(float(np.mean(p_at_k[1])) * 100, 2),
        "P@5 (%)": round(float(np.mean(p_at_k[5])) * 100, 2),
        "P@10 (%)": round(float(np.mean(p_at_k[10])) * 100, 2),
        "mAP@10 (%)": round(float(np.mean(ap_list)) * 100, 2),
    }

rng = np.random.default_rng(42)
valid_q = np.where(gallery_df["diagnosis_1"].notna() & gallery_df["diagnosis_3"].notna())[0]
fixed_queries = rng.choice(valid_q, size=min(500, len(valid_q)), replace=False)

rows = []
for target in ["diagnosis_1", "diagnosis_3"]:
    for name, emb in [("ResNet-50 (2048-d)", emb_resnet), ("DINOv2-ViT-S/14 (384-d)", emb_dinov2)]:
        scores = evaluate_cbir(emb, gallery_df, fixed_queries, label_col=target)
        rows.append({"Cible": target, "Modèle": name, "Requêtes": len(fixed_queries), **scores})

results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(WORK_DIR, "resnet_vs_dinov2_comparison.csv"), index=False)
print("\n=== COMPARAISON RESNET-50 vs DINOV2 (MÊME PROTOCOLE) ===")
print(results_df.to_markdown(index=False))

# 4. Génération de la galerie visuelle Top-5 (DINOv2 vs ResNet-50)
def get_top5(q_idx, embeddings, df):
    sims = embeddings @ embeddings[q_idx]
    sims[q_idx] = -np.inf
    q_lesion = df["lesion_id"].iloc[q_idx] if "lesion_id" in df.columns else None
    if pd.notna(q_lesion):
        sims[df["lesion_id"].values == q_lesion] = -np.inf
    top_idx = np.argsort(sims)[::-1][:5]
    res = df.iloc[top_idx].copy()
    res["similarity"] = sims[top_idx]
    return res

sample_q = [int(fixed_queries[0]), int(fixed_queries[1]), int(fixed_queries[2])]
fig, axes = plt.subplots(len(sample_q) * 2, 6, figsize=(18, 5.2 * len(sample_q)))

for b, q_idx in enumerate(sample_q):
    q_row = gallery_df.iloc[q_idx]
    for offset, (m_name, emb) in enumerate([("DINOv2", emb_dinov2), ("ResNet-50", emb_resnet)]):
        r = b * 2 + offset
        axes[r, 0].imshow(Image.open(q_row["image_path"]))
        axes[r, 0].set_title(f"REQUÊTE [{m_name}]\n{q_row['isic_id']}\n{q_row['diagnosis_3']}", fontsize=8.5, fontweight="bold")
        axes[r, 0].axis("off")

        top5 = get_top5(q_idx, emb, gallery_df)
        for col, (_, item) in enumerate(top5.iterrows(), start=1):
            axes[r, col].imshow(Image.open(item["image_path"]))
            ok = "✓" if item["diagnosis_3"] == q_row["diagnosis_3"] else "✗"
            axes[r, col].set_title(f"#{col} ({item['similarity']:.3f}) {ok}\n{item['isic_id']}\n{item['diagnosis_3']}", fontsize=8)
            axes[r, col].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(WORK_DIR, "top5_gallery_comparison.png"), dpi=200, bbox_inches="tight")
plt.show()
