import os
import numpy as np
import pandas as pd
import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

WORK_DIR = "/kaggle/working"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Chargement des embeddings sauvegardés et de l'index
emb_dinov2 = np.load(os.path.join(WORK_DIR, "emb_dinov2s_both.npz"))["embeddings"].astype(np.float32)
emb_resnet = np.load(os.path.join(WORK_DIR, "emb_resnet50.npz"))["embeddings"].astype(np.float32)
gallery_df = pd.read_csv(os.path.join(WORK_DIR, "gallery_metadata.csv"))

# 2. Chargement des modèles
dinov2_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
resnet_base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet_model = torch.nn.Sequential(*list(resnet_base.children())[:-1]).to(device).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def encode_single_image(img_array, model):
    img = Image.fromarray(img_array).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        vec = F.normalize(model(tensor).flatten(1), p=2, dim=1).cpu().numpy()[0]
    return vec

# 3. Recherche avec affichage complet des maladies et métadonnées
def search_lesion(dermo_img, clinical_img, model_choice):
    if dermo_img is None and clinical_img is None:
        return "Veuillez importer au moins une image (dermoscopique ou clinique).", [], pd.DataFrame()

    if model_choice == "DINOv2 (ViT-S/14)":
        model, emb_bank = dinov2_model, emb_dinov2
    else:
        model, emb_bank = resnet_model, emb_resnet

    vectors = []
    modes_used = []

    if dermo_img is not None:
        vectors.append(encode_single_image(dermo_img, model))
        modes_used.append("Dermoscopique")

    if clinical_img is not None:
        vectors.append(encode_single_image(clinical_img, model))
        modes_used.append("Clinique")

    q_vec = np.mean(vectors, axis=0)
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)

    sims = emb_bank @ q_vec
    top5_idx = np.argsort(sims)[::-1][:5]

    status = f"Recherche : {' + '.join(modes_used)} | Modèle : {model_choice}"
    gallery_items = []
    table_rows = []

    for rank, idx in enumerate(top5_idx, start=1):
        row = gallery_df.iloc[idx]
        sim_val = round(float(sims[idx]), 4)
        diag_cat = row["diagnosis_1"] if pd.notna(row.get("diagnosis_1")) else "N/A"
        diag_exact = row["diagnosis_3"] if pd.notna(row.get("diagnosis_3")) else diag_cat
        img_type = row["image_type"] if pd.notna(row.get("image_type")) else "N/A"
        site = row["anatom_site_general"] if pd.notna(row.get("anatom_site_general")) else "N/A"
        age = int(row["age_approx"]) if pd.notna(row.get("age_approx")) else "N/A"
        sex = row["sex"] if pd.notna(row.get("sex")) else "N/A"

        # Légende courte pour éviter la troncature sous la vignette
        short_caption = f"#{rank} ({sim_val:.3f}) — {diag_exact}"
        pil_img = Image.open(row["image_path"]).convert("RGB")
        gallery_items.append((pil_img, short_caption))

        # Ligne complète dans le tableau détaillé
        table_rows.append({
            "Rang": f"#{rank}",
            "ID Image": row["isic_id"],
            "Similarité Cosinus": sim_val,
            "Maladie (Diagnostic précis)": diag_exact,
            "Catégorie": diag_cat,
            "Modalité": img_type,
            "Localisation": site,
            "Âge / Sexe": f"{age} / {sex}"
        })

    details_df = pd.DataFrame(table_rows)
    return status, gallery_items, details_df

# 4. Interface Gradio
with gr.Blocks(title="MILK10k CBIR Demo") as demo:
    gr.Markdown("## Recherche d'Images par le Contenu (CBIR) — MILK10k")
    gr.Markdown("Importez **une seule image** (dermoscopique *ou* clinique) **ou les deux** simultanément pour afficher les 5 lésions les plus similaires et leur diagnostic.")

    model_selector = gr.Radio(
        choices=["DINOv2 (ViT-S/14)", "ResNet-50"],
        value="DINOv2 (ViT-S/14)",
        label="Modèle d'embeddings"
    )

    with gr.Row():
        dermo_input = gr.Image(label="1. Image Dermoscopique (optionnel)")
        clinical_input = gr.Image(label="2. Image Clinique rapprochée (optionnel)")

    search_btn = gr.Button("Lancer la recherche Top-5", variant="primary")
    status_box = gr.Textbox(label="Mode de recherche actif", interactive=False)

    gallery_out = gr.Gallery(label="Top-5 Lésions Similaires", columns=5, height="auto")
    details_table = gr.Dataframe(
        label="Détails cliniques et diagnostics des 5 lésions retrouvées",
        interactive=False,
        wrap=True
    )

    search_btn.click(
        fn=search_lesion,
        inputs=[dermo_input, clinical_input, model_selector],
        outputs=[status_box, gallery_out, details_table]
    )

if __name__ == "__main__":
    demo.launch(share=True, allowed_paths=["/kaggle/input"])
