"""MILK10k skin-lesion classification: demo (RFVI project, Université de Boumerdès).

All predictions are pre-computed and loaded from CSV files: the demo runs no model.
Run:  streamlit run app.py
Optional: set the environment variable MILK10K_IMAGES to your full image folder
(e.g. MILK10k_pr/images) to see the photos of every internal-test lesion, not only the demo cases.
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent / "data"
CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
FULL_NAMES = {"AKIEC": "Actinic keratosis / intraepidermal carcinoma", "BCC": "Basal cell carcinoma",
              "BEN_OTH": "Other benign proliferations", "BKL": "Benign keratinocytic lesion", "DF": "Dermatofibroma",
              "INF": "Inflammatory and infectious", "MAL_OTH": "Other malignant proliferations", "MEL": "Melanoma",
              "NV": "Melanocytic naevus", "SCCKA": "Squamous cell carcinoma / keratoacanthoma", "VASC": "Vascular lesion"}
COLORS = {"DINOv2-S + MLP (baseline)": "#3b7dd8", "MAGEN-O-MAKE + MLP": "#f0a030",
          "MAGEN-O-MAKE + XGBoost + MLP": "#2ca58d", "Final model (Islam)": "#c2185b"}
ISIC = {"DINOv2-S + MLP (baseline)": 0.379, "MAGEN-O-MAKE + MLP": 0.429, "MAGEN-O-MAKE + XGBoost + MLP": 0.487,
        "Final model (Islam)": 0.552, "AcuVizionAI (rank 7, reference)": 0.625, "Leaderboard #1 (external data)": 0.716}
GROUP_TEXT = {"correct": "Correct predictions (one per class)", "MEL predicted NV": "Melanoma predicted as naevus (missed melanoma)",
              "NV predicted MEL": "Naevus predicted as melanoma (false alarm)", "wrongly predicted BCC": "Lesions wrongly predicted as BCC",
              "rare classes": "Rare classes (DF, INF, VASC, BEN_OTH, MAL_OTH)"}

st.set_page_config(page_title="MILK10k demo", page_icon="🔬", layout="wide")


@st.cache_data
def load():
    pred = pd.read_csv(ROOT / "demo_predictions.csv")
    models = pd.read_csv(ROOT / "demo_models.csv")
    cases = pd.read_csv(ROOT / "demo_cases.csv")
    neigh = pd.read_csv(ROOT / "demo_neighbours.csv")
    main = pd.read_csv(ROOT / "tables" / "compare_main_table.csv")
    pair = pd.read_csv(ROOT / "tables" / "compare_pairwise_bootstrap_dice_test.csv")
    perclass = pd.read_csv(ROOT / "tables" / "compare_per_class_dice_test.csv", index_col=0)
    hard = pd.read_csv(ROOT / "tables" / "compare_lesions_all_models_wrong.csv")
    cbir = json.loads((ROOT / "tables" / "cbir_summary.json").read_text())
    return pred, models, cases, neigh, main, pair, perclass, hard, cbir


pred, models, cases, neigh, main, pair, perclass, hard, cbir = load()
MODEL_TAGS = list(zip(models.tag, models.name))
EXTRA_DIR = os.environ.get("MILK10K_IMAGES")


def image_path(isic_id):
    p = ROOT / "images" / f"{isic_id}.jpg"
    if p.exists():
        return p
    if EXTRA_DIR:
        for ext in (".jpg", ".jpeg", ".png"):
            q = Path(EXTRA_DIR) / f"{isic_id}{ext}"
            if q.exists():
                return q
    return None


def show_image(isic_id, caption, width=None):
    p = image_path(isic_id)
    if p is None:
        st.info(f"{caption}: image not in the demo pack ({isic_id}). Set MILK10K_IMAGES to see it.")
    else:
        st.image(str(p), caption=caption, width="stretch" if width is None else width)


def probs(row, tag):
    return [float(row[f"{tag}__{c}"]) for c in CLASSES]


def prob_chart(row, tag, name, true_label):
    p = probs(row, tag)
    colors = [COLORS[name] if v >= 0.5 else "#c9d1da" for v in p]
    fig = go.Figure(go.Bar(x=p, y=CLASSES, orientation="h", marker_color=colors,
                           text=[f"{v:.2f}" for v in p], textposition="outside", cliponaxis=False))
    fig.add_vline(x=0.5, line_dash="dash", line_color="#6b7480", annotation_text="0.5", annotation_position="top")
    fig.update_layout(height=330, margin=dict(l=10, r=30, t=10, b=10), xaxis=dict(range=[0, 1.1], title="probability"),
                      yaxis=dict(autorange="reversed", tickfont=dict(
                          color="#1b2333")), showlegend=False, plot_bgcolor="white")
    # highlight the true class label
    fig.update_yaxes(ticktext=[f"<b>{c} ✓</b>" if c == true_label else c for c in CLASSES], tickvals=CLASSES)
    return fig


def verdict(row, tag, true_label):
    p = probs(row, tag)
    top = CLASSES[max(range(11), key=lambda i: p[i])]
    pos = [c for c, v in zip(CLASSES, p) if v >= 0.5]
    ok = top == true_label
    return top, pos, ok


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔬 MILK10k demo")
st.sidebar.caption("RFVI project · Université de Boumerdès")
page = st.sidebar.radio("Page", ["1 · Overview", "2 · Lesion explorer", "3 · Error cases + CBIR", "4 · Metrics", "5 · ISIC leaderboard"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Models**")
for _, n in MODEL_TAGS:
    st.sidebar.markdown(f"<span style='color:{COLORS[n]}'>■</span> {n}", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.caption("All predictions are pre-computed on the 786-lesion internal test set. No model runs in this demo.")

# ------------------------------------------------------------------ 1 overview
if page.startswith("1"):
    st.title("Skin lesion classification on MILK10k")
    st.markdown("Each lesion has a **clinical** and a **dermoscopic** image and must be classified into **11 diagnoses**. "
                "Score: mean Dice over the 11 classes, a class being predicted when its probability is ≥ 0.5.")
    c = st.columns(4)
    c[0].metric("Lesions (trainval / internal test)", "4,454 / 786")
    c[1].metric("Official ISIC test lesions", "479")
    c[2].metric("Nearest neighbour of another class", f"{100 * cbir['trainval_nn_different_class']:.1f}%")
    c[3].metric("Best ISIC score (final model)", "0.552", "+0.173 vs baseline")
    st.subheader("Four models, one protocol")
    st.image(str(ROOT / "figures" / "fig_pipelines.png"), width="stretch")

# ------------------------------------------------------------------ 2 explorer
elif page.startswith("2"):
    st.title("Lesion explorer")
    mode = st.radio("Choose a lesion", ["From the demo cases", "Any internal-test lesion"], horizontal=True)
    if mode == "From the demo cases":
        g = st.selectbox("Group", list(GROUP_TEXT), format_func=lambda k: GROUP_TEXT[k])
        sub = cases[cases.group == g]
        lid = st.selectbox("Lesion", sub.lesion_id, format_func=lambda l: f"{l} · true {sub.set_index('lesion_id').true_label[l]}")
    else:
        labels = st.multiselect("Filter by true class", CLASSES, default=[])
        pool = pred[pred.label.isin(labels)] if labels else pred
        lid = st.selectbox(f"Lesion ({len(pool)} available)", pool.lesion_id)
    row = pred.set_index("lesion_id").loc[lid]
    true = row["label"]
    st.markdown(f"### {lid} · true diagnosis: **{true}** ({FULL_NAMES[true]})")
    a, b = st.columns(2)
    with a:
        show_image(row["isic_clin"], "Clinical close-up")
    with b:
        show_image(row["isic_derm"], "Dermoscopic image")
    st.markdown("#### Predictions of the four models")
    st.caption("Coloured bars are classes with probability ≥ 0.5 (the official rule); the true class is marked ✓.")
    cols = st.columns(4)
    for col, (tag, name) in zip(cols, MODEL_TAGS):
        with col:
            top, pos, ok = verdict(row, tag, true)
            st.markdown(f"<div style='color:{COLORS[name]};font-weight:700'>{name}</div>", unsafe_allow_html=True)
            st.markdown(("✅ " if ok else "❌ ") + f"top class **{top}**  \n≥ 0.5: {', '.join(pos) if pos else '*none*'}")
            st.plotly_chart(prob_chart(row, tag, name, true), width="stretch", key=f"{lid}{tag}")

# ------------------------------------------------------------------ 3 errors + CBIR
elif page.startswith("3"):
    st.title("Error cases and their CBIR neighbours")
    st.markdown("For a misclassified lesion, the 5 most similar **training** lesions (DINOv2-S embeddings, cosine similarity) "
                "often carry the wrong diagnosis: the classes look alike.")
    g = st.selectbox("Error type", [k for k in GROUP_TEXT if k != "correct"], format_func=lambda k: GROUP_TEXT[k])
    sub = cases[cases.group == g]
    lid = st.selectbox("Lesion", sub.lesion_id, format_func=lambda l: f"{l} · true {sub.set_index('lesion_id').true_label[l]}"
                       f" · final model says {sub.set_index('lesion_id').predicted_main[l]}")
    row = pred.set_index("lesion_id").loc[lid]
    case = sub.set_index("lesion_id").loc[lid]
    view = st.radio("View", ["dermoscopic", "clinical"], horizontal=True)
    key = "isic_derm" if view == "dermoscopic" else "isic_clin"
    nkey = "neighbour_isic_derm" if view == "dermoscopic" else "neighbour_isic_clin"
    cols = st.columns(6)
    with cols[0]:
        show_image(row[key], f"QUERY · true {row['label']} · predicted {case.predicted_main} ({case.confidence_main:.2f})")
    nb = neigh[neigh.lesion_id == lid].sort_values("rank")
    for col, (_, r) in zip(cols[1:], nb.iterrows()):
        with col:
            mark = "✅" if r.neighbour_label == row["label"] else "⚠️"
            show_image(r[nkey], f"#{r['rank']} {mark} {r.neighbour_label} · sim {r.similarity:.3f}")
    same = (nb.neighbour_label == row["label"]).sum()
    st.markdown(f"**{same} of 5** neighbours share the true diagnosis **{row['label']}**. "
                f"Neighbour labels: {', '.join(nb.neighbour_label)}.")
    st.markdown("#### What each model predicted")
    cols = st.columns(4)
    for col, (tag, name) in zip(cols, MODEL_TAGS):
        top, pos, ok = verdict(row, tag, row["label"])
        col.markdown(f"<span style='color:{COLORS[name]};font-weight:700'>{name}</span><br>"
                     + ("✅ " if ok else "❌ ") + f"top class {top}", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f"**{len(hard)} internal-test lesions** are misclassified by all four models; most are "
                + ", ".join(f"{k} ({v})" for k, v in hard.true_label.value_counts().head(4).items()) + ".")
    st.image(str(ROOT / "figures" / "fig_cbir_neighbour_confusion.png"), width=520,
             caption="Diagnosis of the nearest other training lesion (row-normalised)")

# ------------------------------------------------------------------ 4 metrics
elif page.startswith("4"):
    st.title("Metrics on the internal test (786 lesions)")
    t = main[["model", "oof_dice", "test_dice", "test_auc", "test_ap", "test_argmax_f1"]].copy()
    t["isic_dice"] = t.model.map(ISIC)
    t.columns = ["Model", "OOF Dice", "Internal Dice", "Internal AUC", "Internal AP", "Argmax macro-F1", "ISIC Dice"]
    st.dataframe(t.style.format({c: "{:.3f}" for c in t.columns[1:]}).highlight_max(subset=t.columns[1:], color="#fce4ec"),
                 hide_index=True, width="stretch")
    st.subheader("Is the difference real? Paired bootstrap (2,000 resamples)")
    p = pair[["model", "versus", "dice_diff", "ci_low", "ci_high", "significant"]].copy()
    p.columns = ["Model", "versus", "Dice difference", "CI low", "CI high", "Significant"]
    st.dataframe(p.style.format({"Dice difference": "{:+.3f}", "CI low": "{:.3f}", "CI high": "{:.3f}"}), hide_index=True, width="stretch")
    st.subheader("Per-class Dice")
    pc = perclass.drop(columns="support")
    fig = go.Figure()
    for n in pc.columns:
        fig.add_bar(name=n, x=pc.index, y=pc[n], marker_color=COLORS.get(n, "#999"))
    fig.update_layout(barmode="group", height=380, yaxis=dict(range=[0, 1], title="Dice at 0.5"), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.12), margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    tabs = st.tabs(["Confusion matrices", "Summary with CIs", "ROC", "t-SNE of DINOv2 embeddings"])
    for tab, f in zip(tabs, ["fig_confusion_2x2.png", "fig_compare_summary_test.png", "fig_compare_roc_test.png", "fig_tsne_dinov2.png"]):
        with tab:
            st.image(str(ROOT / "figures" / f), width=620 if f in ("fig_compare_roc_test.png", "fig_tsne_dinov2.png") else "stretch")

# ------------------------------------------------------------------ 5 ISIC
else:
    st.title("Official ISIC test (479 lesions, hidden labels)")
    names = list(ISIC)
    fig = go.Figure(go.Bar(x=[ISIC[n] for n in names], y=names, orientation="h",
                           marker_color=[COLORS.get(n, "#9aa5b1") for n in names], text=[f"{ISIC[n]:.3f}" for n in names], textposition="outside"))
    fig.update_layout(height=380, xaxis=dict(range=[0, 0.8], title="Mean Dice at 0.5 (ISIC \"macro-F1\")"), plot_bgcolor="white", margin=dict(l=10, r=40, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown("AcuVizionAI is our reference: the best entry declared **without external data**. Leaderboard #1 used external data.")
    st.image(str(ROOT / "figures" / "fig_compare_generalisation.png"), width=760, caption="OOF → internal test → ISIC")
