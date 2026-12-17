"""MILK10k skin-lesion classification: demo v2 (explorer and CBIR on one page) (RFVI project, Université de Boumerdès).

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
    p = [100 * v for v in probs(row, tag)]
    colors = [COLORS[name] if v >= 50 else "#c9d1da" for v in p]
    fig = go.Figure(go.Bar(x=p, y=CLASSES, orientation="h", marker_color=colors,
                           text=[f"{v:.0f}%" for v in p], textposition="outside", cliponaxis=False))
    fig.add_vline(x=50, line_dash="dash", line_color="#6b7480", annotation_text="50%", annotation_position="top")
    fig.update_layout(height=330, margin=dict(l=10, r=30, t=10, b=10), xaxis=dict(range=[0, 115], title="probability (%)"),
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
page = st.sidebar.radio("Page", ["1 · Overview", "2 · Lesion explorer + CBIR", "3 · Metrics", "4 · ISIC leaderboard"])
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

# ------------------------------------------------------------------ 2 explorer + CBIR (merged)
elif page.startswith("2"):
    st.title("Lesion explorer + CBIR")
    mode = st.radio("Mode", ["1 · Internal test: choose a class, then a lesion", "2 · Error cases: choose an error type, then a lesion"],
                    horizontal=True)
    if mode.startswith("1"):
        c1, c2 = st.columns(2)
        cls = c1.selectbox("Class (true diagnosis)", CLASSES, format_func=lambda c: f"{c} · {FULL_NAMES[c]}")
        pool = pred[pred.label == cls]
        lid = c2.selectbox(f"Lesion ID ({len(pool)} available)", pool.lesion_id)
    else:
        c1, c2 = st.columns(2)
        g = c1.selectbox("Error type", [k for k in GROUP_TEXT if k != "correct"], format_func=lambda k: GROUP_TEXT[k])
        sub = cases[cases.group == g].set_index("lesion_id")
        lid = c2.selectbox("Lesion ID", sub.index, format_func=lambda l: f"{l} · true {sub.true_label[l]} · final model {sub.predicted_main[l]}")

    row = pred.set_index("lesion_id").loc[lid]
    true = row["label"]
    st.markdown(f"### {lid} · true diagnosis: **{true}** ({FULL_NAMES[true]})")
    a, b = st.columns(2)
    with a:
        show_image(row["isic_clin"], "Clinical close-up")
    with b:
        show_image(row["isic_derm"], "Dermoscopic image")

    st.markdown("#### CBIR: the 5 most similar training lesions")
    view = st.radio("Neighbour view", ["dermoscopic", "clinical"], horizontal=True)
    nkey = "neighbour_isic_derm" if view == "dermoscopic" else "neighbour_isic_clin"
    nb = neigh[neigh.lesion_id == lid].sort_values("rank")
    cols = st.columns(5)
    for col, (_, r) in zip(cols, nb.iterrows()):
        with col:
            mark = "✅" if r.neighbour_label == true else "⚠️"
            show_image(r[nkey], f"#{r['rank']} {mark} {r.neighbour_label} · sim {r.similarity:.3f}")
    same = int((nb.neighbour_label == true).sum())
    st.markdown(f"**{same} of 5** neighbours share the true diagnosis **{true}** (neighbours: {', '.join(nb.neighbour_label)}).")

    st.markdown("#### Predictions of the four models")
    st.caption("Probability of each class in %; coloured bars are classes ≥ 50% (official rule); the true class is marked ✓.")
    cols = st.columns(4)
    for col, (tag, name) in zip(cols, MODEL_TAGS):
        with col:
            top, pos, ok = verdict(row, tag, true)
            st.markdown(f"<div style='color:{COLORS[name]};font-weight:700'>{name}</div>", unsafe_allow_html=True)
            st.markdown(("✅ correct" if ok else "❌ wrong") + f" · final decision **{top}**  \n≥ 50%: {', '.join(pos) if pos else '*none*'}")
            st.plotly_chart(prob_chart(row, tag, name, true), width="stretch", key=f"{lid}{tag}")

# ------------------------------------------------------------------ 4 metrics
elif page.startswith("3"):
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
