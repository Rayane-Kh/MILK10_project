"""Build notebooks/islam_final_model.ipynb (Islam). Run from the repo root:

    python notebooks/make_final_model_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# MILK10k: final model for the rare classes (Islam)

This notebook shows the final model of report section 6 and where its score comes from.

* **Data:** 5-fold cross-validation on the 4,454 trainval lesions (frozen folds of `splits/split_v1.csv`).
* **No test labels are read.** Only the trainval labels are used. The internal test set stays locked for the team's final script.
* **By default nothing is retrained:** the notebook reads the saved prediction files in `predictions/`.
  Set `RERUN = True` in the next cell to rebuild the final model from the embeddings (about 3 minutes).

**The four steps of the final model** (changes made to stack 10, all aimed at the rare classes):

1. **New base models for classes with few examples:** compare each lesion with the centre of each class, or with similar training lesions,
   plus logistic regressions on whitened embeddings and a zero-shot model.
2. **A more careful combination:** 16 models are combined by a weighted sum of their log-probabilities. The weights cannot be negative,
   and the weights of each class are pulled toward weights shared by all classes.
3. **A separate detector for MAL_OTH** (8 training lesions): it first gives the probability of MAL_OTH; the other 10 classes share the rest.
4. **A decision rule computed for macro-F1:** the expected macro-F1 can be computed from the probabilities without labels.
   *One lesion at a time:* the rule is learned on the other folds. *Whole batch:* it is computed on the unlabelled lesions being evaluated."""))

cells.append(code("""RERUN = False      # True: rebuild the final model from the embeddings (needs features/*.npz), then check it is identical

import json, os, sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "splits" / "split_v1.csv").exists():   # works when started from the repo root or from notebooks/
    if ROOT.parent == ROOT:
        raise FileNotFoundError("Start the notebook inside the MILK10_project folder")
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src.common.classes import CLASSES
from src.ens.common import cv_scores, read_predictions, trainval_and_test

trainval, y, test = trainval_and_test(ROOT)            # labels of trainval only; test has ids, no labels
ids, folds = trainval.lesion_id.tolist(), trainval.fold.to_numpy()
K = len(CLASSES)
print(f"repo: {ROOT}\\ntrainval lesions: {len(ids)}  |  internal test lesions (no labels loaded): {len(test)}")
print(pd.Series(y).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES).to_frame("trainval lesions").T.to_string())"""))

cells.append(md("""## 1. What the final model needs

The nine new base models are built from frozen image embeddings and the tabular columns. The combination step reads their
predictions and those of seven earlier models (linear probes, tabular XGBoost, zero-shot)."""))

cells.append(code("""import re, yaml

GEOMETRY = ["islam_vmf_omake_01", "islam_vmf_dinov3_01", "islam_vmf_dinov2_01", "islam_kde_omake_01", "islam_kde_omake_tuk_01",
            "islam_kde_joint_01", "islam_wlr_omake_tab_01", "islam_wlr_all_bal_01", "islam_zslse_omake_clin_01"]
FINAL = ["islam_chain_raw_01", "islam_chain_pb_ind_01", "islam_chain_pb_01"]

cfg = {e: yaml.safe_load(open(f"configs/{e}.yaml", encoding="utf-8")) for e in GEOMETRY + FINAL}
def _as_list(v):
    return [] if v is None else v if isinstance(v, list) else [v]
feature_files = sorted({f"features/{n}.npz" for e in GEOMETRY for key in ("embeddings", "tabular") for n in _as_list(cfg[e].get(key))}
                       | {a for e in GEOMETRY for a in _as_list(cfg[e].get("aug_file"))})
base_models = cfg["islam_chain_pb_ind_01"]["base_models"]
expert_models = [x["exp_id"] for x in cfg["islam_chain_pb_ind_01"]["rare_or_experts"]]

rows = [(f, "feature file", Path(f).exists()) for f in feature_files]
rows += [(m, "base model of the combination" if m in base_models else "MAL_OTH detector only",
          (Path("predictions") / m / "oof.csv").exists()) for m in dict.fromkeys(base_models + expert_models)]
need = pd.DataFrame(rows, columns=["input", "role", "present"])
print(f"{need.present.sum()} of {len(need)} inputs present")
need"""))

cells.append(md("""## 2. Optional: rebuild the final model

With `RERUN = True`, the nine new base models and the three versions of the final model are built again from the embeddings.
The saved files are kept in memory first; if anything comes out different, they are put back and the differences are listed."""))

cells.append(code("""if RERUN:
    missing = need[~need.present]
    assert missing.empty, f"cannot rerun, missing inputs:\\n{missing}"
    from src.ens import macro_f1_opt, rare_geometry
    rebuilt = GEOMETRY + FINAL
    folders = [Path("predictions") / e for e in rebuilt]
    saved = {p: p.read_bytes() for d in folders for p in d.iterdir() if p.is_file()}
    for e in GEOMETRY:
        rare_geometry.run(f"configs/{e}.yaml", ".")
    for e in FINAL:
        macro_f1_opt.run(f"configs/{e}.yaml", ".")
    changed = []
    for p, old in saved.items():
        if p.suffix == ".csv":
            a = pd.read_csv(p).set_index("lesion_id"); b = pd.read_csv(pd.io.common.BytesIO(old)).set_index("lesion_id")
            if not a.index.equals(b.index) or np.abs(a.to_numpy() - b.to_numpy()).max() > 1e-6:
                changed.append(str(p))
    for d in folders:                      # remove files that did not exist before the rebuild
        for p in d.iterdir():
            if p.is_file() and p not in saved:
                p.unlink()
    for p, old in saved.items():           # the saved files are always put back exactly as they were
        p.write_bytes(old)
    n_csv = sum(p.suffix == ".csv" for p in saved)
    if changed:
        print("DIFFERENT predictions (saved files restored):", *changed, sep="\\n  ")
    else:
        print(f"Rebuilt {len(rebuilt)} models: all {n_csv} prediction files are identical to the saved ones (saved files kept).")
else:
    print("RERUN = False: using the saved prediction files.")"""))

cells.append(md("""## 3. Scores (5-fold CV)

Mean over the 5 folds, and standard deviation across folds. Macro-F1 gives each of the 11 classes the same weight,
so a class with 8 lesions counts as much as BCC with 2,144."""))

cells.append(code("""MODELS = {
    "Stack 01: required 3-model stack": "islam_stack_lr_01",
    "Stack 05: skin encoder + tabular": "islam_stack_lr_05",
    "Stack 10: previous best": "islam_stack_lr_10",
    "Final model, no decision rule": "islam_chain_raw_01",
    "Final model, one lesion at a time": "islam_chain_pb_ind_01",
    "Final model, whole batch": "islam_chain_pb_01",
}
P = {name: read_predictions(".", e, "oof").set_index("lesion_id").loc[ids, list(CLASSES)].to_numpy() for name, e in MODELS.items()}
REF, ONE, BATCH = "Stack 10: previous best", "Final model, one lesion at a time", "Final model, whole batch"

def fold_f1(Q):
    return np.array([f1_score(y[folds == k], Q[folds == k].argmax(1), labels=range(K), average="macro", zero_division=0) for k in range(5)])

table = []
for name, Q in P.items():
    s, ff = cv_scores(y, Q, folds), fold_f1(Q)
    table.append({"model": name, "AUC": s["auc"][0], "AP": s["ap"][0], "macro-F1": s["macro_f1"][0], "F1 std": s["macro_f1"][1],
                  "folds better than stack 10": f"{int((ff > fold_f1(P[REF])).sum())}/5"})
scores = pd.DataFrame(table).set_index("model")
scores.style.format({c: "{:.3f}" for c in ["AUC", "AP", "macro-F1", "F1 std"]})"""))

cells.append(code("""fold_table = pd.DataFrame({name: fold_f1(P[name]) for name in (REF, ONE, BATCH)}, index=[f"fold {k}" for k in range(5)])
fold_table.loc["mean"] = fold_table.mean()
fold_table.round(3)"""))

cells.append(md("""**Paired bootstrap** on the trainval lesions: how sure are we that the final model beats stack 10?
Each repetition draws the lesions again with replacement and recomputes the gap in macro-F1."""))

cells.append(code("""rng = np.random.default_rng(0)
pred = {n: P[n].argmax(1) for n in (REF, ONE, BATCH)}
gaps = {ONE: [], BATCH: []}
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    base = f1_score(y[i], pred[REF][i], labels=range(K), average="macro", zero_division=0)
    for n in gaps:
        gaps[n].append(f1_score(y[i], pred[n][i], labels=range(K), average="macro", zero_division=0) - base)
pd.DataFrame({n: {"mean gain": np.mean(g), "95% low": np.quantile(g, 0.025), "95% high": np.quantile(g, 0.975),
                  "share of draws with a gain": np.mean(np.array(g) > 0)} for n, g in gaps.items()}).T.round(3)"""))

cells.append(md("""## 4. Which classes gain"""))

cells.append(code("""per_class = pd.DataFrame({n: f1_score(y, P[n].argmax(1), labels=range(K), average=None, zero_division=0) for n in (REF, ONE, BATCH)},
                         index=CLASSES)
per_class["trainval lesions"] = np.bincount(y, minlength=K)
RARE = ["DF", "INF", "VASC", "BEN_OTH", "MAL_OTH"]
print("mean F1 of the five small classes:", per_class.loc[RARE, [REF, ONE, BATCH]].mean().round(3).to_dict())

colors = {REF: "#6a4ce2", ONE: "#ee7fac", BATCH: "#a8326a"}        # stack = purple, final model = pink, as in the report figure
fig, ax = plt.subplots(figsize=(11, 3.8))
x, w = np.arange(K), 0.26
for j, n in enumerate((REF, ONE, BATCH)):
    ax.bar(x + (j - 1) * w, per_class[n], w - 0.02, color=colors[n], label=n)
ax.set_xticks(x, [f"{c}\\n({n})" for c, n in zip(CLASSES, per_class["trainval lesions"])])
ax.set_ylabel("F1 (all trainval lesions)"); ax.set_ylim(0, 1)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e8e8e8"); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper left")
plt.tight_layout(); plt.show()
per_class.round(2)"""))

cells.append(md("""## 5. MAL_OTH (8 trainval lesions)

MAL_OTH is a group of different rare cancers. The final model ranks it much better, but still rarely picks it as the answer."""))

cells.append(code("""m = CLASSES.index("MAL_OTH")
RAW = "Final model, no decision rule"
print("How well MAL_OTH is ranked (AUC of the probabilities, all trainval lesions):")
print(f"  stack 10: {roc_auc_score(y == m, P[REF][:, m]):.3f}   final model: {roc_auc_score(y == m, P[RAW][:, m]):.3f}"
      "   (before the decision rule, which rescales the scores fold by fold)")
rows = []
for n in (REF, ONE, BATCH):
    chosen = P[n].argmax(1) == m
    rows.append({"model": n, "MAL_OTH found (of 8)": int((chosen & (y == m)).sum()), "false alarms": int((chosen & (y != m)).sum())})
pd.DataFrame(rows).set_index("model")"""))

cells.append(md("""## 6. Inside the final model

Weights shared by all classes in the combination step (step 2), and the decision thresholds of the one-lesion rule (step 4),
as saved by the training script."""))

cells.append(code("""notes = json.load(open("predictions/islam_chain_pb_ind_01/notes.json", encoding="utf-8"))
alpha = pd.Series(notes["global_alpha"]).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh([a.replace("islam_", "").replace("_01", "") for a in alpha.index], alpha.values, color="#ee7fac")
ax.set_xlabel("shared weight in the combination"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

rule = pd.Series(notes["decision_rule"]["test_thresholds"], name="threshold (one lesion at a time)")
print("calibration error (ECE) of the probabilities:", round(notes["calibration"]["ece_cal_oof"], 3))
rule.to_frame().T.round(3)"""))

cells.append(md("""## 7. Where the one-lesion version still makes mistakes

Rows are the true class, columns the answer. Each row is divided by its number of lesions."""))

cells.append(code("""cm = confusion_matrix(y, P[ONE].argmax(1), labels=range(K))
share = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
for i in range(K):
    for j in range(K):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if share[i, j] > 0.5 else "#191919")
ax.set_xticks(range(K), CLASSES, rotation=60, ha="right"); ax.set_yticks(range(K), CLASSES)
ax.set_xlabel("answer of the model"); ax.set_ylabel("true class")
fig.colorbar(im, ax=ax, fraction=0.04, label="share of the true class")
plt.tight_layout(); plt.show()"""))

cells.append(md("""## 8. Summary

* The final model raises macro-F1 from **0.548** (stack 10) to **0.582** when each lesion is decided alone, and to **0.612**
  when a whole batch is decided together. Both versions beat stack 10 in **5 of 5 folds**.
* For the internal test, the team uses the **one-lesion version** (`islam_chain_pb_ind_01`): the contract forbids fitting thresholds
  on test predictions, and the batch version sets its rule from the unlabelled test batch.
* **MAL_OTH is still not solved:** much better ranked (AUC 0.68 to 0.91), but the batch version finds 2 of 8 lesions
  (17 false alarms) and the one-lesion version none (27 false alarms).
* **Limits:** many variants were compared on the same 5 folds and some settings were fixed by hand, so these CV scores are optimistic."""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "milk10k", "display_name": "MILK10k (.venv)", "language": "python"}
out = Path(__file__).with_name("islam_final_model.ipynb")
nbf.write(nb, out)
print("wrote", out)
