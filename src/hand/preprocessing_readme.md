# MILK10k — Classical Baseline (`src/hand`)

Preprocessing pipeline, handcrafted descriptor extraction, 5-fold classical classifiers, and evaluation/figure generation tools for the **MILK10k multimodal skin lesion classification** project (Khelfa — Classical Baseline module).

---

## 1. Repository Layout

```text
milk10k-pr/
├── configs/
│   ├── khelfa_hand_preprocess.yaml   # Preprocessing hyperparameters and cache paths
│   ├── khelfa_hand_logreg_01.yaml    # Logistic Regression 5-fold config (seed = 42)
│   ├── khelfa_hand_svm_01.yaml       # SVM RBF 5-fold config (seed = 42)
│   ├── khelfa_hand_rf_01.yaml        # Random Forest 5-fold config (seed = 42)
│   └── khelfa_hand_knn_01.yaml       # KNN 5-fold config (seed = 42)
├── splits/
│   ├── pairs.csv                     # Frozen lesion_id -> (isic_clin, isic_derm) mapping
│   └── split_v1.csv                  # Frozen 85/15 trainval/test + 5-fold stratified split
├── src/
│   ├── common/
│   │   ├── classes.py                # Fixed 11-class order
│   │   ├── io.py                     # Shared image & CSV loaders
│   │   ├── metrics.py                # Official challenge evaluation metrics (Adel)
│   │   └── seed.py                   # Global seed helper (seed = 42)
│   ├── data/
│   │   └── check_contract.py         # Contract format validator
│   ├── eval/
│   │   └── score.py                  # Official scoring CLI (Adel)
│   └── hand/
│       ├── preprocess.py             # Image preprocessing & .npy caching pipeline
│       ├── check_preprocess.py       # Visual grid generator & hair-mask diagnostics
│       ├── features.py               # Handcrafted descriptor extraction (color, LBP, GLCM, HOG, optional shape)
│       ├── run.py                    # 5-fold CV trainer & OOF/test probability exporter
│       └── make_figures.py           # PCA, t-SNE, ablation & confusion figures + LaTeX tables
├── features/                         # Extracted hand_<desc>_<clin|derm|both>.npz (excluded from Git)
├── predictions/                      # Per-experiment oof.csv and test.csv (11 class columns)
├── results/                          # Scoring JSONs and summary.csv (written by Adel's scorer)
├── report/
│   ├── figures/                      # fig_4_*.png (300 dpi)
│   ├── tables/                       # tab_4_*.tex
│   └── sections/
│       └── 04_baseline.tex           # Classical baseline report section
└── data/                             # Local dataset & cache (excluded from Git)
```

---

## 2. Environment Setup (Windows PowerShell)

From the repository root (`milk10k-pr/`), create and activate a virtual environment, then install the required dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy pillow pyyaml opencv-python matplotlib pandas tqdm scikit-learn scikit-image
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` first.)*

---

## 3. Preprocessing Pipeline, Descriptors & Models

### Preprocessing Variants (`src/hand/preprocess.py`)
Applies deterministic, label-free transformations to each clinical and dermoscopic image:

1. **Resize & Center Crop:** Convert to RGB, resize to $256 \times 256$ (Lanczos), and center crop to $224 \times 224$.
2. **Optional Hair Removal (`hair`):** DullRazor-style morphological black-hat filtering followed by dilation and Telea inpainting.
3. **Optional Color Constancy (`cc`):** Shades of Gray Minkowski $p$-norm ($p = 6$) illuminant normalization.

Available variants:
- `base`: resize + center crop only
- `hair`: resize + center crop + hair removal
- `cc`: resize + center crop + Shades of Gray color constancy
- `hair_cc`: resize + center crop + hair removal + color constancy

### Handcrafted Descriptor Families (`src/hand/features.py`)
Extracts descriptors across `clin`, `derm`, and `both` into `features/hand_<desc>_<clin|derm|both>.npz` (all 5,240 lesions aligned to `splits/split_v1.csv`):
- **Color:** Histograms (8–16 bins/channel) plus mean and std in RGB, HSV, and Lab.
- **Texture:** Uniform LBP ($P=8, R=1$) histogram, GLCM statistics (contrast, homogeneity, energy, correlation at 4 angles), and HOG on downsized grayscale.
- **Shape (optional, dermoscopy only):** Otsu segmentation with area ratio, asymmetry, and border irregularity.

### 5-Fold Classifiers & Evaluation (`src/hand/run.py`, `src/eval/score.py`, `src/hand/make_figures.py`)
- Trains `logreg`, `svm` (`probability=True`), `rf`, and `knn` on the frozen 5 folds of `splits/split_v1.csv` (`seed = 42`, `class_weight` balanced, scaling and optional PCA fitted inside training folds only).
- Exports `predictions/khelfa_hand_<model>_<nn>/oof.csv` and `test.csv` (retrained on all `trainval` lesions with best hyperparameters).
- Scored via Adel's `src.eval.score` (`results/khelfa_hand_*.json` and `results/summary.csv`) and visualized via `src.hand.make_figures` (`report/figures/fig_4_*.png` and `report/tables/tab_4_*.tex`).

---

## 4. Usage

Set `--data-root` to your local MILK10k dataset folder (e.g., `C:\master 2\s1\RFVA\projet\milk10k`).

### Step 2: Visual Verification, Caching & Feature Extraction
1. Generate side-by-side comparison grids across all 4 variants on 20 `trainval` lesions:
   ```powershell
   python -m src.hand.check_preprocess --n 20 --dpi 300 --data-root "C:\master 2\s1\RFVA\projet\milk10k"
   ```
   Outputs: `report/figures/fig_4_preprocess_clin.png` and `report/figures/fig_4_preprocess_derm.png`.
2. Smoke test on 50 lesions:
   ```powershell
   python -m src.hand.preprocess --variant base --limit 50 --data-root "C:\master 2\s1\RFVA\projet\milk10k"
   ```
3. Full dataset preprocessing cache (5,240 lesions / 10,480 images into `data/cache/hand/<variant>/<isic_id>.npy`):
   ```powershell
   python -m src.hand.preprocess --variant base --workers 4 --data-root "C:\master 2\s1\RFVA\projet\milk10k"
   ```
   *(Replace `--variant base` with `hair`, `cc`, `hair_cc`, or `all` as needed.)*
4. Extract handcrafted descriptors (`features/hand_<desc>_<clin|derm|both>.npz`):
   ```powershell
   python -m src.hand.features
   ```

### Step 3: 5-Fold Classifiers & Scoring
Run each classifier from its YAML config (`seed = 42`), then score with Adel's command:

```powershell
python -m src.hand.run --config configs/khelfa_hand_logreg_01.yaml
python -m src.hand.run --config configs/khelfa_hand_svm_01.yaml
python -m src.hand.run --config configs/khelfa_hand_rf_01.yaml
python -m src.hand.run --config configs/khelfa_hand_knn_01.yaml

python -m src.eval.score khelfa_hand_logreg_01
python -m src.eval.score khelfa_hand_svm_01
python -m src.eval.score khelfa_hand_rf_01
python -m src.eval.score khelfa_hand_knn_01
```

### Step 4: Figures, Ablation Tables & Report Draft
Generate PCA, t-SNE, ablation bar chart, confusion matrix, and LaTeX tables:

```powershell
python -m src.hand.make_figures
```

Outputs:
- `report/figures/fig_4_*.png` (300 dpi)
- `report/tables/tab_4_*.tex`
- Draft report section in `report/sections/04_baseline.tex`

---

## 5. Contract & Data Rules

- **No Label Leakage:** Never use `training_supp.csv` or `metadata.csv` as model inputs. Only `pairs.csv`, `split_v1.csv`, lesion images, and allowed `training_input.csv` columns are permitted.
- **Locked Test Set:** The 15% test split (`set == "test"`, `fold == -1`) must never be used for tuning, scaling, or model selection. Only Adel's final script evaluates test labels once on frozen models.
- **Contract Check:** Before opening a pull request, validate all generated outputs with:
  ```powershell
  python -m src.data.check_contract
  ```