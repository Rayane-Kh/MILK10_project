# MILK10k — Classical Baseline Preprocessing (`src/hand`)

Preprocessing pipeline and visual verification tools for the **MILK10k multimodal skin lesion classification** project (Khelfa — Classical Baseline module).

---

## 1. Repository Layout

```text
milk10k-pr/
├── configs/
│   └── khelfa_hand_preprocess.yaml   # Preprocessing hyperparameters and cache paths
├── splits/
│   ├── pairs.csv                     # Frozen lesion_id -> (isic_clin, isic_derm) mapping
│   └── split_v1.csv                  # Frozen 85/15 trainval/test + 5-fold stratified split
├── src/
│   ├── common/
│   │   ├── classes.py                # Fixed 11-class order
│   │   ├── io.py                     # Shared image & CSV loaders
│   │   ├── metrics.py                # Official challenge evaluation metrics
│   │   └── seed.py                   # Global seed helper (seed = 42)
│   ├── data/
│   │   └── check_contract.py         # Contract format validator
│   └── hand/
│       ├── preprocess.py             # Image preprocessing & .npy caching pipeline
│       └── check_preprocess.py       # Visual grid generator & hair-mask diagnostics
├── report/
│   └── figures/                      # Output directory for fig_4_preprocess_*.png
└── data/                             # Local dataset & cache (excluded from Git)
```

---

## 2. Environment Setup (Windows PowerShell)

From the repository root (`milk10k-pr/`), create and activate a virtual environment, then install the required dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy pillow pyyaml opencv-python matplotlib pandas tqdm
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` first.)*

---

## 3. Preprocessing Pipeline & Variants

`src/hand/preprocess.py` applies deterministic, label-free transformations to each clinical and dermoscopic image:

1. **Resize & Center Crop:** Convert to RGB, resize to $256 \times 256$ (Lanczos), and center crop to $224 \times 224$.
2. **Optional Hair Removal (`hair`):** DullRazor-style morphological black-hat filtering followed by dilation and Telea inpainting.
3. **Optional Color Constancy (`cc`):** Shades of Gray Minkowski $p$-norm ($p = 6$) illuminant normalization.

Available variants:
* `base`: resize + center crop only
* `hair`: resize + center crop + hair removal
* `cc`: resize + center crop + Shades of Gray color constancy
* `hair_cc`: resize + center crop + hair removal + color constancy

---

## 4. Usage

Set `--data-root` to your local MILK10k dataset folder (e.g., `C:\milk10k`).

### Step 1: Visual Verification
Generate side-by-side comparison grids across all 4 variants on 20 `trainval` lesions and inspect hair-mask pixel fractions:

```powershell
python -m src.hand.check_preprocess --n 20 --dpi 300 --data-root "C:\milk10k"
```

Outputs:
* `report/figures/fig_4_preprocess_clin.png`
* `report/figures/fig_4_preprocess_derm.png`

### Step 2: Smoke Test (50 Lesions)
Verify caching, array shapes `(224, 224, 3)`, and `uint8` output before processing the full dataset:

```powershell
python -m src.hand.preprocess --variant base --limit 50 --data-root "C:\milk10k"
```

### Step 3: Full Dataset Caching
Process and cache all 5,240 lesions (10,480 images) into `data/cache/hand/<variant>/<isic_id>.npy`:

```powershell
python -m src.hand.preprocess --variant base --workers 4 --data-root "C:\milk10k"
```

*(Replace `--variant base` with `hair`, `cc`, `hair_cc`, or `all` as needed for ablation experiments.)*

---

## 5. Contract & Data Rules

* **No Label Leakage:** Never use `training_supp.csv` or `metadata.csv` as model inputs. Only `pairs.csv`, `split_v1.csv`, lesion images, and allowed `training_input.csv` columns are permitted.
* **Locked Test Set:** The 15% test split (`set == "test"`, `fold == -1`) must never be used for tuning, scaling, or model selection.
* **Contract Check:** Before opening a pull request, validate all generated outputs with:
  ```powershell
  python -m src.data.check_contract
  ```