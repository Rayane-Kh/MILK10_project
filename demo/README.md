# MILK10k demo (Streamlit)

The demo shows saved predictions only; no model runs.

## Run it

```bash
cd milk10k_demo
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501.

## Optional: show the photos of every lesion

The `data/images` folder holds the photos of the 22 demo cases and of their CBIR neighbours. To see the photos of any of the 786 internal-test lesions, point the app to your full image folder before starting it:

```bash
# Windows (PowerShell)
$env:MILK10K_IMAGES="C:\path\to\MILK10k_pr\images"
# macOS/Linux
export MILK10K_IMAGES=/path/to/MILK10k_pr/images
streamlit run app.py
```

## Pages

1. Overview: the task, key numbers, the four pipelines
2. Lesion explorer: the two images and the four models' probabilities, with the 0.5 rule
3. Error cases + CBIR: misclassified lesions and their 5 most similar training lesions
4. Metrics: main table, significance tests, per-class Dice, confusion matrices, ROC, t-SNE
5. ISIC leaderboard: official scores and the reference entries

## Demo v2

`app_v2.py` merges the Lesion explorer and the CBIR page into one page with two modes:
1. Internal test: choose a class, then any of its lesions
2. Error cases: choose an error type, then a lesion

Run it with `streamlit run app_v2.py`.
