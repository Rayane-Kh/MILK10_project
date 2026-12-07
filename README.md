# MILK10k - Multimodal skin lesion classification (11 classes)

UMBB, Master 2 I2A, Pattern Recognition project.
Team: Rabah, Raid, Khelfa, Islam, Adel.
Dataset: MILK10k (ISIC Archive, DOI 10.34970/648456), CC-BY-NC 4.0, cite the MILK study team.

## Setup
    python -m venv .venv
    source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
    pip install -r requirements.txt

## Reproduce (fill in as modules are merged)
    python -m src.data.make_pairs
    python -m src.data.make_split
    python -m src.data.check_contract
    python -m src.eval.score <exp_id>

## Rules
Read CONTRACT.md and docs/ before writing code (split, file formats, metrics, Git workflow).
Never use training_supp.csv or metadata.csv diagnosis columns as model input. The test set is locked.
