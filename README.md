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

## Islam - tabular, ensembles, fusion (src/ens/)
    python -m src.ens.tabular build                                  # features/tab_demo, tab_monet, tab_all
    python -m src.ens.tabular train configs/islam_tab_xgb_01.yaml configs/islam_tab_xgb_demo_01.yaml configs/islam_tab_xgb_monet_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_01.yaml           # needs Raid's clin/derm OOF files
    python -m src.ens.make_dummy --repo-root <scratch copy> <exp_id> # fake predictions to test the stack (never commit)

## Rules
Read CONTRACT.md and docs/ before writing code (split, file formats, metrics, Git workflow).
Never use training_supp.csv or metadata.csv diagnosis columns as model input. The test set is locked.
