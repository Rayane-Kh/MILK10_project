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
    python -m src.ens.bagging_boosting configs/islam_bag_rf_01.yaml configs/islam_boost_ada_01.yaml configs/islam_boost_gb_01.yaml configs/islam_boost_xgb_01.yaml
    python -m src.ens.concat_fusion configs/islam_concat_lr_01.yaml configs/islam_concat_mlp_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_01.yaml           # final stack (02, 03 = ablations); needs Raid's clin/derm OOF files
    python -m src.ens.make_dummy --repo-root <scratch copy> <exp_id> # fake predictions to test the stack (never commit)
    python -m src.ens.attributes configs/islam_attr_auto_01.yaml configs/islam_attr_manual_01.yaml configs/islam_attr_none_01.yaml
                                                                     # rare classes as intersections of groups (auto / official-definition / ablation)

Small classes (augmented views of existing images + class definitions) -> stack 10:

    python -m src.ens.rare_aug extract                               # features/aug_omake_rare.npz (~10 min CPU)
    python -m src.ens.rare_aug zeroshot configs/islam_zs_omake_clin_01.yaml configs/islam_zs_omake_derm_01.yaml
    python -m src.ens.rare_aug probe configs/islam_augdef_lp_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_10.yaml

Group decomposition on any other dataset (numpy only, no contract files needed):

    from src.ens.attributes import fit_attribute_model
    predict, info = fit_attribute_model(X_train, y_train, n_classes, taxonomy="auto")  # or {"group": [class ids]}
    proba = predict(X_new)                                                              # (n, n_classes), rows sum to 1

## Rules
Read CONTRACT.md and docs/ before writing code (split, file formats, metrics, Git workflow).
Never use training_supp.csv or metadata.csv diagnosis columns as model input. The test set is locked.
