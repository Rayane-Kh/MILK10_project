# Islam's part: tabular models, ensembles and fusion

MILK10k project, UMBB Master 2 I2A. Start with `report/section6_islam.pdf`.

## Main results

5-fold cross-validation on the 4,454 trainval lesions. All 48 experiments are in `results/all_models_table.csv`.

| Model | Folder in `predictions/` | AUC | AP | Macro-F1 |
|---|---|---|---|---|
| Tabular XGBoost | `islam_tab_xgb_01` | 0.847 | 0.351 | 0.333 |
| Random forest (bagging) | `islam_bag_rf_01` | 0.875 | 0.449 | 0.272 |
| XGBoost (boosting) | `islam_boost_xgb_01` | 0.887 | 0.452 | 0.407 |
| Early fusion, DINOv2 | `islam_concat_lr_01` | 0.891 | 0.467 | 0.418 |
| Required 3-model stack | `islam_stack_lr_01` | 0.907 | 0.481 | 0.450 |
| Stack 10 | `islam_stack_lr_10` | 0.929 | 0.582 | 0.548 |
| **Final model, one lesion at a time** | `islam_chain_pb_ind_01` | 0.952 | 0.650 | 0.582 |
| **Final model, whole batch** | `islam_chain_pb_01` | 0.952 | 0.650 | 0.612 |

**For the final internal test, use `islam_chain_pb_ind_01`.** The contract says that test predictions are never used to fit thresholds (section 6). The batch version sets its decision rule from the unlabelled test predictions, so it does not follow that rule.

## Required files (task sheet, section 4)

| Required | Where |
|---|---|
| Tabular features | `features/tab_demo.npz`, `tab_monet.npz`, `tab_all.npz` |
| Tabular model and MONET ablation | `predictions/islam_tab_xgb_01`, `_demo_01`, `_monet_01` |
| Bagging and boosting | `predictions/islam_bag_rf_01`, `islam_boost_*` |
| OOB error | `notes` in `results/islam_bag_rf_01.json` |
| Concatenation fusion | `predictions/islam_concat_*` |
| Stack (OOF + test) | `predictions/islam_stack_lr_01` |
| Stacking script with leakage checks | `src/ens/stack.py` |
| Table of all models | `results/all_models_table.csv` |
| Report section 6 and figure | `report/` (the figure is drawn by `python -m src.ens.make_figure`) |

Also here: `defense_notes.md`, and `isic_submissions/` with the three files sent to ISIC and a fourth that has not been sent.

Not Islam's work, included because the code needs it: `features/emb_dinov2s_*` and `predictions/raid_*` (Raid), `splits/` and `src/common/` (team).

## Run it again

From this folder, in Git Bash, with `requirements.txt` installed:

    python -m src.ens.tabular train configs/islam_tab_xgb_01.yaml
    python -m src.ens.bagging_boosting configs/islam_bag_rf_01.yaml configs/islam_boost_xgb_01.yaml
    python -m src.ens.concat_fusion configs/islam_concat_lr_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_01.yaml
    python -m src.ens.stack configs/islam_stack_lr_10.yaml

Final model (the first line downloads the MAGEN-O-MAKE encoder if it is not on the computer):

    python -m src.ens.rare_geometry configs/islam_vmf_*.yaml configs/islam_kde_*.yaml configs/islam_wlr_*.yaml configs/islam_zslse_omake_clin_01.yaml
    python -m src.ens.macro_f1_opt configs/islam_chain_raw_01.yaml configs/islam_chain_pb_ind_01.yaml configs/islam_chain_pb_01.yaml

The images are not in this folder. They are only needed to extract the embeddings again and to rebuild the ISIC files.

**On GitHub, two things are missing on purpose:** the feature files `features/*.npz` (the contract keeps them out of Git; ask Islam for them, sizes and checksums are in `features/README.md`) and Raid's `predictions/raid_*`. Put them back in place before running the commands above.
