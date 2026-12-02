"""Write DUMMY prediction files in the contract format, to test the stack before real files exist.

    python -m src.ens.make_dummy --repo-root <scratch copy> raid_emb_lp_clin_01 raid_emb_lp_derm_01

Probabilities are random, mixed with the trainval label for OOF rows so scores are not flat.
Never commit the output: these are fake predictions.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common.classes import CLASSES
from src.ens.common import trainval_and_test, write_predictions


def make(repo_root, exp_id, strength, rng):
    trainval, y, test = trainval_and_test(repo_root)
    k = len(CLASSES)
    oof = rng.dirichlet(np.ones(k), size=len(y))
    oof = (1 - strength) * oof + strength * np.eye(k)[y]
    tst = rng.dirichlet(np.ones(k), size=len(test))  # test labels are never read
    write_predictions(repo_root, exp_id, trainval["lesion_id"], oof, test["lesion_id"], tst,
                      {"DUMMY": "random probabilities, do not use"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_ids", nargs="+")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--strength", type=float, default=0.3)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    for exp_id in args.exp_ids:
        make(args.repo_root, exp_id, args.strength, rng)
        print(f"dummy written: predictions/{exp_id}/")


if __name__ == "__main__":
    main()
