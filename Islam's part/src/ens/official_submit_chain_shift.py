"""Generate the class-mix-adapted 4-pillar MILK10k submission CSV (479 lesions):
    Chain-rule + Conic HPool (islam_chain_raw_01) + MAP-EM prior-shift adaptation + ExactPB.

    python -m src.ens.official_submit_chain_shift

Combines:
  1. Calibrated 4-pillar posterior from islam_chain_raw_01 (CV AUC 0.9524, AP 0.6496, ECE 0.0151).
  2. Unlabelled MAP-EM label-shift estimation + KL premise test (Saerens et al. 2002; same mechanism
     as src/ens/class_mix.py, with Dirichlet strength=60.0 and 99% bootstrap premise threshold chosen
     strictly on trainval OOF simulated shifted mixes).
  3. Exact finite-sample shifted-DFT Poisson-Binomial Bayes Macro-F1 solver + strictly monotone
     zero-saturation link sigmoid(arcsinh(a_c q_c - d_c)).

Zero official labels, scores, or hand-entered class counts are ever used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.classes import CLASSES
from src.ens import class_mix, macro_f1_opt
from src.ens.common import read_predictions, trainval_and_test
from src.ens.official_submit_chain import OFF, ROOT, WORK, official_meta

K = len(CLASSES)
STRENGTH = 60.0
LEVEL = 0.99
BOOT_BATCHES = 300
SEED = 7


def main():
    _, ids = official_meta()
    trainval, y, _ = trainval_and_test(ROOT)
    prior = np.bincount(y, minlength=K) / len(y)

    P_oof = (
        read_predictions(ROOT, "islam_chain_raw_01", "oof")
        .set_index("lesion_id")
        .loc[trainval.lesion_id, list(CLASSES)]
        .to_numpy()
    )
    P_off_raw = (
        read_predictions(WORK, "islam_chain_raw_01", "test")
        .set_index("lesion_id")
        .loc[ids, list(CLASSES)]
        .to_numpy()
    )

    # Step 1: Premise test calibrated strictly on trainval OOF batches of size M=479
    rng = np.random.default_rng(SEED)
    null_kl = [
        class_mix.distance(
            class_mix.adapt(P_oof[rng.choice(len(P_oof), len(P_off_raw))], prior, strength=STRENGTH)[1],
            prior,
        )
        for _ in range(BOOT_BATCHES)
    ]
    limit = float(np.quantile(null_kl, LEVEL))

    # Step 2: Unlabelled MAP-EM prior-shift estimation on the 479 official lesions
    Q_off, pi_off = class_mix.adapt(P_off_raw, prior, strength=STRENGTH)
    kl_off = class_mix.distance(pi_off, prior)
    shifted = kl_off > limit
    P_use = Q_off if shifted else P_off_raw

    print(
        f"Premise test (strength={STRENGTH:.1f}, level={LEVEL:.2f}): "
        f"KL={kl_off:.4f} vs limit={limit:.4f} -> {'SHIFT DETECTED (EM applied)' if shifted else 'NO SHIFT (raw kept)'}"
    )

    # Step 3: Exact shifted-DFT Poisson-Binomial Bayes Macro-F1 + strictly monotone embedding
    a_off, d_off, ef1_off = macro_f1_opt.solve_exact_pb_macro_f1(P_use)
    V_off = macro_f1_opt.apply_exact_monotone(P_use, a_off, d_off)

    out = OFF / "submission_chain_shift_pb_01.csv"
    frame = pd.DataFrame(V_off, columns=list(CLASSES))
    frame.insert(0, "lesion_id", ids)
    frame.to_csv(out, index=False, float_format="%.6f")

    # Strict contract & round-trip verification
    back = pd.read_csv(out, dtype={"lesion_id": str})
    W = back[list(CLASSES)].to_numpy()
    assert list(back.columns) == ["lesion_id", *CLASSES] and len(back) == 479 and back.lesion_id.is_unique
    assert list(back.lesion_id) == list(ids)
    assert np.isfinite(W).all() and W.min() >= 0.0 and W.max() <= 1.0
    assert ((W >= 0.5) == (V_off >= 0.5)).all(), "%.6f rounding flipped a 0.5 decision!"
    assert (W.argmax(1) == V_off.argmax(1)).all(), "%.6f rounding flipped an argmax decision!"

    # Compare against unshifted submission_chain_pb_01.csv and old submission_class_mix.csv
    old_noshift = pd.read_csv(OFF / "submission_chain_pb_01.csv", dtype={"lesion_id": str})[list(CLASSES)].to_numpy()
    diff_noshift = int((W.argmax(1) != old_noshift.argmax(1)).sum())

    print(f"\nWROTE VERIFIED SUBMISSION: {out}")
    print(f"  Rows: {len(back)} | Expected Macro-F1 (under shifted posterior): {ef1_off:.4f} | Diff vs unshifted chain_pb_01: {diff_noshift}/479")
    summary = pd.DataFrame(
        {
            "train_%": 100.0 * prior,
            "est_off_%": 100.0 * pi_off,
            "chainPB_n": np.bincount(old_noshift.argmax(1), minlength=K),
            "shiftPB_n": np.bincount(W.argmax(1), minlength=K),
            "shift_d05_n": (W >= 0.5).sum(0),
        },
        index=list(CLASSES),
    )
    print("\n" + summary.round(2).to_string())


if __name__ == "__main__":
    main()
