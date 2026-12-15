"""Unit, edge-case, and contract tests for Idea 1 (view gating), Idea 2 (disagreement), and Idea 4 (exact indep PB).

Run via:
    python -m unittest tests/test_boost_ideas.py -v
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from src.common.classes import CLASSES
from src.ens import macro_f1_opt as mf
from src.ens import view_gating as vg

ROOT = Path(__file__).resolve().parents[1]


class TestExactIndepPB(unittest.TestCase):
    def test_matches_bruteforce_global_optimum(self):
        rng = np.random.default_rng(123)
        N, K = 18, 5
        logits = rng.normal(0.0, 1.5, size=(N, K))
        P = softmax(logits, axis=1)
        # Make class 3 ultra-rare and class 4 strictly zero
        P[:, 3] *= 0.03
        P[:, 4] = 0.0

        a, d, ef1 = mf.solve_exact_indep_pb_macro_f1(P)
        V = mf.apply_exact_monotone(P, a, d)

        expected_ef1s = []
        for c in range(K):
            p = P[:, c]
            order = np.argsort(-p, kind="mergesort")
            best_e = 0.0
            for k in range(1, N + 1):
                mask = np.zeros(N, dtype=bool)
                mask[order[:k]] = True
                e_k, _, _ = mf.exact_pb_class_gains(p, mask)
                if e_k > best_e:
                    best_e = e_k
            expected_ef1s.append(best_e)
            if p.max() <= 1e-12:
                self.assertTrue((V[:, c] < 0.5).all())
            else:
                pred_mask = V[:, c] >= 0.5
                e_pred, _, _ = mf.exact_pb_class_gains(p, pred_mask)
                self.assertAlmostEqual(e_pred, best_e, places=10)

        self.assertAlmostEqual(ef1, float(np.mean(expected_ef1s)), places=10)

    def test_boundary_and_edge_cases(self):
        with self.assertRaises(ValueError):
            mf.solve_exact_indep_pb_macro_f1(np.zeros((0, 3)))

        # Single-row batch
        P1 = np.array([[0.7, 0.3, 0.0]])
        a1, d1, ef1_1 = mf.solve_exact_indep_pb_macro_f1(P1)
        V1 = mf.apply_exact_monotone(P1, a1, d1)
        self.assertTrue(np.isfinite(V1).all())
        self.assertGreaterEqual(V1[0, 0], 0.5)
        self.assertLess(V1[0, 2], 0.5)
        self.assertGreater(ef1_1, 0.0)

        # All-ones column and exact ties
        P_tie = np.array([[1.0, 0.25], [1.0, 0.25], [1.0, 0.25], [1.0, 0.25]])
        at, dt, _ = mf.solve_exact_indep_pb_macro_f1(P_tie)
        Vt = mf.apply_exact_monotone(P_tie, at, dt)
        self.assertTrue((Vt[:, 0] >= 0.5).all())
        self.assertTrue(np.isfinite(Vt).all())

    def test_ties_and_low_probability_tail_exactness(self):
        # Tied interior values: solver must pick a valid tie-free cutpoint whose >=0.5 mask matches reported E[F1]
        p = np.array([0.9] * 5 + [0.35] * 8 + [0.01] * 12)
        P = np.column_stack([p, 1.0 - p])
        a, d, ef1 = mf.solve_exact_indep_pb_macro_f1(P)
        V = mf.apply_exact_monotone(P, a, d)
        e0, _, _ = mf.exact_pb_class_gains(P[:, 0], V[:, 0] >= 0.5)
        e1, _, _ = mf.exact_pb_class_gains(P[:, 1], V[:, 1] >= 0.5)
        self.assertAlmostEqual(ef1, 0.5 * (e0 + e1), places=10)

        # Low-probability tail (< 1e-4) where optimal k exceeds 32
        N = 120
        P_low = np.column_stack([np.linspace(9e-5, 7e-5, N), 1.0 - np.linspace(9e-5, 7e-5, N)])
        al, dl, _ = mf.solve_exact_indep_pb_macro_f1(P_low)
        Vl = mf.apply_exact_monotone(P_low, al, dl)
        e_sol, _, _ = mf.exact_pb_class_gains(P_low[:, 0], Vl[:, 0] >= 0.5)
        best_bf = max(mf.exact_pb_class_gains(P_low[:, 0], np.arange(N) < k)[0] for k in range(1, N + 1))
        self.assertAlmostEqual(e_sol, best_bf, places=10)

    def test_monotone_auc_invariance(self):
        rng = np.random.default_rng(7)
        N, K = 120, 6
        P = softmax(rng.normal(0, 1.2, size=(N, K)), axis=1)
        y = rng.integers(0, K, size=N)
        a, d, _ = mf.solve_exact_indep_pb_macro_f1(P)
        V = mf.apply_exact_monotone(P, a, d)
        for c in range(K):
            if len(np.unique(y == c)) == 2:
                auc_before = roc_auc_score(y == c, P[:, c])
                auc_after = roc_auc_score(y == c, V[:, c])
                self.assertAlmostEqual(auc_before, auc_after, places=11)


class TestViewGating(unittest.TestCase):
    def test_convex_gate_learns_artifact_and_improves_nll(self):
        rng = np.random.default_rng(42)
        N, K = 600, 4
        y = rng.integers(0, K, size=N)
        # Artifact indicator: when art == 1, derm is corrupted with noise; when art == -1, clin is noisy
        art = rng.choice([-1.0, 1.0], size=N)

        true_logits = np.eye(K)[y] * 2.5
        logits_c = true_logits + rng.normal(0, np.where(art < 0, 2.5, 0.3)[:, None], size=(N, K))
        logits_d = true_logits + rng.normal(0, np.where(art > 0, 2.5, 0.3)[:, None], size=(N, K))
        Pc = softmax(logits_c, axis=1)
        Pd = softmax(logits_d, axis=1)
        Lc = vg.centered_log_prob(Pc)
        Ld = vg.centered_log_prob(Pd)
        Z = np.column_stack([vg.predictive_entropy(Pd) - vg.predictive_entropy(Pc), art])

        tr, va = slice(0, 400), slice(400, 600)
        Ztr, Zva = vg._fit_impute_scale(Z[tr], Z[va])
        pars = vg.fit_convex_gated_fusion(Lc[tr], Ld[tr], Ztr, y[tr], lam_w=2.0, lam_b=20.0, class_bias=True)
        P_gated = vg.predict_convex_gated_fusion(Lc[va], Ld[va], Zva, pars, class_bias=True)
        P_static = softmax(0.5 * (Lc[va] + Ld[va]), axis=1)

        # Row sums == 1 and probabilities strictly in (0, 1)
        np.testing.assert_allclose(P_gated.sum(axis=1), np.ones(200), atol=1e-12)
        self.assertTrue((P_gated > 0).all() and (P_gated < 1).all())

        # Positive artifact weight (art > 0 => derm noisy => shift toward clin)
        self.assertGreater(pars[3][1], 0.5)

        nll_gated = float(-np.mean(np.log(np.clip(P_gated[np.arange(200), y[va]], 1e-9, 1.0))))
        nll_static = float(-np.mean(np.log(np.clip(P_static[np.arange(200), y[va]], 1e-9, 1.0))))
        self.assertLess(nll_gated, nll_static - 0.15)

    def test_nan_imputation_strictly_from_train(self):
        Z_tr = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
        Z_va = np.array([[np.nan, np.nan], [100.0, 100.0]])
        A_tr, A_va = vg._fit_impute_scale(Z_tr, Z_va)
        self.assertTrue(np.isfinite(A_tr).all() and np.isfinite(A_va).all())
        # Imputed row in Z_va uses train medians (3.0, 3.0), which equal train means -> scaled to 0.0
        np.testing.assert_allclose(A_va[0], [0.0, 0.0], atol=1e-12)

    def test_identical_views_invariant_to_gate_features(self):
        rng = np.random.default_rng(1)
        L = vg.centered_log_prob(softmax(rng.normal(size=(20, 4)), axis=1))
        pars = (1.2, np.zeros(4), np.zeros(4), np.array([2.0, -3.0]))
        P1 = vg.predict_convex_gated_fusion(L, L, np.zeros((20, 2)), pars)
        P2 = vg.predict_convex_gated_fusion(L, L, rng.normal(size=(20, 2)), pars)
        np.testing.assert_allclose(P1, P2, atol=1e-12)


class TestDisagreementUpdates(unittest.TestCase):
    def test_jsd_properties(self):
        rng = np.random.default_rng(9)
        P = softmax(rng.normal(size=(50, 11)), axis=1)
        Q = softmax(rng.normal(size=(50, 11)), axis=1)
        np.testing.assert_allclose(mf.jensen_shannon_divergence(P, P), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            mf.jensen_shannon_divergence(P, Q),
            mf.jensen_shannon_divergence(Q, P),
            atol=1e-12,
        )
        d = mf.jensen_shannon_divergence(P, Q)
        self.assertTrue((d >= 0.0).all() and (d <= np.log(2.0) + 1e-9).all())

    def test_prior_preserving_relu_shift(self):
        rng = np.random.default_rng(11)
        N = 500
        folds = np.arange(N) % 5
        p_oof = rng.uniform(0.001, 0.05, size=N)
        p_te = rng.uniform(0.001, 0.05, size=80)
        z_oof = rng.normal(0.0, 1.0, size=N)
        z_te = rng.normal(0.0, 1.0, size=80)

        out_oof, out_te, meta = mf._prior_preserving_disagreement_shift(
            p_oof, p_te, z_oof, z_te, folds, gamma=0.25, positive_only=True
        )
        self.assertTrue(np.isfinite(out_oof).all() and np.isfinite(out_te).all())
        self.assertEqual(len(meta["fold_c0"]), 5)
        # Prior closely preserved on OOF
        self.assertAlmostEqual(float(out_oof.mean()), float(p_oof.mean()), delta=0.002)
        # High-disagreement samples get boosted relative to low-disagreement samples
        hi = z_te > 1.5
        lo = z_te < -0.5
        self.assertGreater(float(np.mean(out_te[hi] / p_te[hi])), float(np.mean(out_te[lo] / p_te[lo])))

    def test_zero_cross_fold_leakage_and_extreme_gamma(self):
        rng = np.random.default_rng(21)
        N = 100
        folds = np.arange(N) % 5
        p_oof = rng.uniform(0.01, 0.05, size=N)
        p_te = rng.uniform(0.01, 0.05, size=20)
        s1 = rng.normal(0.0, 1.0, size=N)
        s2 = rng.normal(0.0, 1.0, size=N)
        y_bin = (rng.random(N) < 0.1).astype(np.float64)

        s1_pert = s1.copy()
        s1_pert[folds == 0] += 1000.0  # Perturb ONLY fold 0

        _, _, m_orig = mf._prior_preserving_disagreement_shift(
            p_oof, p_te, [s1, s2], [np.zeros(20), np.zeros(20)], folds,
            gamma="auto", positive_only=True, y_bin=y_bin, gamma_lam=5.0,
        )
        _, _, m_pert = mf._prior_preserving_disagreement_shift(
            p_oof, p_te, [s1_pert, s2], [np.zeros(20), np.zeros(20)], folds,
            gamma="auto", positive_only=True, y_bin=y_bin, gamma_lam=5.0,
        )
        # Fold 0's fitted parameters MUST be bit-identical when only fold 0 is perturbed
        self.assertEqual(m_orig["fold_gamma"][0], m_pert["fold_gamma"][0])
        self.assertEqual(m_orig["fold_c0"][0], m_pert["fold_c0"][0])

        # Extreme gamma must not crash brentq
        out_ext, out_te_ext, _ = mf._prior_preserving_disagreement_shift(
            p_oof, p_te, s1, np.zeros(20), folds, gamma=15.0, positive_only=True
        )
        self.assertTrue(np.isfinite(out_ext).all() and np.isfinite(out_te_ext).all())

    def test_auto_gamma_recovers_positive_signal(self):
        rng = np.random.default_rng(77)
        N = 800
        folds = np.arange(N) % 5
        z = rng.normal(0.0, 1.0, size=N)
        p_base = np.full(N, 0.05)
        true_p = 1.0 / (1.0 + np.exp(-(np.log(0.05 / 0.95) + 0.8 * np.maximum(z, 0.0) - 0.3)))
        y_bin = (rng.random(N) < true_p).astype(np.float64)
        out_oof, _, meta = mf._prior_preserving_disagreement_shift(
            p_base, np.full(20, 0.05), [z], [np.zeros(20)], folds,
            gamma="auto", positive_only=True, y_bin=y_bin, gamma_lam=5.0,
        )
        self.assertTrue(all(g > 0.2 for g in meta["fold_gamma"]))
        self.assertGreater(roc_auc_score(y_bin, out_oof), 0.65)

    def test_simplex_renormalization_handles_fixed_sum_gt_one(self):
        arr = np.array([[0.65, 0.55, 0.10, 0.05], [0.10, 0.20, 0.0, 0.0]], dtype=np.float64)
        mf._renormalize_simplex_fixed(arr, [0, 1])
        np.testing.assert_allclose(arr.sum(axis=1), np.ones(2), atol=1e-12)
        self.assertTrue((arr >= 0.0).all() and (arr <= 1.0).all())


class TestOfficialSubmissionsContract(unittest.TestCase):
    def test_generated_csvs_pass_isic_contract(self):
        meta_path = ROOT / "official_test" / "download" / "MILK10k_Test_Metadata.csv"
        if not meta_path.is_file():
            self.skipTest("Official test metadata not present")
        meta = pd.read_csv(meta_path, dtype={"lesion_id": str})
        expected_ids = meta["lesion_id"].drop_duplicates().tolist()

        for fname in (
            "submission_idea1_gated_pb_01.csv",
            "submission_idea2_disagree_pb_01.csv",
            "submission_boost_both_pb_01.csv",
        ):
            csv_path = ROOT / "official_test" / fname
            if not csv_path.is_file():
                self.skipTest(f"{fname} not generated yet")
            df = pd.read_csv(csv_path, dtype={"lesion_id": str})
            self.assertEqual(list(df.columns), ["lesion_id", *CLASSES], fname)
            self.assertEqual(len(df), 479, fname)
            self.assertEqual(df["lesion_id"].tolist(), expected_ids, fname)
            W = df[list(CLASSES)].to_numpy(dtype=np.float64)
            self.assertTrue(np.isfinite(W).all(), fname)
            self.assertGreaterEqual(float(W.min()), 0.0, fname)
            self.assertLessEqual(float(W.max()), 1.0, fname)
            # Every class should have at least 1 positive prediction at >= 0.5
            self.assertTrue(((W >= 0.5).sum(axis=0) >= 1).all(), f"{fname}: class with 0 positives")


if __name__ == "__main__":
    unittest.main()
