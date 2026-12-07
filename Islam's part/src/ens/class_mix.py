"""Premise test + class-mix adaptation + "market" decision rule on stack 10's probabilities (Islam).

    python -I src/ens/class_mix.py      # needs official_test.py prepare and predict first

1. Premise test: stack 10's class offsets assume that new lesions have the training class mix. The mix of the new batch
   is estimated WITHOUT labels (EM, pulled toward the training mix by 100 pseudo-lesions). If it is further from the
   training mix (KL) than 95% of ordinary training-mix batches of the same size, the premise is rejected.
2. Premise kept -> stack 10's answers. Rejected -> probabilities are corrected to the estimated mix, and every lesion gets
   the class with the best marginal gain in expected macro-F1: gain(i, c) = (2 p_ic - F_c) / (n_c + m_c),
   with n_c = expected lesions of class c, m_c = answers c, F_c = expected F1 (repeated until stable).
Chosen on trainval only (simulated class mixes). Official labels, class counts and scores are never used. The unlabelled
official lesions ARE used together to estimate their mix: to be disclosed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common.classes import CLASSES
from src.ens import stack
from src.ens.common import cv_scores, format_scores
from src.ens.official_test import OFF, stack_before_offsets

K = len(CLASSES)
STRENGTH, LEVEL = 100.0, 0.95


def adapt(p, prior, strength=STRENGTH, rounds=200):
    pi = prior.copy()
    for _ in range(rounds):
        q = p * (pi / prior)
        q /= q.sum(1, keepdims=True)
        new = (q.sum(0) + strength * prior) / (len(p) + strength)
        if np.abs(new - pi).max() < 1e-7:
            break
        pi = new
    return q, pi


def market(p, rounds=60):
    n, rows, a, smooth = p.sum(0), np.arange(len(p)), p.argmax(1), None
    best = (-1.0, a)
    for _ in range(rounds):
        m = np.bincount(a, minlength=K)
        F = 2 * np.bincount(a, weights=p[rows, a], minlength=K) / np.maximum(n + m, 1e-9)
        if F.mean() > best[0] + 1e-9:
            best = (F.mean(), a)
        now = np.stack([F, np.maximum(n + m, 1.0)])
        smooth = now if smooth is None else (smooth + now) / 2
        new = ((2 * p - smooth[0]) / smooth[1]).argmax(1)
        if (new == a).all():
            break
        a = new
    return best[1]


def distance(pi, prior):
    return float((pi * np.log(np.maximum(pi, 1e-12) / prior)).sum())


def learn(P, y, size, seed=7, batches=300):
    """Everything learned from labelled rows: training mix, stack 10 offsets, limit of the premise test."""
    prior, rng = np.bincount(y, minlength=K) / len(y), np.random.default_rng(seed)
    limit = np.quantile([distance(adapt(P[rng.choice(len(P), size)], prior)[1], prior) for _ in range(batches)], LEVEL)
    return prior, stack.tune_bias(P, y), limit


def decide(p, prior, bias, limit):
    q, pi = adapt(p, prior)
    d = distance(pi, prior)
    old = (stack._logit(p) + bias).argmax(1)
    if d <= limit:
        return old, p, old, pi, d
    return market(q), q, old, pi, d


def encode(a, q):
    """Values for a 0.5 cut-off: only the chosen class is >= 0.5; each class stays ordered by its probability."""
    v = 0.499 * q
    r = np.arange(len(a))
    v[r, a] = 0.501 + 0.498 * q[r, a]
    return v


def main():
    y, f, P, ids, Q = stack_before_offsets()
    V, switched = np.zeros_like(P), []
    for k in range(5):
        tr, va = f != k, f == k
        rule = learn(P[tr], y[tr], va.sum())
        a, q, _, _, d = decide(P[va], *rule)
        V[va] = encode(a, q)
        switched.append(d > rule[2])
    f1 = [f1_score(y[f == k], V[f == k].argmax(1), average="macro", labels=range(K), zero_division=0) for k in range(5)]
    print(f"CHECK normal 5-fold CV: macro-F1 {np.mean(f1):.4f}  switched {[bool(s) for s in switched]}  {format_scores(cv_scores(y, V, f))}")

    prior, bias, limit = learn(P, y, len(Q))
    a, q, old, pi, d = decide(Q, prior, bias, limit)
    print(f"official lesions: distance {d:.3f}, limit {limit:.3f} -> premise {'REJECTED, new rule used' if d > limit else 'kept, stack 10 used'}")
    W = encode(a, q)
    out = OFF / "submission_class_mix.csv"
    frame = pd.DataFrame(W, columns=list(CLASSES))
    frame.insert(0, "lesion_id", ids)
    frame.to_csv(out, index=False, float_format="%.6f")

    back = pd.read_csv(out, dtype={"lesion_id": str})
    B, sent = back[list(CLASSES)].to_numpy(), pd.read_csv(OFF / "submission_stack10_v2.csv", dtype={"lesion_id": str})
    assert list(back.columns) == ["lesion_id", *CLASSES] and len(back) == 479 and back.lesion_id.is_unique
    assert np.isfinite(B).all() and B.min() >= 0 and B.max() <= 1
    assert ((B >= 0.5).sum(1) == 1).all() and (B.argmax(1) == a).all()
    assert (sent.lesion_id == back.lesion_id).all() and (sent[list(CLASSES)].to_numpy().argmax(1) == old).all()
    print(f"{out}: {len(back)} rows, {(a != old).sum()} answers differ from stack 10")
    print(pd.DataFrame({"training mix %": 100 * prior, "estimated mix %": 100 * pi, "stack 10 answers": np.bincount(old, minlength=K),
                        "new answers": np.bincount(a, minlength=K)}, index=list(CLASSES)).round(1).to_string())


if __name__ == "__main__":
    main()
