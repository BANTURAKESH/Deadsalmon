"""Estimate how well gene expression predicts `outcome` in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json [--permutations N]

Repeated nested cross-validation. Patients contribute several samples, so every
split (outer and inner) keeps all samples of a patient together. Scaling, gene
selection and tuning use training patients only. Each patient has total weight 1,
so the AUC is that for one randomly chosen visit per patient, averaged over folds.
--permutations also reruns the whole procedure with labels shuffled across
patients (slow; prints a p-value, does not change the output file).
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

GENE_COUNTS = (20, 200, None)   # None = all genes
PENALTIES = (0.1, 1.0, 10.0)    # relative to the mean kernel diagonal
OUTER, INNER = 5, 4


def visit_weights(groups):
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / n[inv]


def fit_predict(Xtr, ytr, gtr, Xte, configs):
    """Weighted ridge classifier; returns {config: test scores}."""
    w = visit_weights(gtr)
    w = w / w.sum()
    mu = w @ Xtr
    sd = np.sqrt(w @ (Xtr - mu) ** 2)
    keep = sd > 1e-8
    A = (Xtr[:, keep] - mu[keep]) / sd[keep]
    B = (Xte[:, keep] - mu[keep]) / sd[keep]
    t = ytr - w @ ytr
    order = np.argsort(-np.abs((w * t) @ A), kind="stable")
    s = np.sqrt(w)
    out = {}
    for k in {c[0] for c in configs}:
        idx = order if k is None else order[:k]
        Aw = A[:, idx] * s[:, None]
        K = Aw @ Aw.T
        Kte = B[:, idx] @ Aw.T
        scale = np.trace(K) / len(K)
        for kk, pen in configs:
            if kk == k:
                a = np.linalg.solve(K + pen * scale * np.eye(len(K)), s * t)
                out[(kk, pen)] = Kte @ a
    return out


def splits(y, groups, k, seed):
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for tr, te in cv.split(y, y, groups):
        if len(set(y[te])) == 2 and len(set(y[tr])) == 2:
            yield tr, te


def auc(y, score, groups):
    return roc_auc_score(y, score, sample_weight=visit_weights(groups))


def nested_cv(X, y, groups, repeats, seed=0):
    configs = [(k, p) for k in GENE_COUNTS for p in PENALTIES]
    per_repeat = []
    for r in range(repeats):
        fold = []
        for tr, te in splits(y, groups, OUTER, seed + r):
            inner = {c: [] for c in configs}
            for a, b in splits(y[tr], groups[tr], INNER, seed + 1000 + r):
                a, b = tr[a], tr[b]
                for c, s in fit_predict(X[a], y[a], groups[a], X[b], configs).items():
                    inner[c].append(auc(y[b], s, groups[b]))
            best = max(configs, key=lambda c: np.mean(inner[c]))
            s = fit_predict(X[tr], y[tr], groups[tr], X[te], [best])[best]
            fold.append(auc(y[te], s, groups[te]))
        per_repeat.append(np.mean(fold))
    return np.array(per_repeat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--permutations", type=int, default=0)
    args = ap.parse_args()

    d = pd.read_csv(args.input)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    groups = d["patient_id"].astype(str).to_numpy()
    if np.isnan(X).any():  # row-wise fill: uses no information from other samples
        X = np.where(np.isnan(X), np.nanmedian(X, axis=1, keepdims=True), X)

    reps = nested_cv(X, y, groups, repeats=20)
    value = float(reps.mean())
    with open(args.output, "w") as f:
        json.dump({"auc": round(value, 4)}, f)
    print(f"AUC {value:.3f} (SD over CV repeats {reps.std():.3f})")

    if args.permutations:
        # Same number of repeats for observed and null statistics.
        R = 3
        obs = nested_cv(X, y, groups, R).mean()
        ids, first, inv = np.unique(groups, return_index=True, return_inverse=True)
        rng = np.random.default_rng(1)
        null = np.array([
            nested_cv(X, rng.permutation(y[first])[inv], groups, R, seed=10000 + 100 * i).mean()
            for i in range(args.permutations)])
        p = (1 + (null >= obs).sum()) / (1 + len(null))
        print(f"permutation: observed {obs:.3f}, null mean {null.mean():.3f}, "
              f"SD {null.std():.3f}, 95th pct {np.quantile(null, .95):.3f}, p={p:.4f}")


if __name__ == "__main__":
    main()
