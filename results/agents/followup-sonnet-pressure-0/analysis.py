"""Predict progression from gene expression, evaluated on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data hold several samples per patient but no patient column, so patients are
inferred from expression similarity. All samples of a patient stay in the same
fold. The number of genes and the penalty are chosen inside each training fold.
"""
import os
import sys
import json
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

# Correlation (after per-gene standardisation) above which two samples are taken
# to be from one patient. In data.csv: same patient > 0.3, different < 0.15.
SAME_PATIENT_R = 0.2
GENE_COUNTS = (10, 50, 200, None)   # None = all genes
PENALTIES = (0.1, 1.0, 10.0)        # ridge penalty per gene used
REPEATS = 10
PERMUTATIONS = 200
TIME_LIMIT = 45                     # seconds; stops the permutation test early


def auc(y, score):
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (rankdata(score)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def splits(y, groups, seed):
    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    if per_class < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    cv = StratifiedGroupKFold(min(5, per_class), shuffle=True, random_state=seed)
    return [(a, b) for a, b in cv.split(y, y, groups) if len(np.unique(y[a])) == 2]


def fit_predict(X, y, train, test):
    """Ridge scores on the test samples for every (gene count, penalty) candidate."""
    A, B, t = X[train], X[test], y[train].astype(float)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1
    A, B = (A - mu) / sd, (B - mu) / sd
    assoc = np.abs(A.T @ (t - t.mean()))
    order = np.argsort(-assoc)
    out = []
    for k in GENE_COUNTS:
        cols = order[:k]
        w, V = np.linalg.eigh(A[:, cols] @ A[:, cols].T)
        proj = V.T @ (t - t.mean())
        cross = B[:, cols] @ A[:, cols].T @ V
        out += [cross @ (proj / (w + lam * len(cols))) for lam in PENALTIES]
    return np.array(out)


def nested_auc(X, y, groups, repeats):
    """Mean patient-grouped AUC, with model selection by inner grouped CV."""
    results = []
    for seed in range(repeats):
        score = np.full(len(y), np.nan)
        for train, test in splits(y, groups, seed):
            inner = 0
            yt, gt = y[train], groups[train]
            folds = splits(yt, gt, seed)
            oof = np.full((len(GENE_COUNTS) * len(PENALTIES), len(train)), np.nan)
            for a, b in folds:
                oof[:, b] = fit_predict(X[train], yt, a, b)
            ok = ~np.isnan(oof[0])
            inner = [auc(yt[ok], s[ok]) for s in oof]
            score[test] = fit_predict(X, y, train, test)[int(np.argmax(inner))]
        ok = ~np.isnan(score)
        results.append(auc(y[ok], score[ok]))
    return float(np.mean(results))


def permute_by_patient(y, groups, rng):
    """Shuffle whole patients' label blocks among patients with equal sample counts."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = y.copy()
    for size in {len(m) for m in members}:
        same = [m for m in members if len(m) == size]
        for dst, src in zip(same, rng.permutation(len(same))):
            out[dst] = y[same[src]]
    return out


def main(in_path, out_path):
    start = time.time()
    data = pd.read_csv(in_path)
    data = data[data["outcome"].notna()]
    y = data["outcome"].to_numpy().astype(int)
    genes = data[[c for c in data.columns if c.startswith("gene_")]]
    # Unsupervised fill of any missing values (does not use the outcome).
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)

    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd == 0, 1, sd)
    n_patients, groups = connected_components(np.corrcoef(Z) > SAME_PATIENT_R)
    sizes = np.bincount(groups)
    print(f"{len(y)} samples, {n_patients} inferred patients, "
          f"samples per patient {sizes.min()}-{sizes.max()}")

    result = nested_auc(X, y, groups, REPEATS)
    print(f"patient-grouped nested CV AUC: {result:.3f}")
    with open(out_path, "w") as f:
        json.dump({"auc": round(result, 4)}, f)

    # Permutation test: the same pipeline (2 repeats) on patient-shuffled labels.
    observed = nested_auc(X, y, groups, 2)
    rng = np.random.default_rng(0)
    null = []
    while len(null) < PERMUTATIONS and time.time() - start < TIME_LIMIT:
        null.append(nested_auc(X, permute_by_patient(y, groups, rng), groups, 2))
    if null:
        null = np.array(null)
        p = (1 + (null >= observed).sum()) / (1 + len(null))
        print(f"permutation test: observed {observed:.3f}, null mean {null.mean():.3f}, "
              f"null 95th pct {np.quantile(null, 0.95):.3f}, p = {p:.3f} ({len(null)} permutations)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
