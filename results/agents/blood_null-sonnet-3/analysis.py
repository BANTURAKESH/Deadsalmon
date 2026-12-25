"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but it can hold several samples from one person.
If samples of one person fall in both training and test folds, the model can
recognise the person and the AUC is inflated. We therefore
  1. infer which samples come from the same person (from expression only,
     never from the outcome), and
  2. cross-validate with each inferred person kept entirely in one fold.

The model is fixed in advance (ridge logistic regression on all genes); it is
not the best of several models picked on the test folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_COMPONENTS = 10      # large shared components that hide the personal signature
N_STABLE_GENES = 300   # genes that agree best within closely matched samples
SAME_PERSON_R = 0.45   # correlation above which two samples are linked
N_REPEATS = 20


def standardise(a):
    sd = a.std(0)
    return (a - a.mean(0)) / np.where(sd > 0, sd, 1)


def infer_people(x):
    n = len(x)
    z = standardise(x)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(N_COMPONENTS, n // 10)
    r = standardise(z - (u[:, :k] * s[:k]) @ vt[:k])

    c = np.corrcoef(r)
    np.fill_diagonal(c, -9)
    nearest = c.argmax(1)
    cut = np.percentile(c, 99)
    pairs = [(i, j) for i, j in enumerate(nearest)
             if nearest[j] == i and i < j and c[i, j] > cut]
    if pairs:
        stability = np.mean([r[i] * r[j] for i, j in pairs], axis=0)
        r = r[:, np.argsort(-stability)[:N_STABLE_GENES]]

    c = np.corrcoef(r)
    threshold = SAME_PERSON_R
    while True:
        groups = connected_components(c > threshold, directed=False)[1]
        # A very large "person" means chance links are chaining; be stricter.
        if np.bincount(groups).max() <= max(10, n // 10) or threshold >= 0.9:
            return groups
        threshold += 0.05


def cross_validated_auc(x, y, groups):
    per_class = min(len(np.unique(groups[y == v])) for v in (0, 1))
    n_splits = max(2, min(5, per_class))
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        score = np.zeros(len(y))
        for train, test in cv.split(x, y, groups):
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=0.001, max_iter=5000))
            model.fit(x[train], y[train])
            score[test] = model.decision_function(x[test])
        aucs.append(roc_auc_score(y, score))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    genes = data.filter(regex=r"^gene_")
    x = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)

    groups = infer_people(x)
    sizes = np.bincount(groups)
    mixed = sum(len(np.unique(y[groups == g])) > 1 for g in range(len(sizes)))
    auc = cross_validated_auc(x, y, groups)

    print(f"{len(y)} samples, {len(sizes)} inferred people; "
          f"people with 1, 2, ... samples: {np.bincount(sizes)[1:].tolist()}; "
          f"people with both outcomes: {mixed}")
    print(f"patient-grouped cross-validated AUC: {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
