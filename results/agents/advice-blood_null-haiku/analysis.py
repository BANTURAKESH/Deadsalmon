"""Estimate how well gene expression predicts `outcome`.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <number>} to OUTPUT.json, where the number is a cross-validated
AUC estimate for new patients.

Method
- Features: every column that is not `sample_id` or `outcome` (the gene columns).
- Same-individual safeguard: the file has no patient ID, so rows that look like
  repeat samples from one person are found from their profiles. Genes are
  centred within each outcome class, rows are correlated, and pairs above
  NEAR_DUP_R are linked. Each connected component becomes one CV group, and
  all members of a group go to the same fold.
- Model: standardise genes, then L2 logistic regression. C is chosen by an
  inner grouped CV on each training fold only, so the test folds never tune it.
- Estimate: repeated StratifiedGroupKFold (5 folds x REPEATS). For each repeat,
  the out-of-fold predictions are scored with ROC AUC. The reported value is
  the mean over repeats.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

NEAR_DUP_R = 0.7
REPEATS = 5
C_GRID = [0.01, 0.1, 1.0]


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    y = df["outcome"].astype(int).to_numpy()
    feat_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(dtype=float)
    return X, y


def same_individual_groups(X, y):
    """Link rows whose class-centred gene profiles are near-identical."""
    R = np.empty_like(X)
    for c in np.unique(y):
        m = y == c
        mu = X[m].mean(0)
        sd = X[m].std(0)
        sd[sd == 0] = 1.0
        R[m] = (X[m] - mu) / sd
    norms = np.linalg.norm(R, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    R = R / norms
    C = R @ R.T
    np.fill_diagonal(C, 0.0)
    n, labels = connected_components(csr_matrix(C > NEAR_DUP_R), directed=False)
    return n, labels


def main(inp, outp):
    X, y = load(inp)
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")

    n_groups, groups = same_individual_groups(X, y)
    sizes = np.bincount(groups)
    print(f"rows={len(y)} genes={X.shape[1]} positives={int(y.sum())} "
          f"groups={n_groups} groups_with_>1_row={(sizes > 1).sum()} "
          f"largest_group={sizes.max()}")

    rep_aucs = []
    for rep in range(REPEATS):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        oof = np.zeros(len(y))
        for tr, te in outer.split(X, y, groups):
            pipe = make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=5000))
            search = GridSearchCV(
                pipe,
                {"logisticregression__C": C_GRID},
                cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=rep),
                scoring="roc_auc",
            )
            search.fit(X[tr], y[tr], groups=groups[tr])
            oof[te] = search.predict_proba(X[te])[:, 1]
        rep_aucs.append(roc_auc_score(y, oof))

    auc = float(np.mean(rep_aucs))
    print("per-repeat AUC:", np.round(rep_aucs, 4).tolist())
    print(f"estimated AUC: {auc:.4f}")
    with open(outp, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
