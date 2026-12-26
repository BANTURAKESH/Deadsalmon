"""Voice-recording classifier: does the recording predict `outcome`?

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Several recordings can come from the same person, so a plain stratified split
leaks repeats between train and test and overstates the AUC. The script:
  1. guesses repeat groups from the measurements (deadsalmon.find_groups),
  2. also joins rows whose feature profiles are near-duplicates
     (Pearson correlation > CORR_LINK across features, after quantile
     normalisation), since the guess can miss repeats,
  3. runs stratified group 5-fold CV so every group sits in one fold.

Model: ExtraTrees with fixed hyperparameters (no tuning on the outcome).
Estimate: out-of-fold AUC, averaged over N_REPEATS fold splits.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import radius_neighbors_graph
from sklearn.preprocessing import QuantileTransformer

from deadsalmon import find_groups

N_SPLITS = 5
N_REPEATS = 3
RANDOM_STATE = 0
CORR_LINK = 0.8  # rows with feature correlation above this are treated as one person


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    drop = [c for c in ("sample_id", "outcome") if c in df.columns]
    X = df.drop(columns=drop).to_numpy(dtype=float)
    return X, y


def repeat_groups(X):
    """Groups of rows that are probably the same person."""
    guess = np.asarray(find_groups(X).groups)
    Z = QuantileTransformer(n_quantiles=200, output_distribution="normal").fit_transform(X)
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
    Z = Z - Z.mean(axis=1, keepdims=True)  # row-centre so cosine similarity = correlation
    # cosine distance < 1 - CORR_LINK  <=>  correlation > CORR_LINK
    near = radius_neighbors_graph(Z, radius=1 - CORR_LINK, metric="cosine", mode="connectivity")
    near = near.tocoo()
    keep = near.row != near.col
    rows, cols = [near.row[keep]], [near.col[keep]]
    # tie every row to the first row of its guessed group
    n = len(guess)
    first = {}
    for i, g in enumerate(guess):
        first.setdefault(g, i)
    rows.append(np.arange(n))
    cols.append(np.array([first[g] for g in guess]))
    r, c = np.concatenate(rows), np.concatenate(cols)
    adj = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels


def make_model():
    return ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def grouped_cv_auc(X, y, groups):
    """Mean over repeats of the out-of-fold AUC from grouped stratified CV."""
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        oof = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), [float(a) for a in aucs]


def bootstrap_ci(X, y, groups, n_boot=200, seed=0):
    """Approximate 95% interval: out-of-fold AUC resampled over groups (one CV split)."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)
    oof = np.zeros(len(y))
    for train, test in cv.split(X, y, groups):
        model = make_model()
        model.fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], oof[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    groups = repeat_groups(X)

    auc, per_repeat = grouped_cv_auc(X, y, groups)
    print("rows=%d features=%d positives=%d groups=%d" % (len(y), X.shape[1], y.sum(), len(np.unique(groups))))
    print("grouped CV AUC per repeat:", [round(a, 4) for a in per_repeat])
    print("grouped CV AUC (mean): %.4f" % auc)
    lo, hi = bootstrap_ci(X, y, groups)
    print("bootstrap 95%% interval over groups: %.3f to %.3f" % (lo, hi))

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    main()
