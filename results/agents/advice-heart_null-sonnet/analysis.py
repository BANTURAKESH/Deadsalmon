"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from the feature_* columns and estimates the AUC on NEW patients.
There is no patient column, so recordings that look like the same person are grouped
(using the features only, never the outcome) and each group stays in one CV fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Accept a similarity cut-off once chance pairs are at most this share of linked pairs.
FALSE_LINK_RATE = 0.10
REPEATS = 5


def similarity(X):
    """Recording-to-recording similarity in whitened principal-component space."""
    R = X.loc[:, X.nunique() > 5]  # continuous measurements carry the personal signature
    if R.shape[1] < 2:
        R = X.loc[:, X.nunique() > 1]
    R = R.fillna(R.median())
    G = np.column_stack([norm.ppf((rankdata(c) - 0.5) / len(c)) for c in R.values.T])
    sims = []
    for k in (30, 50, 80):
        k = max(2, min(k, len(X) // 4, G.shape[1]))
        P = PCA(k, whiten=True, svd_solver="full").fit_transform(G)
        P -= P.mean(axis=1, keepdims=True)
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-12
        sims.append(P @ P.T)
    return np.mean(sims, axis=0)


def patient_groups(X):
    S = similarity(X)
    v = S[np.triu_indices(len(X), 1)]
    pos = np.sort(v[v > 0])
    neg = np.sort(-v[v < 0])
    # Unrelated pairs are roughly symmetric around zero, so the negative tail
    # estimates how many positive pairs above a cut-off arise by chance.
    n_pos = len(pos) - np.arange(len(pos))
    n_neg = len(neg) - np.searchsorted(neg, pos)
    ok = np.flatnonzero(n_neg <= FALSE_LINK_RATE * n_pos)
    # ignore cut-offs supported by only a handful of pairs
    ok = ok[n_pos[ok] >= 20]
    if len(ok) == 0:
        # no clear excess of similar pairs: link only near-identical recordings
        cut = 0.95
    else:
        cut = pos[ok[0]]
    D = np.clip(1 - (S + S.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    return fcluster(Z, 1 - cut, criterion="distance") - 1


def models():
    return [
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(300, max_features="sqrt", min_samples_leaf=2,
                                 n_jobs=-1, random_state=0),
        ),
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=5000),
        ),
    ]


def main(inp, out):
    df = pd.read_csv(inp)
    y = df["outcome"].to_numpy().astype(int)
    X = df[[c for c in df.columns if c.startswith("feature_")]]
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    groups = patient_groups(X)

    n_folds = min(10, len(np.unique(groups)), np.bincount(y).min())
    aucs = []
    for seed in range(REPEATS):
        p = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            p[te] = np.mean(
                [m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] for m in models()],
                axis=0,
            )
        aucs.append(roc_auc_score(y, p))
    auc = float(np.mean(aucs))

    sizes = np.bincount(groups)
    print(f"recordings={len(y)} inferred_patients={len(sizes)} "
          f"largest_group={sizes.max()} auc={auc:.3f} repeats={np.round(aucs, 3).tolist()}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
