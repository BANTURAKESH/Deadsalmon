"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on mice not seen in training, for predicting `outcome` from protein levels.

The file holds repeated measurements of each mouse but no mouse identifier. Splitting rows at
random would put the same mouse in training and test. So the mice are first recovered from the
protein profiles (outcome is never used for this), then whole mice are held out.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    X = X.loc[:, X.notna().any() & (X.nunique() > 1)]
    return X, d["outcome"].astype(int).to_numpy()


def whiten(Z, g, shrink=0.1):
    """Rescale so that variation between repeats of the same mouse is isotropic, unit size."""
    R = Z - pd.DataFrame(Z).groupby(g).transform("mean").to_numpy()
    S = R.T @ R / max(len(R) - len(np.unique(g)), 1)
    S = (1 - shrink) * S + shrink * np.trace(S) / len(S) * np.eye(len(S))
    w, V = np.linalg.eigh(S)
    return Z @ V / np.sqrt(w)


def recover_mice(X):
    """Label-blind grouping of rows into mice. Returns (group ids, repeats per mouse)."""
    X = X.loc[:, ~X.T.duplicated()]
    miss = X.isna().to_numpy(float)
    Z = X.fillna(X.median())
    Z = ((Z - Z.mean()) / Z.std()).to_numpy().clip(-5, 5)
    n = len(Z)
    g = fcluster(linkage(Z, "average"), max(n // 3, 2), "maxclust")
    for frac in (4.5, 6, 7.5, 9, 11, 15, 15, 15):
        # which proteins are missing is mostly constant within a mouse, so it helps too
        Q = np.hstack([whiten(Z, g), miss * np.sqrt(Z.shape[1]) / 3])
        g = fcluster(linkage(Q, "ward"), max(int(n / frac), 2), "maxclust")
    # repeats per mouse = the cluster size that covers most rows
    sizes = np.bincount(g)[1:]
    cap = int(np.bincount(sizes, weights=sizes).argmax())
    return capped_ward(Q, cap), cap


def capped_ward(Q, cap):
    """Ward agglomeration in which no cluster may exceed `cap` rows."""
    n = len(Q)
    sq = (Q ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None] - 2 * Q @ Q.T, 0) / 2
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    g = np.arange(n)
    while True:
        i, j = np.unravel_index(D.argmin(), D.shape)
        d = D[i, j]
        if not np.isfinite(d):
            return g
        a, b = size[i], size[j]
        new = np.full(n, np.inf)
        ok = np.isfinite(D[i]) & np.isfinite(D[j]) & (a + b + size <= cap)
        s = size[ok]
        new[ok] = ((a + s) * D[i, ok] + (b + s) * D[j, ok] - s * d) / (a + b + s)
        D[i], D[:, i] = new, new
        D[j], D[:, j] = np.inf, np.inf
        size[i], size[j] = a + b, np.inf
        g[g == j] = i


def model():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def grouped_auc(X, y, g, make=model, repeats=10, k=5):
    """Mean held-out AUC over repeated k-fold CV with whole mice held out."""
    aucs = []
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=r).split(X, y, g):
            if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
                p = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs))


def main():
    X, y = load(sys.argv[1])
    g, cap = recover_mice(X)
    auc = grouped_auc(X.to_numpy(), y, g)
    print(f"{len(y)} rows, {len(set(g))} inferred mice, ~{cap} repeats each, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
