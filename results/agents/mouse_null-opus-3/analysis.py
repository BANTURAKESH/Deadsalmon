"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are repeated measurements of a smaller number of mice, but the file has no
mouse ID. Random row-wise CV would put the same mouse in train and test, so:
 1. rebuild mouse groups from the protein values and missingness (never the outcome);
 2. estimate AUC by cross-validation that holds out whole mice, with imputation,
    scaling and the penalty chosen inside each training fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
CS = (0.0003, 0.003, 0.03, 0.3)
REPEATS = 10


def log_features(df):
    return np.log(df.filter(regex=r"^feature_").clip(lower=0.03))


def whiten(Z, c, a=0.05):
    """Rescale so that the pooled within-cluster noise is roughly spherical."""
    R = Z - pd.DataFrame(Z).groupby(c).transform("mean").values
    S = R.T @ R / max(len(Z) - len(np.unique(c)), 1)
    S = (1 - a) * S + a * np.trace(S) / len(S) * np.eye(len(S))
    w, V = np.linalg.eigh(S)
    return Z @ V / np.sqrt(np.maximum(w, 1e-9))


def infer_mice(L, per_mouse=15):
    """Label-free mouse groups. 15 measurements per mouse is the replicate count
    seen in the data (missing values and tight clusters come in blocks of 15)."""
    n = len(L)
    k = max(2, int(np.ceil(n / per_mouse)))
    iqr = (L.quantile(.75) - L.quantile(.25)).replace(0, 1)
    F = L.fillna(L.median())
    Z = ((F - L.median()) / iqr).clip(-4, 4).fillna(0).values
    M = L.isna().values.astype(float)
    Z = np.hstack([Z, M[:, M.mean(0) > 0.02]])
    c = fcluster(linkage(Z, "ward"), min(n, int(2.5 * k)), "maxclust")
    for it in range(12):
        W = whiten(Z, c)
        T = linkage(W, "ward")
        c = fcluster(T, max(k, int(k * (2.4 - 0.15 * it))), "maxclust")
    # cut fine (pure pieces), then join nearest pieces while they fit in one mouse
    W = whiten(Z, c)
    c = fcluster(linkage(W, "ward"), min(n, int(1.5 * k)), "maxclust")
    ids = np.unique(c)
    size = np.array([(c == i).sum() for i in ids], float)
    cen = np.array([W[c == i].mean(0) for i in ids])
    lab = np.searchsorted(ids, c)
    while True:
        D = ((cen[:, None] - cen[None]) ** 2).sum(-1)
        D[(size[:, None] + size[None]) > per_mouse] = np.inf
        D[size == 0] = np.inf
        D[:, size == 0] = np.inf
        np.fill_diagonal(D, np.inf)
        if (size > 0).sum() <= 2 or not np.isfinite(D.min()):
            return lab
        i, j = np.unravel_index(D.argmin(), D.shape)
        cen[i] = (size[i] * cen[i] + size[j] * cen[j]) / (size[i] + size[j])
        size[i] += size[j]
        size[j] = 0
        lab[lab == j] = i


def model(C):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=C, max_iter=500))


def folds(X, y, g, k, seed):
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g):
        if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
            yield tr, te


def fit_tuned(X, y, g, seed):
    s = np.zeros(len(CS))
    for tr, te in folds(X, y, g, 4, seed):
        s += [roc_auc_score(y[te], model(C).fit(X[tr], y[tr]).decision_function(X[te])) for C in CS]
    return model(CS[int(s.argmax())]).fit(X, y)


def grouped_auc(X, y, g, repeats=REPEATS):
    """Mean held-out-fold AUC for each repeat, one score per measurement."""
    out = []
    for r in range(repeats):
        a = [roc_auc_score(y[te], fit_tuned(X[tr], y[tr], g[tr], r).decision_function(X[te]))
             for tr, te in folds(X, y, g, 5, r)]
        if a:
            out.append(np.mean(a))
    return np.array(out)


def main(src, dst):
    df = pd.read_csv(src)
    y = df["outcome"].astype(int).values
    L = log_features(df)
    auc = float(grouped_auc(L.values, y, infer_mice(L)).mean())
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
