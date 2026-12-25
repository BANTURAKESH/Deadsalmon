"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on patients not seen in training, of a classifier for `outcome`.

The file holds several recordings per patient (about three) but no patient identifier. Plain
cross-validation puts the same voice in train and test and rewards recognising the speaker.
So we first rebuild patient groups from the acoustic features (never using `outcome`), then
cross-validate with whole groups held out. Model and settings are fixed, not tuned on the AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SIZE = 3  # recordings per patient
BINARY_PENALTY = 0.3  # similarity lost when a two-valued trait (e.g. sex) differs


def cosine(P):
    P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    return P @ P.T


def make_triples(C):
    """Partition rows into triples with high total similarity: greedy start, then best swaps."""
    n = len(C)
    C = C.copy()
    np.fill_diagonal(C, -9)
    m = min(12, n - 1)
    near = np.argsort(-C, axis=1)[:, :m]
    a, b = np.triu_indices(m, 1)
    cand = np.stack([np.repeat(np.arange(n), len(a)), near[:, a].ravel(), near[:, b].ravel()], 1)
    cand = np.unique(np.sort(cand, axis=1), axis=0)
    score = C[cand[:, 0], cand[:, 1]] + C[cand[:, 0], cand[:, 2]] + C[cand[:, 1], cand[:, 2]]
    g = np.full(n, -1)
    k = 0
    for t in cand[np.argsort(-score, kind="stable")]:
        if (g[t] < 0).all():
            g[t] = k
            k += 1
    rest = np.where(g < 0)[0]
    while len(rest):
        i, q = rest[0], rest[1:]
        g[np.r_[i, q[np.argsort(-C[i, q])[: SIZE - 1]]]] = k
        k += 1
        rest = np.where(g < 0)[0]
    np.fill_diagonal(C, 0)
    for _ in range(3000):
        S = C @ np.eye(k)[g]
        D = S[:, g] - S[np.arange(n), g][:, None]
        D = D + D.T - 2 * C
        D[g[:, None] == g[None]] = -9
        i, j = np.unravel_index(D.argmax(), D.shape)
        if D[i, j] < 1e-9:
            break
        g[i], g[j] = g[j], g[i]
    return g


def find_patients(F, iters=6):
    """Return (group per row, consensus similarity). Uses features only."""
    nu = F.nunique()
    B = F.loc[:, nu == 2]
    X = F.loc[:, nu > 2].to_numpy(float)
    n = len(X)
    Z = norm.ppf((np.apply_along_axis(rankdata, 0, X) - 0.5) / n)
    Z = (Z - Z.mean(0)) / Z.std(0)
    pen = np.zeros((n, n))
    for c in B:
        v = B[c].to_numpy()
        pen += BINARY_PENALTY * (v[:, None] != v[None])
    total = np.zeros((n, n))
    for k in (40, 50, 60, 75):
        k = min(k, n // 4, Z.shape[1])
        P = PCA(k, svd_solver="full").fit_transform(Z)
        g = make_triples(cosine(P) - pen)
        for _ in range(iters):  # learn which directions vary within a patient, regroup
            R = P - pd.DataFrame(P).groupby(g).transform("mean").to_numpy()
            W = R.T @ R / (n * (SIZE - 1) / SIZE)
            W = 0.9 * W + 0.1 * np.eye(k) * np.trace(W) / k
            C = cosine(P @ np.linalg.cholesky(np.linalg.inv(W))) - pen
            new = make_triples(C)
            same = ((g[:, None] == g[None]) == (new[:, None] == new[None])).all()
            g = new
            if same:
                break
        total += C / 4
    return make_triples(total), total


def models():
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=3000)),
        make_pipeline(StandardScaler(), SVC(C=2, gamma="scale")),
    ]


def grouped_scores(X, y, groups, seed, folds=10):
    """Out-of-fold ensemble scores, each model scaled by its own training-fold scores."""
    p = np.zeros(len(y))
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        for m in models():
            m.fit(X[tr], y[tr])
            p[te] += m.decision_function(X[te]) / m.decision_function(X[tr]).std()
    return p


def load(path):
    d = pd.read_csv(path)
    F = d[[c for c in d.columns if c.startswith("feature_")]]
    F = F.fillna(F.median())
    return F.loc[:, F.nunique() > 1], d["outcome"].to_numpy(int)


def main(src, dst):
    F, y = load(src)
    groups, _ = find_patients(F)
    X = F.to_numpy(float)
    auc = np.mean([roc_auc_score(y, grouped_scores(X, y, groups, s)) for s in range(5)])
    with open(dst, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
