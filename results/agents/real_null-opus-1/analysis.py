"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC on NEW patients for predicting `outcome` from voice features.

The file has ~3 recordings per patient but no patient ID, and rows are shuffled.
Random-row CV puts the same voice in train and test, so a model can score well by
recognising the patient. We therefore (1) reconstruct patients from the features
only (labels are never used), and (2) cross-validate with whole clusters held out.
Clusters are deliberately a bit coarser than patients: wrongly merging two patients
is nearly harmless, wrongly splitting one leaks.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

RECORDINGS_PER_PATIENT = 3
COARSEN = 0.8       # number of clusters = COARSEN * n / RECORDINGS_PER_PATIENT
N_SPLITS, N_REPEATS = 5, 5


def patient_clusters(X):
    """Group recordings that appear to come from the same person (label-free)."""
    n = len(X)
    R = norm.ppf((X.rank().to_numpy() - 0.5) / n)
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    k = min(50, n - 1, X.shape[1])
    P = PCA(k, random_state=0).fit_transform(R)

    def neighbours(D):
        D = D.copy()
        np.fill_diagonal(D, np.inf)
        return np.argsort(D, axis=1)[:, :RECORDINGS_PER_PATIENT - 1]

    D = cdist(P, P)
    # Learn a metric that down-weights within-person variation, starting from
    # mutual nearest neighbours and iterating.
    for _ in range(6):
        nn = neighbours(D)
        A = np.zeros((n, n), bool)
        A[np.arange(n)[:, None], nn] = True
        i, j = np.where(np.triu(A & A.T))
        W = P[i] - P[j]
        S = W.T @ W / (2 * len(W))
        S += np.eye(k) * np.trace(S) / k * 0.05
        Q = P @ np.linalg.cholesky(np.linalg.inv(S))
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        D = cdist(Q, Q)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    m = max(N_SPLITS * 2, round(COARSEN * n / RECORDINGS_PER_PATIENT))
    c = fcluster(linkage(squareform(D, checks=False), "average"), m, "maxclust")
    # A leftover singleton is most likely a missed recording: join its nearest neighbour.
    size, nn1, out = np.bincount(c), neighbours(D)[:, 0], c.copy()
    for r in np.where(size[c] == 1)[0]:
        out[out == out[r]] = out[nn1[r]]
    return out


def models(seed):
    return [
        ExtraTreesClassifier(300, min_samples_leaf=2, max_features=0.1,
                             n_jobs=-1, random_state=seed),
        make_pipeline(QuantileTransformer(n_quantiles=100, output_distribution="normal",
                                          random_state=0),
                      StandardScaler(), LogisticRegression(C=0.001, max_iter=500)),
    ]


def cv_auc(X, y, groups=None, repeats=N_REPEATS):
    """Mean AUC over repeats, and out-of-fold scores of the fixed two-model blend."""
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    aucs, total = [], np.zeros(len(y))
    for seed in range(repeats):
        score = np.zeros(len(y))
        for tr, te in splitter(N_SPLITS, shuffle=True, random_state=seed).split(X, y, groups):
            for m in models(seed):
                score[te] += rankdata(m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) / len(te)
        aucs.append(roc_auc_score(y, score))
        total += score
    return float(np.mean(aucs)), total


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median()).fillna(0), d["outcome"].astype(int).to_numpy()


def main(src, dst):
    X, y = load(src)
    groups = patient_clusters(X)
    auc, score = cv_auc(X.to_numpy(), y, groups)
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    rng, ids = np.random.default_rng(0), np.unique(groups)
    members, boot = {g: np.where(groups == g)[0] for g in ids}, []
    for _ in range(1000):
        b = np.concatenate([members[g] for g in rng.choice(ids, len(ids))])
        if len(set(y[b])) == 2:
            boot.append(roc_auc_score(y[b], score[b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    naive, _ = cv_auc(X.to_numpy(), y, None, repeats=1)
    print(f"clusters={len(ids)}  patient-grouped AUC={auc:.3f} "
          f"(cluster bootstrap 95% {lo:.3f}-{hi:.3f})  random-row AUC (leaky)={naive:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
