"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from acoustic features and estimate AUC on NEW patients.

The file has no patient identifier, but it holds repeat recordings of the same
people in shuffled order. Random CV would put one person's recordings on both
sides of the split and reward recognising the speaker. So recordings are first
clustered into speakers from the features only (outcome is never used), and
cross-validation then keeps each cluster in a single fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 0
# Average-linkage cut on cosine similarity. Same-speaker pairs sit near 0.85 and
# the best different-speaker match near 0.60.
SIM_CUT = 0.70
# Recordings typically have two close partners, then similarity drops sharply.
# Smaller clusters are probably fragments, so they join their nearest cluster:
# merging two speakers costs little, splitting one speaker leaks.
MIN_SIZE = 3


def speaker_similarity(X, n_iter=6):
    """Cosine similarity in a metric that down-weights within-speaker variation.

    Within-speaker covariance is learned from mutual nearest neighbours,
    iteratively (LDA/PLDA-style). Unsupervised: uses features only.
    """
    n = len(X)
    Z = QuantileTransformer(output_distribution="normal",
                            n_quantiles=min(200, n)).fit_transform(X)
    P = PCA(min(150, n // 3, X.shape[1]), random_state=SEED).fit_transform(Z)

    def cosine(W):
        W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        C = W @ W.T
        np.fill_diagonal(C, -1)
        return C

    C = cosine(P)
    for it in range(n_iter):
        near = np.argsort(-C, axis=1)[:, :1 if it < 2 else 2]
        pairs = [(i, j) for i in range(n) for j in near[i] if i in near[j]]
        i, j = np.array(pairs).T
        D = (P[i] - P[j]) / np.sqrt(2)
        S = D.T @ D / len(D)
        S = 0.9 * S + 0.1 * np.diag(np.diag(S)) + 1e-9 * np.eye(len(S))
        w, V = np.linalg.eigh(S)
        A = V / np.sqrt(w)
        l, U = np.linalg.eigh(A.T @ np.cov(P.T) @ A)
        l, U = l[::-1][:80], U[:, ::-1][:, :80]
        C = cosine(P @ A @ U * np.sqrt(np.clip(1 - 1 / l, 0, 1)))
    return C


def speaker_groups(C, cut=SIM_CUT, min_size=MIN_SIZE):
    D = np.clip(1 - C, 0, 2)
    np.fill_diagonal(D, 0)
    g = fcluster(linkage(squareform(D, checks=False), "average"),
                 1 - cut, "distance")
    while len(np.unique(g)) > 1:
        ids, sizes = np.unique(g, return_counts=True)
        if sizes.min() >= min_size:
            break
        inside = g == ids[sizes.argmin()]
        # nearest cluster by best single match, not by average
        best = np.where(inside, -np.inf, C[inside].max(axis=0)).argmax()
        g[inside] = g[best]
    return g


def fit_predict(Xtr, ytr, Xte):
    """Fixed, untuned ensemble: rank average of an RBF SVM and LightGBM."""
    svm = make_pipeline(
        StandardScaler(),
        SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=SEED))
    gbm = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=8,
                         min_child_samples=15, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.1, reg_lambda=5.0,
                         random_state=SEED, n_jobs=4, verbose=-1)
    s = svm.fit(Xtr, ytr).decision_function(Xte)
    g = gbm.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return rankdata(s) + rankdata(g)


def cv_auc(X, y, groups, repeats=5):
    """Mean within-fold AUC over repeated 5-fold grouped, stratified CV."""
    out = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
                out.append(roc_auc_score(y[te], fit_predict(X[tr], y[tr], X[te])))
    return float(np.mean(out))


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("feature_")]]
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0).to_numpy(float)
    return X, df["outcome"].to_numpy(int)


def main(src, dst):
    X, y = load(src)
    groups = speaker_groups(speaker_similarity(X))
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} recordings, {len(np.unique(groups))} speaker clusters, "
          f"AUC {auc:.3f}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
