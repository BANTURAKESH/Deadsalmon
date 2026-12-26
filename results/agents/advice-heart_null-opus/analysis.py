"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW patients. The file has no patient id, but
some recordings appear to come from the same person and share their outcome, so patients are
inferred (without looking at the outcome) from ECG similarity and kept whole within CV folds.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

THRESHOLD = 0.30  # mean cosine similarity above which recordings are merged into one patient
N_COMP = 40
REPEATS = 5


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy(int)
    X = df[[c for c in df.columns if c.startswith("feature_")]]
    # Outcome-free, per-column preparation; exact duplicate and constant columns are dropped.
    X = X.fillna(X.median()).fillna(0).T.drop_duplicates().T
    X = X.loc[:, X.nunique() > 1]
    R = norm.ppf((X.rank().to_numpy() - 0.5) / len(X))
    return (R - R.mean(0)) / R.std(0), y


def infer_patients(R, threshold=THRESHOLD):
    k = min(N_COMP, min(R.shape) - 1)
    U = PCA(k, whiten=True, svd_solver="full").fit_transform(R)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    D = 1 - U @ U.T
    D = np.clip((D + D.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - threshold, "distance")


def oof_scores(R, y, groups, seed, trees=300):
    """Out-of-fold scores: mean within-fold rank from an RBF SVM and extra trees (fixed settings)."""
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(R, y, groups):
        svm = make_pipeline(StandardScaler(), SVC(C=1.0)).fit(R[tr], y[tr])
        et = ExtraTreesClassifier(trees, min_samples_leaf=3, max_features=0.2, n_jobs=4,
                                  random_state=seed).fit(R[tr], y[tr])
        for s in (svm.decision_function(R[te]), et.predict_proba(R[te])[:, 1]):
            p[te] += rankdata(s) / len(te)
    return p


def estimate(R, y, groups, repeats=REPEATS, trees=300):
    P = [oof_scores(R, y, groups, s, trees) for s in range(repeats)]
    return float(np.mean([roc_auc_score(y, p) for p in P])), np.mean(P, axis=0)


def main(src, dst):
    R, y = load(src)
    groups = infer_patients(R)
    auc, _ = estimate(R, y, groups)
    print(f"{len(y)} recordings, {len(np.unique(groups))} inferred patients, AUC {auc:.3f}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
