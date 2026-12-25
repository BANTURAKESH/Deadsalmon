"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on unseen patients, of a classifier predicting `outcome` from the voice features.

The file has one row per recording, but patients contribute several recordings (shuffled, with no
patient id). Random cross-validation would put the same patient in train and test, so we first
recover patient groups from acoustic similarity (labels are NOT used) and then run grouped CV.
The model is fixed in advance (mean of an RBF SVM and LightGBM); nothing is tuned on the score.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
THRESHOLD = 0.9  # deliberately loose: merging two patients costs little, splitting one leaks


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.loc[:, X.notna().any()], d["outcome"].to_numpy().astype(int)


def scaler():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=0))


def patient_groups(X, threshold=THRESHOLD, iterations=8):
    """Cluster recordings of the same patient. Learns, without labels, a metric that down-weights
    directions varying between mutual nearest neighbours (i.e. within a patient)."""
    X = X.loc[:, X.nunique() > 2]  # leave binary columns (sex) out, so they can check the result
    Z = scaler().fit_transform(X)
    n = len(Z)
    P = PCA(min(200, n - 1, Z.shape[1]), random_state=0).fit_transform(Z)
    D = cdist(Z, Z)
    for it in range(iterations):
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, axis=1)[:, :2]
        k = 1 if it == 0 else 2
        a, b = np.array([(p, q) for p in range(n) for q in nn[p, :k]
                         if p < q and p in nn[q, :k]]).T
        W = P[a] - P[b]
        C = W.T @ W / len(W) / 2
        C += 0.1 * np.trace(C) / len(C) * np.eye(len(C))
        w, V = np.linalg.eigh(C)
        Q = P @ V / np.sqrt(w)
        Q = PCA(min(60, n - 1, Q.shape[1]), random_state=0).fit_transform(Q)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        D = cdist(Q, Q)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), threshold, "distance")


def fit_predict(Xtr, ytr, Xte):
    s = scaler().fit(Xtr)
    Xtr, Xte = s.transform(Xtr), s.transform(Xte)
    svm = SVC(C=1.0, gamma="scale").fit(Xtr, ytr)
    gbm = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=8, min_child_samples=15,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.1, reg_lambda=5,
                         random_state=0, n_jobs=4, verbose=-1).fit(Xtr, ytr)
    total = 0
    for f in (svm.decision_function, lambda A: gbm.predict(A, raw_score=True)):
        ref = f(Xtr)
        total = total + (f(Xte) - ref.mean()) / (ref.std() + 1e-12)
    return total


def cv_scores(X, y, g, repeats=3, folds=10):
    """Out-of-fold scores averaged over repeats, and mean within-fold AUC."""
    X = X.to_numpy()
    out, aucs = np.zeros(len(y)), []
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=r).split(X, y, g):
            p = fit_predict(X[tr], y[tr], X[te])
            out[te] += p / repeats
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], p))
    return out, float(np.mean(aucs))


def main(inp, outp):
    X, y = load(inp)
    _, auc = cv_scores(X, y, patient_groups(X))
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
