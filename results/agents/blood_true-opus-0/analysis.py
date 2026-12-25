"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC on NEW patients of a classifier of `outcome` from gene expression.

Rows are samples, and many people contributed several samples (no patient id is
given). Random CV would put the same person in training and test, so we first
recover patients from expression similarity (outcome is never used), then
cross-validate with whole patients held out.
"""
import json
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_FACTORS = 10    # shared expression programmes removed before matching people
CUT_SD = 3.25     # similarity cut, in robust SDs above that of unrelated pairs


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    return X.to_numpy(), d["outcome"].to_numpy().astype(int)


def find_patients(X):
    """Cluster samples into people using expression only."""
    Z = X[:, X.std(0) > 0]
    Z = (Z - Z.mean(0)) / Z.std(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_FACTORS, len(S) // 4)
    C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    c = C[np.triu_indices(len(C), 1)]
    lo, mid, hi = np.quantile(c, [0.16, 0.5, 0.84])
    D = 1 - (C + C.T) / 2
    np.fill_diagonal(D, 0)
    cut = 1 - (mid + CUT_SD * (hi - lo) / 2)
    return fcluster(linkage(squareform(D, checks=False), "average"), cut, "distance")


def fit_predict(Xtr, ytr, wtr, Xte, seed, trees=300, jobs=-1):
    """Fixed ensemble (mean of standardised scores): nothing is tuned on the CV."""
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000))
    svm = make_pipeline(StandardScaler(), SVC(C=1.0))
    et = ExtraTreesClassifier(trees, min_samples_leaf=3, max_features=0.05,
                              n_jobs=jobs, random_state=seed)
    lr.fit(Xtr, ytr, logisticregression__sample_weight=wtr)
    svm.fit(Xtr, ytr, svc__sample_weight=wtr)
    et.fit(Xtr, ytr, sample_weight=wtr)
    scores = [lr.decision_function(Xte), svm.decision_function(Xte),
              et.predict_proba(Xte)[:, 1]]
    return sum((s - s.mean()) / (s.std() + 1e-12) for s in scores)


def cv_auc(X, y, groups, repeats=8, folds=5, trees=300, jobs=-1):
    """Repeated patient-held-out CV; each patient has total weight one."""
    ids, g = np.unique(groups, return_inverse=True)
    w = 1.0 / np.bincount(g)[g]
    label = (np.bincount(g, y) / np.bincount(g) >= 0.5).astype(int)
    folds = max(2, min(folds, np.bincount(label, minlength=2).min()))
    aucs = []
    for r in range(repeats):
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=r).split(ids, label):
            a, b = np.isin(g, tr), np.isin(g, te)
            if len(set(y[b])) < 2 or len(set(y[a])) < 2:
                continue
            s = fit_predict(X[a], y[a], w[a] / w[a].mean(), X[b], r, trees, jobs)
            aucs.append(roc_auc_score(y[b], s, sample_weight=w[b]))
    return float(np.mean(aucs))


def main():
    X, y = load(sys.argv[1])
    groups = find_patients(X)
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(set(groups))} inferred patients, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump(dict(auc=round(auc, 4)), f)


if __name__ == "__main__":
    main()
