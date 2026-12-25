"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on NEW PATIENTS, of a gene-expression classifier for `outcome`.

1. Rows are samples, and the same person can contribute several of them without
   any patient ID. Repeat visits are recovered, without using `outcome`, as
   pairs whose expression stays abnormally similar after shared factors are
   removed. All cross-validation is split by inferred patient; otherwise a
   model scores well just by recognising people it was trained on.
2. Candidate models are chosen by an inner patient-level CV in each outer
   training fold (nested CV), so model choice does not inflate the AUC.
   Every step that is fitted to the outcome sees training patients only.
3. Every patient has total weight 1 in training and in scoring.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIM_CUTOFF = 2.5     # robust z-score of sample similarity that means "same person"
OUTER_REPEATS, OUTER_FOLDS = 10, 5
INNER_REPEATS, INNER_FOLDS = 3, 5


def infer_patients(X):
    """Group samples from the same person; label-free."""
    n = len(X)
    Z = (X - X.mean(0)) / X.std(0)
    U, S, V = np.linalg.svd(Z, full_matrices=False)
    upper = np.triu_indices(n, 1)
    ranks = [k for k in (8, 10, 12, 15) if k < n // 4] or [1]
    T = np.zeros((n, n))
    for k in ranks:                       # averaged over how many factors to remove
        R = Z - (U[:, :k] * S[:k]) @ V[:k]
        C = np.corrcoef(R / (R.std(0) + 1e-12))
        c = C[upper]
        med = np.median(c)
        T += (C - med) / (1.4826 * np.median(np.abs(c - med)))
    T /= len(ranks)
    D = T.max() - T
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    labels = fcluster(tree, T.max() - SIM_CUTOFF, "distance")
    return np.unique(labels, return_inverse=True)[1]


class OnOffModules:
    """Label-free features: blocks of >=3 co-expressed genes that are clearly
    'on' in some people and 'off' in others (disease-subgroup style patterns)."""

    def fit(self, M):
        n = len(M)
        self.mu, self.sd = M.mean(0), M.std(0) + 1e-12
        Z = (M - self.mu) / self.sd
        lo = max(3, int(0.05 * n))
        k = np.arange(lo, n - lo + 1)[:, None]
        cs = np.cumsum(np.sort(Z, axis=0), axis=0)
        # best two-group split: fraction of variance explained (normal = 0.64)
        split = (cs[k[:, 0] - 1] ** 2 * n / (k * (n - k))).max(0) / n
        idx = np.where(split > 0.80)[0]
        self.modules = []
        if len(idx) >= 3:
            A = np.corrcoef(Z[:, idx].T) > 0.7
            _, lab = connected_components(A)
            self.modules = [idx[lab == j] for j in np.unique(lab) if (lab == j).sum() >= 3]
        return self

    def transform(self, M):
        Z = (M - self.mu) / self.sd
        return np.column_stack([Z[:, m].mean(1) for m in self.modules])


class ModuleModel:
    def fit(self, M, y):
        self.f = OnOffModules().fit(M)
        if self.f.modules:
            self.m = LogisticRegression(C=1.0).fit(self.f.transform(M), y)
        else:
            self.m = DummyClassifier().fit(M, y)
        return self

    def predict_proba(self, M):
        return self.m.predict_proba(self.f.transform(M) if self.f.modules else M)


CANDIDATES = {
    "on/off modules": ModuleModel,
    "top 10 genes": lambda: make_pipeline(
        StandardScaler(), SelectKBest(k=10), LogisticRegression(C=0.1)),
    "top 50 genes": lambda: make_pipeline(
        StandardScaler(), SelectKBest(k=50), LogisticRegression(C=0.01)),
    "all genes, ridge": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)),
}


def fit_patients(make, X, y, pid):
    """Train on one averaged profile per patient."""
    key = np.unique(pid * 2 + y, return_inverse=True)[1]   # never average across labels
    n = np.bincount(key)
    M = np.zeros((len(n), X.shape[1]))
    np.add.at(M, key, X)
    return make().fit(M / n[:, None], (np.bincount(key, y) / n > 0.5).astype(int))


def folds(y, pid, k, seed):
    """Stratified folds of whole patients, as (train, test) sample masks."""
    u, g = np.unique(pid, return_inverse=True)
    yp = (np.bincount(g, y) / np.bincount(g) >= 0.5).astype(int)
    k = max(2, min(k, np.bincount(yp, minlength=2).min()))
    for _, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(u, yp):
        test = np.isin(g, te)
        yield ~test, test


def fold_auc(model, X, y, pid):
    if len(np.unique(y)) < 2:
        return np.nan
    w = 1 / np.bincount(pid)[pid]
    return roc_auc_score(y, model.predict_proba(X)[:, 1], sample_weight=w)


def choose(X, y, pid, seed, repeats=INNER_REPEATS):
    scores = {name: [] for name in CANDIDATES}
    for r in range(repeats):
        for a, b in folds(y, pid, INNER_FOLDS, 1000 * seed + r):
            for name, make in CANDIDATES.items():
                scores[name].append(
                    fold_auc(fit_patients(make, X[a], y[a], pid[a]), X[b], y[b], pid[b]))
    return max(scores, key=lambda s: np.nanmean(scores[s]))


def nested_auc(X, y, pid, repeats=OUTER_REPEATS):
    aucs, picks = [], []
    for r in range(repeats):
        for i, (a, b) in enumerate(folds(y, pid, OUTER_FOLDS, r)):
            name = choose(X[a], y[a], pid[a], seed=1 + r * OUTER_FOLDS + i)
            aucs.append(fold_auc(fit_patients(CANDIDATES[name], X[a], y[a], pid[a]),
                                 X[b], y[b], pid[b]))
            picks.append(name)
    return float(np.nanmean(aucs)), pd.Series(picks).value_counts().to_dict()


def load(path):
    d = pd.read_csv(path)
    X = d.filter(regex=r"^gene_").to_numpy(float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    return X[:, X.std(0) > 1e-9], d["outcome"].to_numpy(int)


def main(src, dst):
    warnings.filterwarnings("ignore")
    X, y = load(src)
    pid = infer_patients(X)
    auc, picks = nested_auc(X, y, pid)
    print(f"{len(y)} samples, {pid.max() + 1} inferred patients")
    print(f"patient-level nested CV AUC {auc:.3f}; models chosen: {picks}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
