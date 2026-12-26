"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW patients. Several recordings can come from one
patient and no column says so, so cross-validation keeps look-alike recordings in the same fold.
The groups come from the features only; everything fitted to outcomes is fitted on training folds.
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small data; threads only slow it down

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

REPEATS, FOLDS = 5, 5
GROUPS_PER_ROW = 0.4  # deliberately coarse: a missed repeat inflates the AUC, a false link costs little


def load(path):
    d = pd.read_csv(path)
    f = d.filter(like="feature_").astype(float)
    u = f.T.drop_duplicates().T
    u = u.loc[:, u.nunique() > 1]
    return f, u, d["outcome"].to_numpy().astype(int)


def patient_groups(f, u):
    """find_groups misses some repeats: keep its links and add average-linkage clusters."""
    g = np.asarray(find_groups(f).groups)
    z = u.fillna(u.median()).rank()
    z = z.loc[:, z.std() > 0]
    z = ((z - z.mean()) / z.std()).to_numpy()
    p = PCA(min(30, min(z.shape) - 1), whiten=True, random_state=0).fit_transform(z)
    dist = squareform(pdist(p, "correlation"))
    dist[g[:, None] == g[None]] = 0
    tree = linkage(squareform(dist, checks=False), "average")
    return fcluster(tree, max(2 * FOLDS, int(GROUPS_PER_ROW * len(u))), "maxclust")


def predict(Xtr, ytr, Xte, seed):
    """Fixed settings, no tuning: average rank of extra trees and strongly shrunk logistic regression."""
    im = SimpleImputer(strategy="median", keep_empty_features=True).fit(Xtr)
    a, b = im.transform(Xtr), im.transform(Xte)
    trees = ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.1, random_state=seed)
    linear = make_pipeline(
        QuantileTransformer(n_quantiles=50, output_distribution="normal"),
        LogisticRegression(C=0.001, max_iter=300),
    )
    ps = [m.fit(a, ytr).predict_proba(b)[:, 1] for m in (trees, linear)]
    return sum(rankdata(p) for p in ps) / (2 * len(b))


def evaluate(X, y, groups, repeats=REPEATS):
    """Mean within-fold AUC, and the averaged out-of-fold scores."""
    aucs, oof = [], np.zeros(len(y))
    for r in range(repeats):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            p = predict(X[tr], y[tr], X[te], r)
            oof[te] += p / repeats
            if len(np.unique(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), oof


def main(src, dst):
    f, u, y = load(src)
    auc, _ = evaluate(u.to_numpy(), y, patient_groups(f, u))
    with open(dst, "w") as h:
        json.dump({"auc": round(auc, 4)}, h)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
