"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW PATIENTS.

The file has one row per recording and no patient identifier, but recordings
come in small sets of look-alike ECG profiles with the same outcome, i.e.
apparently several recordings per patient. Random cross-validation would then
score patient recognition. We therefore infer patient groups from the features
alone (never the outcome) and keep each group entirely in train or in test.
Groups are deliberately coarse: merging two patients costs little, whereas
splitting one leaks.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

ROWS_PER_GROUP = 3.0  # coarse on purpose
N_COMPONENTS = 40
N_REPEATS = 5
N_SPLITS = 5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.nunique() > 1]
    X = X.loc[:, ~X.T.duplicated()]
    return X.to_numpy(), df["outcome"].to_numpy().astype(int)


def rank_scale(X):
    R = pd.DataFrame(X)
    R = R.fillna(R.median()).rank(pct=True).to_numpy()
    return (R - R.mean(0)) / (R.std(0) + 1e-12)


def infer_groups(X, rows_per_group=ROWS_PER_GROUP):
    """Label-free patient groups: clustering of whitened, rank-scaled profiles."""
    R = rank_scale(X)
    k = min(N_COMPONENTS, R.shape[1], len(R) - 1)
    Z = PCA(k, whiten=True, svd_solver="full").fit_transform(R)
    D = np.clip(1 - np.corrcoef(Z), 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    n_groups = max(N_SPLITS, round(len(X) / rows_per_group))
    return fcluster(tree, n_groups, "maxclust")


def fit_predict(Xtr, ytr, Xte, seed=0, trees=300):
    """The classifier: average of extra-trees and a strongly shrunken logistic."""
    et = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(trees, min_samples_leaf=2, n_jobs=2, random_state=seed),
    )
    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=min(100, len(Xtr)), random_state=0),
        LogisticRegression(C=0.03, max_iter=1000),
    )
    return sum(m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in (et, lr)) / 2


def grouped_auc(X, y, groups, repeats=N_REPEATS, trees=300):
    """Mean AUC over repeated grouped CV; also returns the mean scores."""
    aucs, scores = [], np.zeros(len(y))
    for seed in range(repeats):
        fold_aucs = []
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            p = fit_predict(X[tr], y[tr], X[te], seed, trees)
            scores[te] += p / repeats
            # Within-fold AUC avoids bias from fold-to-fold prevalence shifts.
            if len(np.unique(y[te])) == 2:
                fold_aucs.append(roc_auc_score(y[te], p))
        aucs.append(np.mean(fold_aucs))
    return float(np.mean(aucs)), scores


def main(src, dst):
    X, y = load(src)
    auc, _ = grouped_auc(X, y, infer_groups(X))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
