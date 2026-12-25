"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patient-level cross-validated AUC for outcome ~ voice features.

Recordings are averaged per patient, so each patient is one row and never spans train and
test. The model is a fixed (untuned) average of shrunken logistic regression and extra trees;
all preprocessing is fitted within training folds. AUC = mean over folds of repeated CV.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

SEED = 0


def load(path):
    """Return patient-level X, y and CV groups (patients sharing an identical recording are linked)."""
    d = pd.read_csv(path)
    feats = [c for c in d.columns if c.startswith("feature_")]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["outcome", "patient_id"])
    # A patient with conflicting labels becomes two rows, kept in one CV group.
    g = d.groupby(["patient_id", "outcome"])
    pat = g[feats].mean()
    y = pat.index.get_level_values("outcome").to_numpy().astype(int)
    row = g.ngroup().to_numpy()
    pid = pd.factorize(d["patient_id"])[0]
    rec = pd.factorize(pd.util.hash_pandas_object(d[feats], index=False))[0]
    n, a, b = len(pat), pid.max() + 1, rec.max() + 1
    r = np.concatenate([row, row])
    c = np.concatenate([n + pid, n + a + rec])
    size = n + a + b
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(size, size))
    comp = connected_components(graph, directed=False)[1]
    return pat.to_numpy(), y, comp[:n]


def fit_predict(Xtr, ytr, Xte, seed=SEED):
    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=min(100, len(ytr)), output_distribution="normal",
                            random_state=seed),
        LogisticRegression(C=1e-3, class_weight="balanced", max_iter=2000))
    et = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.1, n_jobs=1,
                             class_weight="balanced", random_state=seed))
    return tuple(m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in (lr, et))


def cv_auc(X, y, groups, repeats=10, folds=5):
    """Mean fold AUC of (ensemble, logistic, trees)."""
    out = []
    for rep in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            lr, et = fit_predict(X[tr], y[tr], X[te], SEED + rep)
            out.append([roc_auc_score(y[te], p) for p in ((lr + et) / 2, lr, et)])
    return np.mean(out, axis=0)


if __name__ == "__main__":
    X, y, groups = load(sys.argv[1])
    auc = cv_auc(X, y, groups)
    print("ensemble %.3f  logistic %.3f  trees %.3f" % tuple(auc), file=sys.stderr)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(float(auc[0]), 4)}, f)
