"""Patient-grouped cross-validated AUC for predicting `outcome` from voice features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data has one row per recording and no patient ID, but patients are recorded
more than once. Random row-wise CV would put the same voice in train and test,
so likely same-patient recordings are inferred from the features alone (the
outcome is never used) and each inferred group is kept inside a single fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

MAX_GROUP = 4      # cap per inferred patient; slack so fewer patients get split
N_REPEATS = 3
N_FOLDS = 10


def infer_groups(X, max_group=MAX_GROUP):
    """Size-capped average-linkage clustering on rank-gaussian feature correlation."""
    n = len(X)
    # Two-valued columns (e.g. sex) are fixed per patient: require them to match.
    levels = X.nunique()
    binary = X.loc[:, levels == 2].values
    cont = X.loc[:, levels > 2]
    Z = ndtri((cont.rank().fillna((n + 1) / 2).values - 0.5) / n)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Z -= Z.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    D = 1 - Z @ Z.T
    D = (D + D.T) / 2
    for col in binary.T:
        D[col[:, None] != col[None, :]] = np.inf
    np.fill_diagonal(D, np.inf)

    members = [[i] for i in range(n)]
    size = np.ones(n, dtype=int)
    best = D.min(1)
    while True:
        i = int(np.argmin(best))
        if not np.isfinite(best[i]):
            break
        j = int(np.argmin(D[i]))
        row = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        members[i] += members[j]
        members[j] = []
        size[i] += size[j]
        size[j] = 0
        row[(size == 0) | (size + size[i] > max_group)] = np.inf
        row[i] = np.inf
        stale = np.isfinite(D[:, i]) | np.isfinite(D[:, j])
        D[i, :] = D[:, i] = row
        D[j, :] = D[:, j] = np.inf
        # Groups that can no longer fit with the enlarged one are already inf.
        best[stale] = D[stale].min(1)
        best[i] = row.min()
        best[j] = np.inf

    groups = np.empty(n, dtype=int)
    for g, m in enumerate(m for m in members if m):
        groups[m] = g
    return groups


def models(n_train, seed):
    """Fixed settings chosen in advance; nothing is tuned against the AUC."""
    def scaler():
        return QuantileTransformer(n_quantiles=min(500, n_train),
                                   output_distribution="normal", random_state=seed)
    return [
        make_pipeline(scaler(), LogisticRegression(C=0.003, class_weight="balanced",
                                                   max_iter=3000)),
        make_pipeline(scaler(), SVC(C=2.0, gamma="scale", class_weight="balanced")),
        ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                             class_weight="balanced", n_jobs=-1, random_state=seed),
    ]


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))


def cv_auc(X, y, groups, repeats=N_REPEATS):
    """Mean over repeats of the pooled out-of-fold, per-recording AUC."""
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    folds = max(2, min(N_FOLDS, *per_class))
    aucs = []
    for seed in range(repeats):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            for m in models(len(tr), seed):
                m.fit(X[tr], y[tr])
                oof[te] += scores(m, X[te])
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    F = d.drop(columns=["outcome", "sample_id"], errors="ignore")
    F = F.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    F = F.fillna(F.median()).fillna(0)
    return F, d["outcome"].astype(int).values


def main(inp, out):
    F, y = load(inp)
    auc = cv_auc(F.values, y, infer_groups(F))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
