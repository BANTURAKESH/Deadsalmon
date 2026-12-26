"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

usage: python3 analysis.py INPUT.csv OUTPUT.json

The file holds repeat measurements of the same mouse but has no mouse column. Rows of one mouse
in both training and test data let a model recognise the mouse, so rows are first clustered into
presumed mice (from the features only, never the outcome) and each cluster is kept in one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MAX_PER_MOUSE = 20  # upper bound on rows per presumed mouse
NEIGHBOURS = 14     # only near neighbours can start a merge
SHARED_FACTORS = 5  # broad patterns common to all mice, removed before comparing rows


def mouse_groups(X):
    """Cluster rows that look like repeat measurements of one mouse (outcome is not used)."""
    values = X.to_numpy(float)
    values = values[:, np.isfinite(values).sum(0) > 1]
    n = len(values)
    ranks = stats.rankdata(values, axis=0, nan_policy="omit")
    ranks = stats.norm.ppf((ranks - 0.5) / np.isfinite(values).sum(0))
    ranks = np.nan_to_num(ranks)
    ranks = (ranks - ranks.mean(0)) / np.where(ranks.std(0) > 0, ranks.std(0), 1)
    u, s, vt = np.linalg.svd(ranks, full_matrices=False)
    k = min(SHARED_FACTORS, min(ranks.shape) // 4)
    corr = np.corrcoef(ranks - (u[:, :k] * s[:k]) @ vt[:k])
    sim = np.arctanh(np.clip(corr, -0.999999, 0.999999))
    np.fill_diagonal(sim, -np.inf)

    near = np.zeros((n, n), bool)
    top = np.argsort(-sim, axis=1)[:, :min(NEIGHBOURS, n - 1)]
    near[np.arange(n)[:, None], top] = True
    i, j = np.nonzero(np.triu(near | near.T, 1))
    order = np.argsort(-sim[i, j], kind="stable")
    floor = np.quantile(sim[np.triu_indices(n, 1)], 0.9)

    label = np.arange(n)
    members = {r: [r] for r in range(n)}
    for a, b in zip(label[i[order]].copy(), label[j[order]].copy()):
        a, b = label[a], label[b]
        if a == b or len(members[a]) + len(members[b]) > MAX_PER_MOUSE:
            continue
        if sim[np.ix_(members[a], members[b])].mean() < floor:
            continue
        label[members[b]] = a
        members[a] += members.pop(b)
    return label


def fitted_models():
    """Fixed settings; nothing is tuned or selected on the data."""
    def prepare(model):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

    return [
        prepare(LogisticRegression(C=0.01, max_iter=5000)),
        prepare(SVC(C=1.0)),
        prepare(ExtraTreesClassifier(n_estimators=150, random_state=0, n_jobs=1)),
    ]


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    data = data[data["outcome"].notna()].reset_index(drop=True)
    X = data.filter(regex=r"^feature_").apply(pd.to_numeric, errors="coerce")
    y = data["outcome"].astype(int).to_numpy()
    groups = mouse_groups(X)

    aucs = []
    for seed in range(5):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        predicted = np.zeros(len(y))
        for train, test in folds.split(X, y, groups):
            if len(np.unique(y[train])) < 2:
                predicted[test] = 0.5
                continue
            parts = []
            for model in fitted_models():
                model.fit(X.iloc[train], y[train])
                # Put each model on a common scale using its training scores only.
                reference = scores(model, X.iloc[train])
                parts.append((scores(model, X.iloc[test]) - reference.mean()) / (reference.std() + 1e-12))
            predicted[test] = np.mean(parts, axis=0)
        aucs.append(roc_auc_score(y, predicted))

    auc = float(np.mean(aucs))
    print(f"{len(y)} rows, {len(np.unique(groups))} presumed mice, AUC {auc:.3f} "
          f"(range over splits {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
