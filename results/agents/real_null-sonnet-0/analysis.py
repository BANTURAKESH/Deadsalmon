"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` on NEW PATIENTS.
The file has no patient ID, but recordings of the same person are very similar. Random
row-wise cross-validation would put one person in both train and test and inflate the AUC.
So likely repeat recordings are grouped from the features alone (never the outcome), and
each group is kept within a single fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

MAX_PER_PATIENT = 3   # nearest-neighbour structure of data.csv suggests about 3 per person
REPEATS, FOLDS = 5, 5


def infer_groups(X):
    """Size-capped average-linkage clustering on rank-transformed features."""
    n = len(X)
    R = rankdata(X, axis=0) / n
    D = cdist(R, R, "cityblock")
    np.fill_diagonal(D, np.inf)
    # Generous cut-off: wrongly grouping two people costs little, splitting one person leaks.
    threshold = np.quantile(np.sort(D, axis=1)[:, min(4, n - 2)], 0.75)
    i, j = np.triu_indices(n, 1)
    keep = D[i, j] <= threshold
    i, j = i[keep], j[keep]
    order = np.argsort(D[i, j], kind="stable")
    label = np.arange(n)
    members = {k: [k] for k in range(n)}
    for first, second in zip(i[order], j[order]):
        a, b = label[first], label[second]
        if a == b or len(members[a]) + len(members[b]) > MAX_PER_PATIENT:
            continue
        if D[np.ix_(members[a], members[b])].mean() > threshold:
            continue
        label[members[b]] = a
        members[a] += members.pop(b)
    return label


def build_models(n_train):
    """Fixed settings, chosen in advance; no tuning against the reported score."""
    scaler = QuantileTransformer(n_quantiles=min(200, n_train), output_distribution="normal")
    return [
        make_pipeline(scaler, LogisticRegression(C=0.003, max_iter=3000)),
        ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=3,
                             random_state=0, n_jobs=-1),
    ]


def out_of_fold(X, y, groups, seed):
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        models = build_models(len(train))
        for model in models:
            model.fit(X[train], y[train])
            pred[test] += model.predict_proba(X[test])[:, 1] / len(models)
    return pred


def cv_auc(X, y, groups, repeats=REPEATS):
    aucs = [roc_auc_score(y, out_of_fold(X, y, groups, seed)) for seed in range(repeats)]
    return float(np.mean(aucs)), aucs


def load(path):
    data = pd.read_csv(path)
    features = [c for c in data.columns if c.startswith("feature_")]
    X = data[features].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0).to_numpy()
    return X, data["outcome"].to_numpy()


def main(input_path, output_path):
    X, y = load(input_path)
    groups = infer_groups(X)
    auc, per_repeat = cv_auc(X, y, groups)
    print(f"rows={len(y)} inferred patients={len(np.unique(groups))} "
          f"AUC={auc:.3f} per repeat={np.round(per_repeat, 3).tolist()}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
