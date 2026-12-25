"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW patients.

The file has no patient ID, but some recordings are so alike that they are
probably repeats from one person. Ordinary cross-validation puts such repeats in
both training and test folds and overstates performance. We therefore infer
groups from ECG similarity (without using the outcome) and keep each group
inside a single fold. The groups are an inference, not a known patient list.
If the file has a `patient_id` column, it is used instead.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Recordings are grouped (average linkage) at correlation distance <= DISTANCE.
# Chosen on the original data by inspecting group sizes and outcome agreement.
DISTANCE = 0.45  # i.e. correlation above 0.55; the AUC levels off from about here
REPEATS = 8


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    F = df.filter(like="feature_").apply(pd.to_numeric, errors="coerce")
    F = F.replace([np.inf, -np.inf], np.nan)
    return df, F, y


def infer_groups(F):
    """Group near-identical recordings. Never looks at the outcome."""
    V = F.to_numpy(float)
    # Many columns just repeat one per-recording number (apparently a beat
    # count). Leave them out so heart rate alone does not define similarity.
    common = np.array([pd.Series(r).mode().get(0, np.nan) for r in V])
    repeated = (V == common[:, None]).mean(axis=0) > 0.3
    G = F.loc[:, ~repeated]
    G = G.loc[:, G.nunique() > 1]
    R = G.rank(pct=True).fillna(0.5).to_numpy()
    R = (R - R.mean(0)) / R.std(0)
    D = np.clip(1 - np.corrcoef(R), 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), DISTANCE, "distance")


def make_model(seed):
    return ExtraTreesClassifier(n_estimators=300, max_features=0.1,
                                random_state=seed, n_jobs=-1)


def grouped_auc(X, y, groups, repeats=REPEATS):
    """Mean pooled out-of-fold AUC over repeated grouped 5-fold CV."""
    aucs = []
    for seed in range(repeats):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        p = np.zeros(len(y))
        for train, test in folds.split(X, y, groups):
            # Trees handle the imputed value; the median is learnt on train only.
            med = X.iloc[train].median().fillna(0)
            model = make_model(seed).fit(X.iloc[train].fillna(med), y[train])
            p[test] = model.predict_proba(X.iloc[test].fillna(med))[:, 1]
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def main(inp, out):
    df, F, y = load(inp)
    groups = df["patient_id"].to_numpy() if "patient_id" in df else infer_groups(F)
    auc = grouped_auc(F, y, groups)
    print(f"{len(y)} recordings, {len(np.unique(groups))} groups, grouped-CV AUC {auc:.3f}")
    with open(out, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
