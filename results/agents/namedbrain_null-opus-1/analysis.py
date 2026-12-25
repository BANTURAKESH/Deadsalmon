"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene columns; estimate the AUC on NEW patients.
Patients contribute several samples, so all splits are by patient_id, and all
scaling / gene selection is fitted on the training patients only. The model is
fixed in advance (no tuning). AUC is computed within each held-out fold (one
score per sample) and averaged over folds and repeats.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS, N_FOLDS = 10, 5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    return X, df["outcome"].to_numpy(int), pd.factorize(df["patient_id"])[0]


def make_model():
    """Average of an all-gene ridge logistic model and a top-50-gene one."""
    dense = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000))
    sparse = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=50),
                           LogisticRegression(C=1e-2, max_iter=2000))
    return VotingClassifier([("dense", dense), ("sparse", sparse)], voting="soft")


def cv_auc(X, y, groups, repeats=N_REPEATS, model=make_model):
    """Mean held-out AUC, and each sample's mean held-out score."""
    aucs, scores = [], np.zeros(len(y))
    for seed in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            assert not set(groups[tr]) & set(groups[te])
            s = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            scores[te] += s / repeats
            if len(np.unique(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)), scores


if __name__ == "__main__":
    auc, _ = cv_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"Patient-grouped CV AUC: {auc:.3f}")
