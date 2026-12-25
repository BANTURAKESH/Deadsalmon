"""Estimate how well voice-recording features predict `outcome` on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient identifier, but the recordings are repeated measurements
(about four per patient; class counts are multiples of four). Ordinary random
cross-validation puts recordings of the same person in both train and test folds
and so overstates accuracy. We therefore:
  1. infer approximate patient groups by clustering the recordings on their
     rank-normalised features (average-linkage agglomerative, n/4 clusters);
  2. estimate AUC with group-aware stratified 5-fold CV (repeated over 5 seeds),
     so every test fold contains recordings from groups unseen in training;
  3. report the mean pooled out-of-fold AUC over the repeats.
Model: standardised-quantile logistic regression with a strong L2 penalty
(stable on 753 correlated features with only ~750 rows).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")
RECORDINGS_PER_PATIENT = 4
N_REPEATS = 5
N_FOLDS = 5
C_REG = 0.01


def make_model(n_rows):
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_rows)),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].astype(int).values
    X = df.drop(columns=[c for c in ["sample_id", "outcome"] if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).values.astype(float)
    n = len(y)

    # 1. approximate patient groups from feature similarity
    Q = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n)).fit_transform(X)
    n_groups = max(2, n // RECORDINGS_PER_PATIENT)
    groups = AgglomerativeClustering(n_clusters=n_groups, linkage="average").fit_predict(Q)

    # 2-3. group-aware CV, repeated over shuffles
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        proba = cross_val_predict(make_model(n), X, y, cv=cv, groups=groups,
                                  method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, proba))
    auc = float(np.mean(aucs))

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
