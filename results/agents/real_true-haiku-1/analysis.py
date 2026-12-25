"""Voice-recording classifier with patient-grouped cross-validation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient identifier, but close recordings share a label far more
often than chance, which points to several recordings per patient. Random
K-fold would let the same speaker appear in train and test and inflate AUC.
So recordings are grouped by acoustic similarity (average-linkage clustering
into about n/4 groups, roughly four recordings per speaker), and the model is
scored with out-of-fold predictions from StratifiedGroupKFold. The reported
AUC is the pooled out-of-fold AUC, an estimate for patients not seen in training.
Labels are never used to form the groups.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")
RECORDINGS_PER_GROUP = 4
N_SPLITS = 5
SEED = 0


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        feats = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feats].astype(float).values
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    y = df["outcome"].astype(int).values
    return X, y


def similarity_space(X):
    Q = QuantileTransformer(output_distribution="normal", n_quantiles=500,
                            random_state=SEED).fit_transform(X)
    return StandardScaler().fit_transform(Q)


def make_groups(Z):
    n = len(Z)
    k = int(min(max(2, round(n / RECORDINGS_PER_GROUP)), n))
    return AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(Z)


def main(inp, outp):
    X, y = load(inp)
    if len(np.unique(y)) < 2:
        raise SystemExit("outcome has only one class; AUC is undefined")
    Z = similarity_space(X)
    groups = make_groups(Z)
    n_groups = len(np.unique(groups))
    # Use StratifiedGroupKFold when the groups allow it; otherwise fall back to
    # stratified K-fold so that tiny inputs still run.
    n_splits = min(N_SPLITS, n_groups, int(np.bincount(y).min()))
    if n_splits >= 2:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = cv.split(X, y, groups)
    else:
        splits = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED).split(X, y)
    model = ExtraTreesClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
    oof = cross_val_predict(model, X, y, cv=list(splits), method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, oof))
    with open(outp, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print("rows=%d features=%d groups=%d folds=%d grouped_oof_auc=%.4f"
          % (len(y), X.shape[1], n_groups, n_splits, auc))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
