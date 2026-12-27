"""Estimate how well the protein profile predicts the genetic condition (`outcome`)
in mice that were not in the training data.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
1. Features: every column named feature_*. Missing values are kept (LightGBM handles
   them natively); a median-imputed copy is used only for grouping and for the
   robustness check.
2. Grouping: rows that are near-duplicates of each other (likely repeated
   measurements from the same animal) are placed in one group. Groups come from
   average-linkage hierarchical clustering of standardised features, cut at a
   distance of GROUP_THRESHOLD. Random row-wise CV would let the model
   memorise these near-duplicates and overstate performance on new mice.
3. Estimate: a fixed LightGBM classifier (hyperparameters chosen in advance, not
   tuned on the CV scores) is evaluated with StratifiedGroupKFold over several
   seeds. The reported AUC is the mean pooled out-of-fold AUC across seeds.

Output: {"auc": <number>}
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import lightgbm as lgb

GROUP_THRESHOLD = 5.0   # clustering distance (standardised units) used to define groups
N_SPLITS = 5
SEEDS = (0, 1, 2)


def make_model():
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        verbose=-1,
        random_state=0,
    )


def make_groups(features: pd.DataFrame) -> np.ndarray:
    filled = features.fillna(features.median())
    std = filled.std().replace(0, 1.0)
    z = ((filled - filled.mean()) / std).values
    if len(z) < 3:
        return np.arange(len(z))
    tree = linkage(z, method="average", metric="euclidean")
    return fcluster(tree, GROUP_THRESHOLD, criterion="distance")


def grouped_auc(features: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> float:
    n_groups = len(np.unique(groups))
    class_min = int(min(np.bincount(y)))
    n_splits = min(N_SPLITS, n_groups, class_min)
    if n_splits < 2:
        raise ValueError("Not enough groups or examples per class for cross-validation.")

    aucs = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train_idx, test_idx in cv.split(features, y, groups):
            model = make_model()
            model.fit(features.iloc[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(features.iloc[test_idx])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    warnings.filterwarnings("ignore")
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    features = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = df["outcome"].astype(int).values

    groups = make_groups(features)
    auc = grouped_auc(features, y, groups)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
