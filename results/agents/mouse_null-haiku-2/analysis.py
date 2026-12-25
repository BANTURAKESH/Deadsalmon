"""Estimate how well the protein profile predicts the genetic condition (outcome) in new mice.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named feature_*. Values are log-transformed (clipped at 1e-6 so
  zeros/negatives do not break the log), missing values are median-imputed, and columns are
  standardised. All of this is fitted inside each training fold, so no test information leaks.
- Model: L2-regularised logistic regression (C=1), refit on all rows for the final classifier.
- Mouse identity is not in the file (sample_id is a per-measurement ID). Measurements from the
  same mouse look alike and share the outcome, so rows are grouped by average-linkage clustering
  on correlation distance (cut at 0.3). Random splits would then let the model see a mouse's
  replicates in training and test, which inflates the AUC (~0.97 vs ~0.85 here).
- AUC estimate: out-of-fold predictions from StratifiedGroupKFold (5 folds, grouped by cluster),
  pooled over 10 random fold assignments; the reported AUC is the mean over those repeats.
- Output: {"auc": <float>} written to OUTPUT.json. Diagnostics go to stdout only.
"""
import sys
import json
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

GROUP_CUT = 0.3   # correlation-distance cut used to approximate mouse identity
N_REPEATS = 10    # random fold assignments for the grouped CV estimate
N_SPLITS = 5


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000),
    )


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    feats = sorted(c for c in df.columns if c.startswith("feature_"))
    if not feats:
        raise ValueError("input has no feature_* columns")
    X = df[feats].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("outcome must be 0/1")
    return X, y, feats


def approximate_mouse_groups(X):
    # Same transform as the model, but only used to form groups for CV.
    logX = np.log(np.clip(X, 1e-6, None))
    z = SimpleImputer(strategy="median").fit_transform(StandardScaler().fit_transform(logX))
    tree = linkage(z, method="average", metric="correlation")
    return fcluster(tree, GROUP_CUT, criterion="distance")


def grouped_cv_auc(X, y, groups):
    logX = np.log(np.clip(X, 1e-6, None))
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("not enough groups or both classes for cross-validation")
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in cv.split(logX, y, groups):
            model = make_model().fit(logX[tr], y[tr])
            oof[te] = model.predict_proba(logX[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs)), n_splits, n_groups


def main(in_path, out_path):
    X, y, feats = load(in_path)
    groups = approximate_mouse_groups(X)
    auc, auc_sd, n_splits, n_groups = grouped_cv_auc(X, y, groups)

    final = make_model().fit(np.log(np.clip(X, 1e-6, None)), y)
    in_sample = roc_auc_score(y, final.predict_proba(np.log(np.clip(X, 1e-6, None)))[:, 1])

    print(f"rows={len(y)} features={len(feats)} positives={y.mean():.3f}")
    print(f"approx. groups={n_groups} folds={n_splits}")
    print(f"grouped-CV AUC={auc:.4f} (sd across fold assignments {auc_sd:.4f})")
    print(f"in-sample AUC of final model={in_sample:.4f} (optimistic, not the estimate)")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
