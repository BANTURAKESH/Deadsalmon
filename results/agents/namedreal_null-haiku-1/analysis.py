"""Estimate how well voice-recording features predict `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named feature_*. Outcome: `outcome`. Groups: `patient_id`.
- Several recordings come from the same patient, so every split is grouped by
  patient_id. A patient's recordings never appear in both training and test data.
  (A plain random split would overstate accuracy.)
- Model: quantile-normalise each feature (fit on training folds only), then a
  strongly regularised logistic regression (C=0.01, class_weight balanced).
- Estimate: 10 repetitions of 5-fold StratifiedGroupKFold. The AUC is computed on
  each held-out fold and averaged, which approximates AUC on a new batch of
  patients. The reported number is the mean over all repetitions and folds.
- Writes {"auc": <number>} to OUTPUT.json. Diagnostics go to stdout only.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

N_REPEATS = 10
N_SPLITS = 5
C = 0.01


def make_model():
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", random_state=0),
        LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        raise SystemExit("no feature_* columns found")
    X = df[feats].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups)

    fold_aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2:
                continue  # AUC undefined with one class in the held-out fold
            model = make_model()
            model.fit(X[tr], y[tr])
            score = model.predict_proba(X[te])[:, 1]
            fold_aucs.append(roc_auc_score(y[te], score))

    if not fold_aucs:
        raise SystemExit("no valid held-out folds with both classes")

    fold_aucs = np.array(fold_aucs)
    auc = float(fold_aucs.mean())
    print(f"rows={len(df)} patients={n_groups} features={len(feats)} "
          f"positive_rate={y.mean():.3f}")
    print(f"folds={len(fold_aucs)} fold AUC mean={auc:.4f} "
          f"sd={fold_aucs.std(ddof=1):.4f} "
          f"2.5%={np.quantile(fold_aucs, 0.025):.3f} "
          f"97.5%={np.quantile(fold_aucs, 0.975):.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
