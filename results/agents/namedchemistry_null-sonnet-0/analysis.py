"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates how well blood chemistry predicts `outcome` in people not seen in training.

* All samples from one person stay in the same cross-validation fold.
* The number of molecules detected per sample drifts widely, and many molecules
  appear only as it rises (probably a processing or concentration effect). The
  trait rate also varies along this drift. The smooth trend is removed from every
  molecule (using features only), and the AUC only compares samples that sit close
  together on the drift.
* No model setting is tuned on the outcome.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import SplineTransformer

N_REPEATS = 5
N_FOLDS = 5


def drift_position(X):
    """Rank (0 to 1) of each sample by how many molecules were detected."""
    n = pd.Series((X > 0).sum(1)).rank(method="average").to_numpy()
    return (n - 0.5) / len(X)


def remove_drift(X, t):
    """Subtract the smooth trend along t from each molecule's detection and level."""
    B = SplineTransformer(n_knots=6, degree=3).fit_transform(t[:, None])
    detected = X > 0
    flag = detected.astype(float)
    flag -= B @ np.linalg.lstsq(B, flag, rcond=None)[0]
    level = np.zeros_like(X)
    for j in range(X.shape[1]):
        m = detected[:, j]
        if m.sum() > 10:
            coef = np.linalg.lstsq(B[m], X[m, j], rcond=1e-6)[0]
            level[m, j] = X[m, j] - B[m] @ coef
    return np.hstack([level, flag])


def within_stratum_auc(y, p, stratum, fold):
    """AUC over positive/negative pairs from the same stratum and test fold."""
    total, pairs = 0.0, 0
    for f in np.unique(fold):
        for b in np.unique(stratum):
            m = (fold == f) & (stratum == b)
            n_pos = int(y[m].sum())
            w = n_pos * (int(m.sum()) - n_pos)
            if w:
                total += w * roc_auc_score(y[m], p[m])
                pairs += w
    return total / pairs if pairs else 0.5


def main(in_path, out_path):
    data = pd.read_csv(in_path)
    features = [c for c in data.columns if c.startswith("feature_")]
    X = np.nan_to_num(data[features].to_numpy(dtype=float))
    y = data["outcome"].to_numpy(dtype=int)
    person = data["person_id"].astype(str).to_numpy()

    t = drift_position(X)
    Z = remove_drift(X, t)
    # strata of about 40 neighbouring samples along the drift
    stratum = np.minimum((t * max(1, len(y) // 40)).astype(int), max(1, len(y) // 40) - 1)

    scores = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        p = np.zeros(len(y))
        fold = np.zeros(len(y), dtype=int)
        for f, (tr, te) in enumerate(cv.split(Z, y, person)):
            fold[te] = f
            if len(np.unique(y[tr])) < 2:
                p[te] = 0.5
                continue
            models = [
                LogisticRegression(C=0.001, max_iter=5000),
                RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                       random_state=seed, n_jobs=-1),
            ]
            p[te] = np.mean([m.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
                             for m in models], axis=0)
        scores.append(within_stratum_auc(y, p, stratum, fold))

    auc = float(np.mean(scores))
    print(f"trait rate per drift stratum: "
          f"{[round(float(y[stratum == b].mean()), 2) for b in np.unique(stratum)]}, "
          f"AUC per repeat: {np.round(scores, 3).tolist()}", file=sys.stderr)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
