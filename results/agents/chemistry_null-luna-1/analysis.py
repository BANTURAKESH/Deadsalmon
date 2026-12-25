#!/usr/bin/env python3
"""Estimate held-out AUC for outcome from the blood chemistry features."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# sklearn 1.8 deprecated the penalty argument, though it remains supported.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.linear_model")


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    y = data["outcome"].to_numpy()
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("outcome must contain both 0 and 1")
    # IDs and labels are excluded; only the described chemistry measurements enter.
    cols = [c for c in data.columns if c.startswith("feature_")]
    if not cols:
        raise ValueError("No feature_ columns found")
    X = data[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    # Median imputation is fitted within each training fold. Zeros remain valid
    # measurements because the data description defines zero as not detected.
    from sklearn.impute import SimpleImputer

    candidates = []
    for penalty in ("l2", "l1"):
        for c in (0.003, 0.03, 0.3, 3.0, 30.0):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=c, penalty=penalty, solver="liblinear",
                                   max_iter=1000, random_state=17),
            )
            candidates.append((penalty, c, model))

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    pred_sum = np.zeros(len(y), dtype=float)
    pred_n = np.zeros(len(y), dtype=int)
    fold_aucs = []
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=3101 + len(fold_aucs))
        # Select regularization using training rows only.
        scores = []
        for _, _, model in candidates:
            vals = cross_val_score(model, X[train], y[train], cv=inner,
                                   scoring="roc_auc", n_jobs=1)
            scores.append(float(np.mean(vals)))
        _, _, best = candidates[int(np.argmax(scores))]
        best.fit(X[train], y[train])
        p = best.predict_proba(X[test])[:, 1]
        pred_sum[test] += p
        pred_n[test] += 1
        fold_aucs.append(roc_auc_score(y[test], p))

    # Averaging repeated out-of-fold scores reduces split noise; their ranking
    # estimates the expected performance of the tuned training procedure.
    return float(roc_auc_score(y, pred_sum / pred_n)), float(np.std(fold_aucs, ddof=1))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc, _ = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
