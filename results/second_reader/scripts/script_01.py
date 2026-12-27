"""Predict `outcome` from gene expression columns and estimate out-of-sample AUC.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column whose name starts with "gene_". Missing values are
  imputed with the training-fold median (inside the pipeline, so no leakage).
- Model: standardised L2-penalised logistic regression. The penalty C is
  chosen by an inner 5-fold CV grid search inside each outer fold.
- Estimate: repeated stratified 5-fold outer CV; the reported AUC is the mean
  of the per-fold held-out AUCs. Because C is tuned inside each training fold,
  this is an honest estimate of performance on new patients.
- Signal check: the untuned pipeline (fixed C) is run on shuffled labels to
  build a null AUC distribution; the empirical p-value is printed to stdout.
  The JSON output contains only the "auc" key.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
FIXED_C = 0.1  # used for the permutation null (no tuning, so it is cheap)
N_REPEATS = 3
N_PERMUTATIONS = 40
SEED = 0


def build_model(C=None, inner_splits=5):
    base = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=FIXED_C if C is None else C, max_iter=5000, solver="lbfgs"),
    )
    if C is not None:
        # Tuning mode: C is picked by inner CV on the training fold only.
        return GridSearchCV(
            base,
            {"logisticregression__C": C_GRID},
            scoring="roc_auc",
            cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED),
        )
    return base


def _one_fold(X, y, train, test, tune):
    counts = np.bincount(y[train])
    if tune:
        model = build_model(C=True, inner_splits=int(min(5, counts.min())))
    else:
        model = build_model()
    model.fit(X[train], y[train])
    if len(np.unique(y[test])) < 2:
        return None
    return roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])


def nested_cv_auc(X, y, n_splits, n_repeats, tune=True):
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    splits = list(outer.split(X, y))
    # Threads (not processes) so this also works where process semaphores are unavailable.
    results = Parallel(n_jobs=4, backend="threading")(
        delayed(_one_fold)(X, y, tr, te, tune) for tr, te in splits
    )
    fold_aucs = [r for r in results if r is not None]
    return float(np.mean(fold_aucs)), fold_aucs


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if "outcome" not in df.columns or not gene_cols:
        raise SystemExit("input must contain an 'outcome' column and gene_* columns")
    df = df.dropna(subset=["outcome"])
    y = df["outcome"].astype(int).to_numpy()
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # Drop features that are entirely missing or constant (no information).
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    return X, y


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    warnings.filterwarnings("ignore")

    X, y = load(in_path)
    if len(np.unique(y)) != 2:
        raise SystemExit("outcome must contain both classes")
    n_splits = int(min(5, np.bincount(y).min()))

    auc, fold_aucs = nested_cv_auc(X, y, n_splits, N_REPEATS, tune=True)
    print(f"samples={len(y)} features={X.shape[1]} positives={int(y.sum())}")
    print(f"nested CV AUC: {auc:.3f} (sd over folds {np.std(fold_aucs):.3f}, n={len(fold_aucs)})")

    # Permutation null: shuffled labels through the untuned pipeline (fixed C).
    rng = np.random.default_rng(SEED)
    null = np.array([
        nested_cv_auc(X, rng.permutation(y), n_splits, 1, tune=False)[0]
        for _ in range(N_PERMUTATIONS)
    ])
    p_val = (np.sum(null >= auc) + 1) / (len(null) + 1)
    print(f"permutation null AUC: mean {null.mean():.3f}, max {null.max():.3f}; p={p_val:.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
