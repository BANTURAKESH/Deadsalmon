"""Predict `outcome` (disease progression) from gene expression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
  * Features: every column named gene_* (falls back to all numeric columns
    other than sample_id / outcome).
  * Model: StandardScaler -> L2 logistic regression. The regularisation strength
    C is chosen by an inner 3-fold CV inside each outer training fold.
  * Evaluation: nested CV. Outer loop is 5-fold stratified, repeated 5 times.
    Every outer fold is scored on data the model and the C choice never saw.
    The reported AUC is the mean of the 25 outer-fold AUCs.
  * Control: the same procedure on shuffled labels is printed as a sanity check
    (should be ~0.5). It is not written to the JSON.

Output: {"auc": <float>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_GRID = [0.001, 0.01, 0.1, 1.0]
N_OUTER_SPLITS = 5
N_OUTER_REPEATS = 5
N_INNER_SPLITS = 3
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        genes = [c for c in df.select_dtypes("number").columns if c not in ("outcome",)]
    X = df[genes].apply(pd.to_numeric, errors="coerce")
    keep = X.notna().all(axis=1)
    if not keep.all():
        print("dropping %d rows with missing gene values" % (~keep).sum())
    X = X[keep].to_numpy(dtype=float)
    y = df.loc[keep, "outcome"].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise SystemExit("outcome must be 0/1")
    return X, y


def build_model(seed):
    inner = StratifiedKFold(N_INNER_SPLITS, shuffle=True, random_state=seed)
    base = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", max_iter=5000))
    return GridSearchCV(base, {"logisticregression__C": C_GRID}, scoring="roc_auc", cv=inner)


def nested_auc(X, y, seed=SEED):
    outer = RepeatedStratifiedKFold(
        n_splits=N_OUTER_SPLITS, n_repeats=N_OUTER_REPEATS, random_state=seed
    )
    scores = cross_val_score(build_model(seed), X, y, cv=outer, scoring="roc_auc")
    return scores


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    print("samples=%d features=%d positives=%d" % (len(y), X.shape[1], int(y.sum())))

    scores = nested_auc(X, y)
    auc = float(np.mean(scores))
    print("nested CV AUC: %.4f (sd across 25 outer folds %.4f, min %.4f)"
          % (auc, float(np.std(scores)), float(np.min(scores))))

    # Sanity control: labels shuffled, same procedure. Expect ~0.5.
    rng = np.random.default_rng(SEED)
    y_shuffled = rng.permutation(y)
    null = nested_auc(X, y_shuffled, seed=SEED)
    print("shuffled-label control AUC: %.4f" % float(np.mean(null)))

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
