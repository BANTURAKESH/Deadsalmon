"""Predict `outcome` from gene expression and estimate AUC on new individuals.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Rows that come from the same person (several brain regions per donor) are kept
  in the same fold. Their grouping is guessed from the measurements with
  deadsalmon.find_groups, because no column says who the donor is.
* Model: standardise all gene columns, then L2-regularised logistic regression.
* The regularisation strength C is chosen by an inner grouped CV, inside each
  outer training split, so the outer test folds never influence the choice.
* The reported AUC is the outer-loop AUC, pooled over the held-out predictions
  and averaged over several repeats of the grouped split.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import find_groups

warnings.filterwarnings("ignore")

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
OUTER_FOLDS = 5
INNER_FOLDS = 4
REPEATS = 3


def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def inner_select(X, y, groups, seed):
    """Pick C by grouped inner CV AUC. Falls back to the middle of the grid if a fold is degenerate."""
    best_c, best_auc = C_GRID[len(C_GRID) // 2], -np.inf
    n_groups = len(np.unique(groups))
    k = min(INNER_FOLDS, n_groups)
    if k < 2 or len(np.unique(y)) < 2:
        return best_c
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for C in C_GRID:
        pred = np.zeros(len(y))
        ok = True
        for tr, te in splitter.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                ok = False
                break
            pred[te] = make_model(C).fit(X[tr], y[tr]).decision_function(X[te])
        if not ok:
            continue
        auc = roc_auc_score(y, pred)
        if auc > best_auc + 1e-9:
            best_c, best_auc = C, auc
    return best_c


def nested_grouped_auc(X, y, groups):
    repeat_aucs = []
    for rep in range(REPEATS):
        outer = StratifiedGroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=rep)
        pred = np.zeros(len(y))
        chosen = []
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            C = inner_select(X[tr], y[tr], groups[tr], seed=100 * rep + fold)
            chosen.append(C)
            model = make_model(C).fit(X[tr], y[tr])
            pred[te] = model.decision_function(X[te])
        repeat_aucs.append(roc_auc_score(y, pred))
    return float(np.mean(repeat_aucs)), repeat_aucs


def main(inp, out):
    df = pd.read_csv(inp)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)

    groups = np.asarray(find_groups(X).groups)
    auc, _ = nested_grouped_auc(X, y, groups)
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
