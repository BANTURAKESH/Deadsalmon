"""Gene expression -> disease progression classifier.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Reads a CSV with columns sample_id, outcome (0/1) and gene_XXXX expression
columns, fits a standardise -> univariate-select (top 20 genes by ANOVA F) ->
L2 logistic regression pipeline, and estimates its AUC on new patients with
repeated stratified 5-fold cross-validation. Scaling and gene selection are
refit inside every training fold so no information from the held-out fold
leaks into the model. The AUC written is the mean over repeats of the
pooled out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_GENES = 20          # genes kept by univariate selection (chosen inside each fold)
C_REG = 0.1           # inverse L2 regularisation strength
N_SPLITS = 5
N_REPEATS = 10
SEED = 0


def make_model():
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=N_GENES),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def cv_auc(X, y):
    """Mean over repeats of the pooled out-of-fold AUC."""
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    n_per_rep = len(y)
    oof = np.zeros((N_REPEATS, n_per_rep))
    for i, (tr, te) in enumerate(splitter.split(X, y)):
        rep = i // N_SPLITS
        model = make_model()
        model.fit(X[tr], y[tr])
        oof[rep, te] = model.predict_proba(X[te])[:, 1]
    aucs = [roc_auc_score(y, oof[r]) for r in range(N_REPEATS)]
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    warnings.filterwarnings("ignore")
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if not set(np.unique(y)) <= {0, 1}:
        sys.exit("outcome must be 0/1")

    auc = cv_auc(X, y)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"cross-validated AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
