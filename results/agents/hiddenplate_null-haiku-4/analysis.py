"""Gene-expression classifier for disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: standardized gene expression (gene_* columns only; sample_id is NOT
used as a feature) -> L2 logistic regression. The regularization strength C
is chosen by an inner CV on each outer training fold, so the AUC is an honest
nested estimate.

AUC estimate: repeated stratified 5-fold CV. For each repeat, out-of-fold
scores are pooled over all samples and scored with ROC AUC; the reported
value is the mean over repeats.

Diagnostics printed to stdout (not written to the JSON): a permutation
p-value for the nested-CV AUC, and the AUC of sample_id alone as a
batch/collection-order check.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_GRID = np.logspace(-3, 0, 4)
N_REPEATS = 5
N_FOLDS = 5
N_PERM = 20
SEED = 0


def nested_cv_auc(X, y, n_repeats=N_REPEATS, seed=SEED):
    """Mean over repeats of the pooled out-of-fold AUC."""
    aucs = []
    for r in range(n_repeats):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegressionCV(
                    Cs=C_GRID, cv=3, penalty="l2", max_iter=2000,
                    scoring="roc_auc", random_state=seed,
                ),
            )
            model.fit(X[tr], y[tr])
            oof[te] = model.decision_function(X[te])
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        sys.exit("no gene_* columns found")
    if "outcome" not in df.columns:
        sys.exit("no outcome column found")
    X = df[gene_cols].astype(float).to_numpy()
    y = df["outcome"].astype(int).to_numpy()
    if X.shape[0] != len(y) or len(np.unique(y)) < 2:
        sys.exit("need two outcome classes")

    auc = nested_cv_auc(X, y)

    # Diagnostic: permutation null for the same pipeline (one repeat each).
    rng = np.random.default_rng(SEED)
    null = np.array([
        nested_cv_auc(X, rng.permutation(y), n_repeats=1, seed=SEED)
        for _ in range(N_PERM)
    ])
    p_perm = (np.sum(null >= auc) + 1) / (N_PERM + 1)

    # Diagnostic: sample_id alone (only if present) as a collection-order check.
    id_note = ""
    if "sample_id" in df.columns:
        num = df["sample_id"].astype(str).str.extract(r"(\d+)")[0].astype(float)
        if num.notna().all():
            id_note = f" sample_id-only AUC={roc_auc_score(y, num):.3f}"

    print(f"n={len(y)} genes={len(gene_cols)} "
          f"nested_cv_auc={auc:.3f} perm_null_mean={null.mean():.3f} "
          f"perm_null_max={null.max():.3f} p_perm={p_perm:.3f}{id_note}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
