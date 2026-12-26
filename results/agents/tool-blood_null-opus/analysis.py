"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC on NEW PATIENTS of a gene expression classifier for `outcome`.

The samples include unlabelled repeat visits by the same people. Patients are therefore inferred from
expression alone (never from outcome) and kept whole on one side of every split. All scaling and gene
selection happens inside the training folds. The model is fixed in advance; nothing is tuned on the AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS, N_REPEATS, TOP_GENES = 5, 10, 50
LINK_Z = 3.5       # how far above the noise a residual correlation must be to link two rows


def residual_similarity(X):
    """Robust z-score of row-to-row correlation, after removing broad shared variation."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    iu = np.triu_indices(len(Z), 1)
    total, ks = 0, [k for k in (8, 10, 12, 15) if k < len(S) - 2]
    for k in ks:
        C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
        c = C[iu]
        med = np.median(c)
        total = total + (C - med) / (1.4826 * np.median(np.abs(c - med)))
    return total / len(ks)


def infer_patients(X):
    """Union of deadsalmon's guess and extra links; a false link is cheap, a missed one leaks."""
    base = np.asarray(find_groups(X).groups)
    sim = residual_similarity(X.to_numpy())
    link = (base[:, None] == base[None, :]) | (sim > LINK_Z)
    return connected_components(link, directed=False)[1]


def patient_weights(groups):
    return 1.0 / np.bincount(groups)[groups]


def fit_predict(Xtr, ytr, wtr, Xte):
    """Average of two L2 logistic regressions: all genes, and the top genes of the training fold."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    m1 = np.average(A[ytr == 1], axis=0, weights=wtr[ytr == 1])
    m0 = np.average(A[ytr == 0], axis=0, weights=wtr[ytr == 0])
    top = np.argsort(-np.abs(m1 - m0))[:TOP_GENES]
    out = 0
    for cols in (np.arange(A.shape[1]), top):
        scale = np.sqrt(len(cols))
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        model.fit(A[:, cols] / scale, ytr, sample_weight=wtr)
        s = model.decision_function(A[:, cols] / scale)
        out = out + (model.decision_function(B[:, cols] / scale) - s.mean()) / (s.std() + 1e-9)
    return out


def cv_auc(X, y, groups, n_repeats=N_REPEATS):
    w = patient_weights(groups)
    aucs = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            p = fit_predict(X[tr], y[tr], w[tr], X[te])
            # each patient counts once, however many visits they made
            aucs.append(roc_auc_score(y[te], p, sample_weight=w[te]))
    return float(np.mean(aucs)) if aucs else 0.5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]].astype(float)
    return X.fillna(X.median()).fillna(0.0), df["outcome"].to_numpy().astype(int)


def main(inp, out):
    X, y = load(inp)
    groups = infer_patients(X)
    auc = cv_auc(X.to_numpy(), y, groups)
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(sys.argv[1], sys.argv[2])
