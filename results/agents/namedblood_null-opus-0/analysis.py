"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on patients not seen in training, of a classifier predicting
`outcome` from the gene_* columns.

* Patients contribute several samples, so folds are split by patient, never by
  sample. Each patient has total weight 1 in training, and one score (the mean
  over their held-out samples) in the AUC.
* The model is fixed in advance: the average of a ridge logistic regression on
  all genes, a logistic regression on the 30 top-ranked genes, and extra trees.
  Nothing is tuned or picked by its CV score. Imputation, scaling and gene
  selection are all fitted on the training fold only.
* AUC is computed within each test fold and averaged over repeated 5-fold CV.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
REPEATS, FOLDS, TOP_GENES = 10, 5, 30


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    groups = pd.factorize(d["patient_id"].astype(str))[0]
    return X, y, groups


def patient_mean(values, g):
    """Mean per patient, in order of sorted patient code."""
    return pd.DataFrame(values).groupby(g).mean().to_numpy()


def fit_predict(Xtr, ytr, gtr, Xte, seed):
    """Scores (n_test, 3), one column per ensemble member."""
    med = np.nan_to_num(np.nanmedian(Xtr, axis=0))
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-9
    Ztr = (Xtr[:, keep] - mu[keep]) / sd[keep]
    Zte = (Xte[:, keep] - mu[keep]) / sd[keep]
    w = 1.0 / np.bincount(gtr)[gtr]
    out = []

    # ridge logistic on all genes; rotating to sample space is exact and fast
    _, _, V = np.linalg.svd(Ztr, full_matrices=False)
    m = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=2000)
    m.fit(Ztr @ V.T, ytr, sample_weight=w)
    out.append(m.predict_proba(Zte @ V.T)[:, 1])

    # top genes, ranked by t-test on training-patient means
    P, py = patient_mean(Ztr, gtr), patient_mean(ytr, gtr)[:, 0] > 0.5
    t = np.nan_to_num(np.abs(ttest_ind(P[py], P[~py]).statistic))
    top = np.argsort(-t)[:TOP_GENES]
    m = LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)
    m.fit(Ztr[:, top], ytr, sample_weight=w)
    out.append(m.predict_proba(Zte[:, top])[:, 1])

    m = ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.05,
                             class_weight="balanced", random_state=seed)
    m.fit(Ztr, ytr, sample_weight=w)
    out.append(m.predict_proba(Zte)[:, 1])
    return np.column_stack(out)


def cv_auc(X, y, g, repeats=REPEATS, seed=0):
    """Per-repeat AUCs (repeats, 4): the ensemble, then its three members."""
    py = (patient_mean(y, g)[:, 0] > 0.5).astype(int)
    folds = max(2, min(FOLDS, np.bincount(py, minlength=2).min()))
    res = []
    for r in range(repeats):
        aucs = []
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for _, te_pat in skf.split(py, py):
            te = np.isin(g, te_pat)
            s = fit_predict(X[~te], y[~te], g[~te], X[te], seed + r)
            s = patient_mean(s, g[te])
            s = np.column_stack([s.mean(1), s])
            yt = py[np.sort(te_pat)]
            aucs.append([roc_auc_score(yt, c) for c in s.T])
        res.append(np.mean(aucs, axis=0))
    return np.array(res)


def main():
    X, y, g = load(sys.argv[1])
    auc = float(cv_auc(X, y, g)[:, 0].mean())
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"patient-level cross-validated AUC: {auc:.3f}")


if __name__ == "__main__":
    main()
