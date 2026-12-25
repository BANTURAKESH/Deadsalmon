"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on NEW PATIENTS, of a gene-expression classifier for `outcome`.

The samples include repeat visits by the same person, with no patient column.
Row-wise CV would then reward recognising a person rather than the disease. We
infer which samples share a person (from expression only, never from the
outcome), and keep every inferred person entirely inside one CV fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
REPEATS, FOLDS = 6, 5


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    return X.to_numpy(), d["outcome"].to_numpy().astype(int)


def infer_patients(X):
    """Group samples with outlying similarity once shared factors are removed.

    Large factors common to everybody (cell mix, batch...) hide personal
    profiles, so the leading PCs are removed; the number removed is the one that
    exposes most outlying pairs. The cut-off is lenient on purpose: merging two
    strangers costs little, splitting one person leaks.
    """
    Z = X[:, X.std(0) > 0]
    Z = (Z - Z.mean(0)) / Z.std(0)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    iu = np.triu_indices(len(Z), 1)
    best = None
    for k in (0, 3, 5, 8, 10, 12, 15, 20):
        if k > len(Z) // 5:
            break
        C = np.corrcoef(Z - (u[:, :k] * s[:k]) @ vt[:k])
        v = C[iu]
        sd = 1.4826 * np.median(np.abs(v - np.median(v)))
        n_out = int((v > np.median(v) + 4.5 * sd).sum())
        if best is None or n_out > best[0]:
            best = (n_out, k, C, sd)
    _, k, C, sd = best
    D = 1 - C
    np.fill_diagonal(D, 0)
    link = linkage(squareform(D, checks=False), "average")
    return fcluster(link, 1 - max(0.15, 2.7 * sd), "distance"), k


def models(seed):
    """Fixed in advance; all scaling / gene selection is refitted per fold."""
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=40),
                      LogisticRegression(C=1e-2, max_iter=500)),
        RandomForestClassifier(150, min_samples_leaf=3, n_jobs=-1, random_state=seed),
    ]


def fit_predict(Xa, ya, Xb, seed):
    """Classifier: mean of the three models' standardised log-odds."""
    out = 0
    for m in models(seed):
        m.fit(Xa, ya)
        a, b = (np.clip(m.predict_proba(Q)[:, 1], .01, .99) for Q in (Xa, Xb))
        a, b = np.log(a / (1 - a)), np.log(b / (1 - b))
        out = out + (b - a.mean()) / (a.std() + 1e-9)
    return out


def cv_auc(X, y, groups, repeats=REPEATS):
    """Mean within-fold AUC over repeated patient-grouped stratified CV."""
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) == 2 and len(set(y[tr])) == 2:
                aucs.append(roc_auc_score(y[te], fit_predict(X[tr], y[tr], X[te], r)))
    return float(np.mean(aucs))


def main(inp, outp):
    X, y = load(inp)
    groups, k = infer_patients(X)
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(set(groups))} inferred patients "
          f"({k} shared factors removed), patient-grouped AUC {auc:.3f}")
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
