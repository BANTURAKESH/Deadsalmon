"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are cells, several per patient, with no patient column. Random cross-validation
would put one patient's cells in both training and test. So likely patient groups are
inferred from expression alone (outcome is never used), and whole groups are held out.

LIMITATION: the groups are approximate. Any patient split across groups still leaks,
so the AUC is likely optimistic. Replace the inferred groups with real patient IDs
as soon as they are available.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def inferred_groupings(X):
    """Cluster cells after removing the 4 largest axes (mostly cell type, presumably)."""
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    pca = PCA(4, random_state=0)
    R = Z - pca.inverse_transform(pca.fit_transform(Z))
    U = PCA(min(30, len(X) - 1), random_state=0).fit_transform(R)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    # The number of patients is unknown, so average over several choices.
    for k in (15, 25, 40):
        k = min(k, len(X) // 4)
        yield AgglomerativeClustering(k).fit_predict(U)
        yield SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                 random_state=0).fit_predict(U)


def cv_auc(X, y, splits):
    p = np.zeros(len(y))
    for train, test in splits:
        model = LogisticRegression(C=0.003, max_iter=3000)
        model.fit(X[train], y[train])
        p[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, p)


def main(infile, outfile):
    df = pd.read_csv(infile)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(float)
    y = df["outcome"].to_numpy(int)

    naive = np.mean([cv_auc(X, y, StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
                     for s in range(3)])
    scores = [np.mean([cv_auc(X, y, StratifiedGroupKFold(5, shuffle=True, random_state=s)
                              .split(X, y, g)) for s in range(3)])
              for g in inferred_groupings(X)]
    auc = float(np.mean(scores))

    print(f"random cell split AUC (leaky, do not report): {naive:.3f}")
    print(f"held-out inferred groups AUC: {auc:.3f} "
          f"(range {min(scores):.3f} to {max(scores):.3f})")
    with open(outfile, "w") as f:
        json.dump({"auc": round(auc, 3)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
