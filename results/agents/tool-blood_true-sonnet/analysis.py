"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Several samples can come from one person, and there is no patient column. Rows from
the same person are therefore identified from expression and always kept in the same
fold, so the AUC refers to people the model has not seen.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_COMPONENTS = 10   # dominant shared axes removed before comparing samples
LINK = 0.26         # average residual correlation above which samples are one person
REPEATS = 10


def person_groups(X):
    """Group samples by person. Uses expression only, never the outcome."""
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_COMPONENTS, len(X) // 10)
    R = Z - (U[:, :k] * S[:k]) @ Vt[:k]
    dist = 1 - np.corrcoef(R)
    return AgglomerativeClustering(
        n_clusters=None, distance_threshold=1 - LINK, metric="precomputed", linkage="average"
    ).fit_predict(dist)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    genes = data.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = person_groups(X)

    aucs = []
    for seed in range(REPEATS):
        pred = np.zeros(len(y))
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in outer.split(X, y, groups):
            # Regularisation strength is chosen inside the training people only.
            model = GridSearchCV(
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1]},
                scoring="neg_log_loss",
                cv=StratifiedGroupKFold(4, shuffle=True, random_state=seed),
            )
            model.fit(X[train], y[train], groups=groups[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    auc = float(np.mean(aucs))
    print(f"samples={len(y)} estimated people={groups.max() + 1} "
          f"AUC={auc:.3f} (range over splits {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
