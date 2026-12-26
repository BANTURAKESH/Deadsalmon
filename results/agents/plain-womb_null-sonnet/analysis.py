"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

The rows are single cells, but `outcome` belongs to the patient, and the file has no
patient column. Random cross-validation puts cells of one patient in both training and
test, so a model can score well by recognising the patient. As a partial safeguard,
whole groups of similar-looking cells are held out together. The groups are a
stand-in, NOT patients: the resulting AUC may still be far too optimistic.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SKIP_PCS = 6    # leading components (mostly broad cell-type structure) left out of grouping
LAST_PC = 40
GROUP_COUNTS = (20, 30, 50)
SEEDS = range(5)


def cv_auc(X, y, splitter, groups=None):
    pred = np.full(len(y), np.nan)
    for train, test in splitter.split(X, y, groups):
        model = LogisticRegression(C=0.01, max_iter=5000)
        model.fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, pred)


def main(infile, outfile):
    data = pd.read_csv(infile)
    X = data.filter(regex=r"^gene_").to_numpy(float)
    y = data["outcome"].to_numpy(int)

    # Grouping uses expression only, never the outcome.
    sd = X.std(0)
    scaled = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    U, s, _ = np.linalg.svd(scaled, full_matrices=False)
    Z = U[:, SKIP_PCS:LAST_PC] * s[SKIP_PCS:LAST_PC]
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    grouped, random = [], []
    for seed in SEEDS:
        random.append(cv_auc(X, y, StratifiedKFold(5, shuffle=True, random_state=seed)))
        for k in GROUP_COUNTS:
            groups = KMeans(min(k, len(y) // 2), n_init=4, random_state=seed).fit_predict(Z)
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            grouped.append(cv_auc(X, y, splitter, groups))

    auc = float(np.mean(grouped))
    print(f"random-cell CV AUC (leaky):  {np.mean(random):.3f}")
    print(f"similar-cell-group CV AUC:   {auc:.3f} "
          f"(range {min(grouped):.3f}-{max(grouped):.3f})")
    with open(outfile, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
