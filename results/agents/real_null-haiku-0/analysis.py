"""Estimate how well acoustic voice features predict `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Recordings from the same patient are near-duplicates, and the file has no
  patient ID. Ordinary random K-fold lets a patient's other recordings sit in
  the training folds, which inflates AUC (about 0.86 with 1-nearest-neighbour,
  about 0.86 with ExtraTrees). To approximate patient-level splitting, the
  recordings are clustered on correlation distance (average linkage, about
  one cluster per 7.5 rows) and whole clusters are held out together with
  StratifiedGroupKFold.
* The reported AUC is the pooled out-of-fold AUC of an ExtraTrees classifier
  under that grouped split. Logistic regression was also tried (about 0.50
  under the same grouping) and was not chosen.
* The number is an estimate, not a guarantee: the grouping is a proxy for
  patients, and the AUC shifts with the grouping granularity (see report).
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")
SEED = 0


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].to_numpy().astype(int)
    feats = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feats].astype(float)
    X = X.fillna(X.median()).to_numpy()

    # Rank-transform each feature (feature scales differ by orders of magnitude),
    # then cluster rows on correlation distance as a patient proxy.
    Z = QuantileTransformer(n_quantiles=200, random_state=SEED).fit_transform(X)
    Zs = StandardScaler().fit_transform(Z)
    D = pairwise_distances(Zs, metric="correlation")
    D = np.nan_to_num(D, nan=0.0)
    n_clusters = max(5, int(round(len(y) / 7.5)))
    groups = AgglomerativeClustering(
        n_clusters=n_clusters, metric="precomputed", linkage="average"
    ).fit_predict(D)

    model = ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model, Z, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, proba))

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
