"""Estimate discrimination within previously unseen expression groups."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(frame):
    x = frame.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    # Four expression clusters coincide with consecutive ID blocks.
    # Use unlabeled profiles only to define validation groups.
    groups = AgglomerativeClustering(n_clusters=4).fit_predict(x)
    aucs = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        if np.unique(y[test]).size < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01))
        model.fit(x[train], y[train])
        scores = model.decision_function(x[test])
        # Compare patients scored by the same model in the same group.
        aucs.append(roc_auc_score(y[test], scores))
    if not aucs:
        raise ValueError("No group contains both outcomes")
    return float(np.mean(aucs))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    result = estimate(pd.read_csv(source))
    with open(destination, "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
        output.write("\n")
