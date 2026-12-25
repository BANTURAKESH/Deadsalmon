"""Patient-level leave-pair-out AUC for a nearest-centroid classifier."""
import json
import sys

import numpy as np
import pandas as pd


def patient_data(path):
    data = pd.read_csv(path)
    groups = data.groupby("patient_id")
    if (groups.outcome.nunique() != 1).any():
        raise ValueError("Expected one outcome per patient")
    genes = [c for c in data if c.startswith("gene_")]
    return groups[genes].mean().to_numpy(), groups.outcome.first().to_numpy()


def estimate_auc(gram, y):
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    if min(len(cases), len(controls)) < 2:
        raise ValueError("Need at least two patients per class")

    # Rank x by x @ (case_mean - control_mean). For each test pair
    # subtract both held-out patients from the respective training sums.
    # Cached gene dot products allow all pairs to be evaluated at once.
    cross = gram[np.ix_(cases, controls)]
    norms = gram.diagonal()
    case_sum = gram[:, cases].sum(axis=1)
    control_sum = gram[:, controls].sum(axis=1)
    case_diff = (case_sum[cases, None] - norms[cases, None]
                 - case_sum[controls] + cross) / (len(cases) - 1)
    control_diff = (control_sum[cases, None] - cross
                    - control_sum[controls] + norms[controls]) / (len(controls) - 1)
    margin = case_diff - control_diff
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


if __name__ == "__main__":
    x, labels = patient_data(sys.argv[1])
    auc = estimate_auc(x @ x.T, labels)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
