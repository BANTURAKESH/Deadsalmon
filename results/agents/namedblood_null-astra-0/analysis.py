"""Patient-level nearest-centroid classifier with leave-pair-out validation."""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    data = pd.read_csv(path, dtype={"patient_id": str})
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Expected one disease status per patient")
    y = patients.outcome.first().to_numpy()
    genes = data.filter(regex=r"^gene_[0-9]+$").columns
    x = patients[list(genes)].mean().to_numpy()
    return x @ x.T, y


def auc(kernel, y):
    cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if min(len(cases), len(controls)) < 2:
        raise ValueError("Need at least two patients per class")
    # Rank by x dot (case centroid - control centroid), equivalent to
    # comparing squared distances up to a common shift and scale.
    # For every held-out case i and control j, evaluate the score
    # difference using inner products, excluding both from training.
    cross = kernel[np.ix_(cases, controls)]
    diag = kernel.diagonal()

    def gap(group):
        sums = kernel[:, group].sum(axis=1)
        return sums[cases, None] - sums[None, controls]

    case_gap = (gap(cases) - diag[cases, None] + cross) / (len(cases) - 1)
    control_gap = (gap(controls) - cross + diag[None, controls]) / (len(controls) - 1)
    margin = case_gap - control_gap
    return float((margin > 0).mean() + 0.5 * (margin == 0).mean())


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    result = auc(*load(source))
    with open(destination, "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
