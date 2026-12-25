"""Patient-level leave-pair-out AUC for a nearest-centroid classifier."""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Expected a single outcome per patient")
    genes = [c for c in data if c.startswith("gene_")]
    x = patients[genes].mean().to_numpy()
    return x @ x.T, patients.outcome.first().to_numpy()


def evaluate(kernel, y):
    # Hold out one case and one control together. Rank both by the
    # projection onto the difference between training class means.
    cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    i, j = cases[:, None], controls[None, :]
    diagonal = kernel.diagonal()
    cross = kernel[i, j]

    # Dot products of (x_i - x_j) with each training centroid.
    positive = kernel[:, cases].sum(axis=1)
    negative = kernel[:, controls].sum(axis=1)
    case_score = (positive[i] - positive[j] - diagonal[i] + cross) / (len(cases) - 1)
    control_score = (negative[i] - negative[j] - cross + diagonal[j]) / (len(controls) - 1)
    margin = case_score - control_score
    return float((margin > 0).mean() + 0.5 * (margin == 0).mean())


if __name__ == "__main__":
    auc = evaluate(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
