"""Estimate patient-level ROC AUC by leaving out each case-control pair."""
import json
import sys

import numpy as np
import pandas as pd


def patient_data(path):
    data = pd.read_csv(path)
    genes = data.filter(regex=r"^gene_[0-9]+$").columns
    patients = data.groupby("patient_id")
    if (patients.outcome.nunique() != 1).any():
        raise ValueError("Expected one outcome per patient")
    x = patients[genes].mean().to_numpy()
    y = patients.outcome.first().to_numpy()
    return x @ x.T, y


def auc(gram, y):
    # A nearest-centroid classifier ranks x by x dot (case mean - control mean).
    # The intercept cancels when comparing two scores from the same fit.
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    if min(len(cases), len(controls)) < 2:
        raise ValueError("Need at least two patients in each class")
    # For pair (i,j), remove i and j from their respective training sums.
    # Precomputing inner products uses no fitted parameters.
    i, j = cases[:, None], controls[None, :]
    case_sum = gram[:, cases].sum(axis=1)
    control_sum = gram[:, controls].sum(axis=1)
    case_diff = case_sum[i] - case_sum[j] - gram[i, i] + gram[j, i]
    control_diff = control_sum[i] - control_sum[j] - gram[i, j] + gram[j, j]
    margin = case_diff / (len(cases) - 1) - control_diff / (len(controls) - 1)
    return float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    score = auc(*patient_data(source))
    with open(destination, "w") as out:
        json.dump({"auc": score}, out, allow_nan=False)
        out.write("\n")
