"""Patient-level leave-pair-out evaluation of a nearest-centroid classifier."""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if not patients.outcome.nunique().eq(1).all():
        raise ValueError("Expected one disease status per patient")
    genes = data.filter(regex=r"^gene_\d+$").columns
    x = patients[list(genes)].mean().to_numpy()
    y = patients.outcome.first().to_numpy()
    # Cache inner products on the given log2 scale. No fitted preprocessing.
    return x @ x.T, y


def auc(gram, y):
    # Each cell holds out one case i and one control j. Rank both by
    # projection onto the difference of the two training class means.
    # The score difference is (x_i - x_j) dot (mean_case - mean_control).
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    if min(len(cases), len(controls)) < 2:
        raise ValueError("Need at least two patients per class")
    i, j = cases[:, None], controls[None, :]
    cross = gram[i, j]
    pos = gram[:, cases].sum(axis=1)
    neg = gram[:, controls].sum(axis=1)
    case_diff = (pos[i] - gram[i, i] - pos[j] + cross) / (len(cases) - 1)
    control_diff = (neg[i] - cross - neg[j] + gram[j, j]) / (len(controls) - 1)
    margin = case_diff - control_diff
    ties = np.isclose(margin, 0, atol=1e-9)
    return float(np.where(ties, 0.5, margin > 0).mean())


def permutation_p(gram, y, repeats=4999):
    rng = np.random.default_rng(42)
    observed = auc(gram, y)
    hits = sum(auc(gram, rng.permutation(y)) >= observed for _ in range(repeats))
    return (1 + hits) / (1 + repeats)


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    gram, labels = load(source)
    result = auc(gram, labels)
    print("One-sided patient permutation p =", permutation_p(gram, labels))
    with open(destination, "w") as output:
        json.dump({"auc": result}, output)
        output.write("\n")
