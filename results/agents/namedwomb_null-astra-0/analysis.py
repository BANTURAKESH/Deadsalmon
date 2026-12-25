"""Patient-level leave-pair-out validation of a nearest-centroid classifier."""
import json
import sys
import numpy as np
import pandas as pd


def pair_auc(gram, y):
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    if min(len(cases), len(controls)) < 2:
        raise ValueError("Need two or more patients per class")

    # Rank by x dot (case centroid - control centroid), equivalent to
    # comparing squared distances to the training centroids.
    # For each held-out pair i,j compute (x_i - x_j) dot each centroid,
    # subtracting contributions of held-out patients before averaging.
    i, j = cases[:, None], controls[None, :]
    diag = gram.diagonal()
    cross = gram[i, j]
    pos = gram[:, cases].sum(axis=1)
    neg = gram[:, controls].sum(axis=1)
    case_diff = (pos[i] - pos[j] - diag[i] + cross) / (len(cases) - 1)
    control_diff = (neg[i] - neg[j] - cross + diag[j]) / (len(controls) - 1)
    margin = case_diff - control_diff
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


def analyze(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if (patients.outcome.nunique() != 1).any():
        raise ValueError("Inconsistent patient outcomes")
    y = patients.outcome.first().to_numpy()
    genes = [c for c in data if c.startswith("gene_")]
    x = patients[genes].mean().to_numpy()
    gram = x @ x.T
    auc = pair_auc(gram, y)

    # One-sided test repeating validation with patient labels shuffled.
    rng = np.random.default_rng(42)
    trials = 4999
    hits = sum(pair_auc(gram, rng.permutation(y)) >= auc for _ in range(trials))
    print(f"Patients: {len(y)}, AUC: {auc:.4f}, permutation p: {(hits+1)/(trials+1):.4f}")
    return auc


if __name__ == "__main__":
    _, source, destination = sys.argv
    result = analyze(source)
    with open(destination, "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
        output.write("\n")
