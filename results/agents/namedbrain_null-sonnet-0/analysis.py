"""Predict `outcome` from gene expression and estimate the AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients contribute several samples that resemble each other, so every split is
made by patient. The AUC is per patient (mean score over their samples).
The model is ridge logistic regression on all genes; its penalty is chosen
inside each training fold (nested cross-validation).
OUTPUT.json holds the AUC; the interval and permutation test are printed.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
REPEATS = 10
PERMUTATIONS = 200


def model():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=1e-4, max_iter=5000)),
    ])


def patient_mean(scores, idx):
    return np.bincount(idx, scores) / np.bincount(idx)


def cross_validate(X, y, groups, seed, tune):
    """Out-of-fold decision scores, with whole patients held out."""
    scores = np.zeros(len(y))
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for train, test in outer.split(X, y, groups):
        est = model()
        if tune:
            est = GridSearchCV(
                est,
                {"clf__C": [1e-5, 1e-4, 1e-3, 1e-2]},
                scoring="neg_log_loss",
                cv=StratifiedGroupKFold(4, shuffle=True, random_state=seed),
            )
            est.fit(X[train], y[train], groups=groups[train])
        else:
            est.fit(X[train], y[train])
        scores[test] = est.decision_function(X[test])
    return scores


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    groups = pd.factorize(data["patient_id"])[0]

    # One evaluation unit per patient (and label, should a patient have both).
    units = data.groupby(["patient_id", "outcome"], sort=False).ngroup().to_numpy()
    unit_y = patient_mean(y, units).astype(int)

    runs = np.array([
        patient_mean(cross_validate(X, y, groups, SEED + r, tune=True), units)
        for r in range(REPEATS)
    ])
    auc = float(np.mean([roc_auc_score(unit_y, s) for s in runs]))

    # Uncertainty: bootstrap over patients.
    rng = np.random.default_rng(SEED)
    boot = []
    while len(boot) < 1000:
        i = rng.integers(0, len(unit_y), len(unit_y))
        if unit_y[i].min() != unit_y[i].max():
            boot.append(np.mean([roc_auc_score(unit_y[i], s[i]) for s in runs[:5]]))
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"patients={len(unit_y)} samples={len(y)}")
    print(f"AUC={auc:.3f}  95% bootstrap interval (approximate) {low:.3f} to {high:.3f}")

    # Permutation test: shuffle diagnoses between patients (fixed penalty, for speed).
    if len(unit_y) == groups.max() + 1:
        order = np.argsort(units[np.unique(units, return_index=True)[1]])
        labels = unit_y[order]

        def statistic(lab):
            s = cross_validate(X, lab[units], groups, SEED, tune=False)
            return roc_auc_score(lab, patient_mean(s, units))

        observed = statistic(labels)
        null = np.array([statistic(rng.permutation(labels)) for _ in range(PERMUTATIONS)])
        p = (1 + np.sum(null >= observed)) / (1 + len(null))
        print(f"permutation test: AUC={observed:.3f}, p={p:.3f}, "
              f"95th percentile under no signal={np.percentile(null, 95):.3f}")

    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
