"""Predict progression from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

sample_id is "<plate>-<well>". Assay plate shifts expression, and can be linked to
outcome through how samples were laid out. A model can then score well just by
recognising the plate. To prevent that:
  * each gene is centred within its plate (uses no outcome labels);
  * the model is tested on a plate it was not trained on;
  * AUC only compares progressors with non-progressors from the same plate.
With no usable plate structure, repeated stratified 5-fold CV is used instead.
The model is fixed in advance, so nothing is tuned on the reported AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

MIN_PLATE_SIZE = 5


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    plate = d["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    # IDs that do not group into plates are treated as a single batch.
    if np.median(pd.Series(plate).value_counts()) < MIN_PLATE_SIZE:
        plate = np.full(len(y), "all")
    return X, y, plate


def centre_by_plate(X, plate):
    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
    for p in np.unique(plate):
        X[plate == p] -= X[plate == p].mean(axis=0)
    return X


def fit_predict(X_train, y_train, X_test):
    """Average of two logistic models: all genes (diffuse signal), top 50 (sparse signal)."""
    models = [
        LogisticRegression(C=1e-3, max_iter=5000),
        make_pipeline(SelectKBest(f_classif, k=min(50, X_train.shape[1])),
                      LogisticRegression(C=0.01, max_iter=5000)),
    ]
    return np.mean([m.fit(X_train, y_train).predict_proba(X_test)[:, 1] for m in models], axis=0)


def estimate_auc(X, y, plate):
    Z = centre_by_plate(X, plate)
    plates = np.unique(plate)

    if len(plates) > 1:
        total, pairs = 0.0, 0
        for p in plates:
            test = plate == p
            n_pos = int(y[test].sum())
            n_pairs = n_pos * (int(test.sum()) - n_pos)
            if n_pairs == 0 or len(np.unique(y[~test])) < 2:
                continue
            total += n_pairs * roc_auc_score(y[test], fit_predict(Z[~test], y[~test], Z[test]))
            pairs += n_pairs
        if pairs == 0:
            print("Plate and outcome are completely confounded: no evidence can be drawn.")
            return 0.5
        return total / pairs

    aucs = []
    for seed in range(5):
        pred = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(Z, y):
            pred[test] = fit_predict(Z[train], y[train], Z[test])
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    X, y, plate = load(input_path)
    for p in np.unique(plate):
        print(f"plate {p}: n={(plate == p).sum()}, progressed={y[plate == p].mean():.0%}")
    raw = estimate_auc(X, y, plate)
    print(f"AUC before applying the 0.5 floor: {raw:.3f}")
    # A score below chance is not a usable predictor in reverse; report chance.
    auc = max(0.5, float(raw))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 3)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
