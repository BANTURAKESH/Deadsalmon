"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Sample IDs are <plate>-<well>. Plates can differ both in expression (batch effect) and
in the fraction of progressors, so a model can score well just by recognising the plate.
To prevent that:
  * each gene is centred and scaled within its plate (uses no outcome labels);
  * whole plates are held out in cross-validation;
  * the AUC only compares progressors with non-progressors on the same plate.
Gene selection and regularisation are tuned inside each training fold (nested CV).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
# (number of genes kept, inverse regularisation strength)
GRID = [(k, c) for k in (20, 100, None) for c in (1e-3, 1e-2, 1e-1)]


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    ids = d["sample_id"].astype(str)
    plate = np.where(ids.str.contains("-"), ids.str.split("-").str[0], "all")
    # IDs that do not describe real plates (mostly tiny groups): treat as one batch.
    if np.median(pd.Series(plate).value_counts()) < 8:
        plate = np.full(len(d), "all")
    return X, y, plate


def normalise(X, plate):
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    Z = np.zeros_like(X)
    for p in np.unique(plate):
        m = plate == p
        sd = X[m].std(axis=0)
        Z[m] = (X[m] - X[m].mean(axis=0)) / np.where(sd > 0, sd, 1)
    return Z


def folds(y, plate, seed):
    """Leave one plate out; stratified 5-fold if there is only one plate."""
    if len(np.unique(plate)) > 1:
        return [(np.flatnonzero(plate != p), np.flatnonzero(plate == p))
                for p in np.unique(plate)]
    n = min(5, np.bincount(y, minlength=2).min())
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y))


def fit_predict(Xtr, ytr, Xte, k, C):
    if len(np.unique(ytr)) < 2:
        return np.zeros(len(Xte))
    if k is not None and k < Xtr.shape[1]:
        score = np.abs((ytr - ytr.mean()) @ (Xtr - Xtr.mean(axis=0))) / (Xtr.std(axis=0) + 1e-12)
        keep = np.argsort(score)[-k:]
        Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    model = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
    return model.decision_function(Xte)


def pooled_auc(results):
    """Average of per-fold AUCs, weighted by the number of case/control pairs."""
    total = weight = 0.0
    for yt, s in results:
        pairs = yt.sum() * (len(yt) - yt.sum())
        if pairs:
            total += pairs * roc_auc_score(yt, s)
            weight += pairs
    return total / weight if weight else 0.5


def held_out_scores(X, y, plate, seed=0):
    """Nested CV: returns (true labels, scores) for every outer fold."""
    outer = []
    for tr, te in folds(y, plate, seed):
        Xtr, ytr = X[tr], y[tr]
        inner = folds(ytr, plate[tr], seed + 1)
        tuning = [
            pooled_auc([(ytr[b], fit_predict(Xtr[a], ytr[a], Xtr[b], k, C)) for a, b in inner])
            for k, C in GRID
        ]
        k, C = GRID[int(np.argmax(tuning))]
        outer.append((y[te], fit_predict(Xtr, ytr, X[te], k, C)))
    return outer


def main(inp, out):
    X, y, plate = load(inp)
    Z = normalise(X, plate)
    # With several plates the folds are fixed; otherwise average over a few splits.
    seeds = [0] if len(np.unique(plate)) > 1 else [0, 1, 2]
    auc = float(np.mean([pooled_auc(held_out_scores(Z, y, plate, s)) for s in seeds]))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
