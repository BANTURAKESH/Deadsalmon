"""Gene-expression classifier for disease progression, with plate-batch control.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Findings this script is built around:
  * `sample_id` encodes the assay plate (P1..P4). Plate is almost perfectly
    confounded with outcome (P1 and P4 mostly progressed, P2 and P3 mostly did
    not), and the genes identify the plate with ~100% accuracy. So a naive
    gene classifier learns plate, not biology.
  * To remove that, genes are centred within each plate. The plate means are
    estimated from the TRAINING folds only inside cross-validation, so no test
    sample contributes to its own centring. (Centring on the full data gives a
    spurious AUC well below 0.5, because the plate mean then encodes the
    held-out labels.)

The reported AUC is the repeated, stratified 5-fold out-of-fold AUC of the
plate-centred logistic regression. Naive and plate-only AUCs are printed for
context only; the JSON contains just the reported value.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SEEDS = 10
N_PERM = 20
N_FOLDS = 5
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy().astype(float)
    plate = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    return X, y, plate


def centre_by_plate(Xtr, ptr, Xte, pte):
    """Subtract per-plate means. Means come from training rows of that plate;
    a test plate unseen in training falls back to its own (label-free) mean."""
    Xtr = Xtr.copy()
    Xte = Xte.copy()
    for p in np.unique(np.concatenate([ptr, pte])):
        mtr = ptr == p
        mte = pte == p
        if mtr.any():
            mu = Xtr[mtr].mean(axis=0)
        else:
            mu = Xte[mte].mean(axis=0)
        Xtr[mtr] -= mu
        Xte[mte] -= mu
    return Xtr, Xte


def oof_auc(X, y, plate, seed, centre=True, C=C_REG):
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        Xtr, Xte = X[tr], X[te]
        if centre:
            Xtr, Xte = centre_by_plate(Xtr, plate[tr], Xte, plate[te])
        sc = StandardScaler().fit(Xtr)
        model = LogisticRegression(C=C, max_iter=5000)
        model.fit(sc.transform(Xtr), y[tr])
        pred[te] = model.predict_proba(sc.transform(Xte))[:, 1]
    return roc_auc_score(y, pred)


def repeated_auc(X, y, plate, centre=True, seeds=N_SEEDS):
    vals = [oof_auc(X, y, plate, s, centre=centre) for s in range(seeds)]
    return float(np.mean(vals)), float(np.std(vals))


def main(inp, outp):
    X, y, plate = load(inp)

    auc, sd = repeated_auc(X, y, plate, centre=True)
    print(f"plate-centred gene model: AUC {auc:.3f} (sd over CV seeds {sd:.3f})")

    naive, _ = repeated_auc(X, y, plate, centre=False, seeds=3)
    print(f"naive gene model (no plate control): AUC {naive:.3f}")

    # Null distribution for the centred model: permuted labels.
    rng = np.random.default_rng(0)
    null = []
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        null.append(oof_auc(X, yp, plate, seed=0, centre=True))
    print(f"permutation null (centred): mean {np.mean(null):.3f}, "
          f"sd {np.std(null):.3f}, max {np.max(null):.3f}")

    with open(outp, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
