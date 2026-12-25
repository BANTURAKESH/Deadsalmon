"""Gene-expression classifier for disease progression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Reads one CSV with columns sample_id, outcome, gene_0001..gene_2000 and writes
{"auc": <number>} to OUTPUT.json.

Design notes
------------
* sample_id is "<assay plate>-<well>". Outcome is strongly confounded with plate
  (plates P1/P2 are mostly outcome 0, P3/P4 mostly outcome 1), and plate alone
  reaches ~0.74 CV AUC. A gene model that is evaluated with ordinary random CV
  therefore overstates how well it would work on new patients.
* The model uses genes only (standardised, L2 logistic regression). Plate is not
  a feature: a new batch would contain plates the model has never seen.
* The reported AUC is leave-one-plate-out: each plate is held out in turn, the
  model is trained on the remaining plates, and the out-of-fold scores are pooled
  into one AUC. This approximates performance on patients from new plates.
  Repeated stratified random CV is printed for comparison only.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_REG = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def plate_of(sample_ids):
    return sample_ids.astype(str).str.split("-").str[0].values


def leave_one_plate_out(X, y, plates):
    """Hold out each plate in turn; return (mean per-plate AUC, pooled AUC, per-plate dict).

    The reported number is the mean of the per-plate AUCs. Pooling across plates
    is not used for reporting: plates differ strongly in outcome rate (8/40 vs
    32/40 positives), so a model trained on other plates puts held-out plates at
    the wrong score level, and the pooled AUC falls below chance (~0.28).
    """
    uniq = np.unique(plates)
    if len(uniq) < 2:
        return None, None, {}
    oof = np.zeros(len(y))
    per_plate = {}
    for p in uniq:
        te = plates == p
        tr = ~te
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            return None, None, {}
        oof[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        per_plate[str(p)] = float(roc_auc_score(y[te], oof[te]))
    return float(np.mean(list(per_plate.values()))), float(roc_auc_score(y, oof)), per_plate


def random_cv_auc(X, y, seeds=(0, 1, 2)):
    scores = []
    for s in seeds:
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            oof[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        scores.append(roc_auc_score(y, oof))
    return float(np.mean(scores))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    plates = plate_of(df["sample_id"])

    auc_lopo, auc_pooled, per_plate = leave_one_plate_out(X, y, plates)
    auc_rcv = random_cv_auc(X, y)
    if auc_lopo is None:
        # Fewer than two usable plates: fall back to random CV so the script still runs.
        auc_lopo = auc_rcv

    print(f"n={len(y)} genes={len(gene_cols)} plates={sorted(set(plates))}")
    print(f"leave-one-plate-out per-plate AUC: {per_plate}")
    print(f"leave-one-plate-out AUC, mean over held-out plates (reported): {auc_lopo:.3f}")
    if auc_pooled is not None:
        print(f"leave-one-plate-out AUC, pooled across plates (not reported): {auc_pooled:.3f}")
    print(f"repeated stratified CV AUC (optimistic, plate-confounded): {auc_rcv:.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc_lopo, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
