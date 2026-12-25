#!/usr/bin/env python3
"""
Predict `outcome` (inhibitor vs receptor-acting compound) from image features,
and estimate the AUC the classifier would reach on NEW compounds.

Key design point
----------------
Each compound contributes several samples (6 replicate wells in the training
file) and `outcome` is a property of the compound, not of the well.  Replicates
of one compound are near-duplicates: ~76% of total feature variance sits
between compounds.  A plain random-split CV therefore trains on siblings of
every test row and scores ~0.84, which is leakage, not generalisation.

To answer "does the image predict the type of compound for a compound we have
never seen", all replicates of a compound must stay on the same side of every
split.  We use repeated StratifiedGroupKFold grouped on `compound_id`.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 5
SEED = 0


def build_model():
    # Trees are used deliberately: a couple of feature columns carry absurd
    # outliers (|x| up to 1e17) that would dominate any scaled linear model,
    # while rank-based splits are immune to them.
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)

    feats = sorted(c for c in df.columns if c.startswith("feature_"))
    if not feats:
        raise SystemExit("no feature_* columns found")

    X = df[feats].to_numpy(dtype=float)
    # Guard against non-finite values in unseen files; trees need finite input.
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["outcome"].to_numpy(dtype=int)

    # Group on compound so that no compound is split across train and test.
    if "compound_id" in df.columns:
        groups = df["compound_id"].to_numpy()
    else:
        groups = np.arange(len(df))  # fall back to one group per row

    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep
        )
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            model = build_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]

        ok = ~np.isnan(oof)
        if ok.sum() and len(np.unique(y[ok])) == 2:
            # Pooled out-of-fold AUC: every compound is scored by a model that
            # never saw that compound, so this estimates performance on new
            # compounds.
            aucs.append(roc_auc_score(y[ok], oof[ok]))

    auc = float(np.mean(aucs)) if aucs else float("nan")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print("AUC (new compounds, %d x %d-fold grouped CV): %.4f  [sd over repeats %.4f]"
          % (N_REPEATS, N_SPLITS, auc, np.std(aucs) if aucs else float("nan")))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
