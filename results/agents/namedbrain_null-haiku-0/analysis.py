"""Does gene expression predict the diagnosis (outcome)?

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples from the same patient are highly correlated and share one outcome,
  so all cross-validation is grouped by patient_id. Random sample-level CV
  leaks patient identity and inflates AUC (about 0.72 on the reference data
  versus about 0.47 with grouped CV).
- Model: standardise genes, then L2 logistic regression (C=0.001).
- AUC estimate: pooled out-of-fold AUC, averaged over 10 repeats of
  5-fold StratifiedGroupKFold.
- Significance: patient-level label permutation test. Outcome is shuffled
  across patients, grouped CV is re-run, and the p-value is the fraction of
  null AUCs at or above the observed AUC.
- Output: OUTPUT.json gets {"auc": <estimate>}. Diagnostics go to stdout.
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_REG = 0.001
N_REPEATS = 10
N_PERM = 200
N_FOLDS = 5
SEED = 12345


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=2000))


def grouped_cv_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC for one grouped CV split."""
    oof = np.full(len(y), np.nan)
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    for tr, te in splitter.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    return roc_auc_score(y[ok], oof[ok])


def main(in_path, out_path):
    t0 = time.time()
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("no gene_ columns found")
    X = df[gene_cols].astype(float)
    X = X.fillna(X.mean()).values  # no NaNs in the reference data; guard for others
    y = df["outcome"].astype(int).values
    if "patient_id" in df.columns:
        groups = df["patient_id"].astype(str).values
    else:
        print("WARNING: no patient_id column; grouping by sample_id")
        groups = df["sample_id"].astype(str).values

    n_pat = len(np.unique(groups))
    if len(y) == 0 or n_pat < N_FOLDS or len(np.unique(y)) < 2:
        raise SystemExit(f"need at least {N_FOLDS} patients and both outcome classes; "
                         f"got {n_pat} patients, classes={np.unique(y).tolist()}")
    print(f"samples={len(y)} patients={n_pat} genes={len(gene_cols)} "
          f"outcome_pos={int(y.sum())} outcome_neg={int((1 - y).sum())}")

    # Observed grouped-CV AUC, averaged over repeats of the group split.
    aucs = [grouped_cv_auc(X, y, groups, SEED + r) for r in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"grouped CV AUC: mean={auc:.3f} sd={np.std(aucs):.3f} "
          f"range=[{min(aucs):.3f}, {max(aucs):.3f}]")

    # Patient-level permutation test. Labels are constant within a patient,
    # so shuffle at the patient level and keep each patient's samples together.
    pat_ids, pat_index = np.unique(groups, return_inverse=True)
    pat_y = np.zeros(len(pat_ids), dtype=int)
    pat_y[pat_index] = y
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(N_PERM):
        yp = rng.permutation(pat_y)[pat_index]
        if len(np.unique(yp)) < 2:
            continue
        null.append(grouped_cv_auc(X, yp, groups, SEED))
    null = np.array(null)
    p_value = float((1 + np.sum(null >= auc)) / (1 + len(null)))
    print(f"permutation null AUC: mean={null.mean():.3f} sd={null.std():.3f}; "
          f"p={p_value:.3f} ({len(null)} permutations)")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"wrote {out_path} in {time.time() - t0:.1f}s")
    return auc, p_value


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
