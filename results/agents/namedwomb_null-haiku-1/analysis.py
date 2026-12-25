"""Does gene expression predict the pregnancy complication (outcome)?

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design
- Rows are single cells; `outcome` is constant within `patient_id`. The
  independent unit is the patient, so all validation is grouped by patient.
  A random cell-level split leaks patient identity and gives a spuriously high
  AUC (about 0.9 on this data), so it is not used.
- Model: standardized L2 logistic regression on the gene columns.
- Evaluation: repeated stratified group 5-fold CV. Each patient's score is the
  mean predicted probability over its cells; AUC is computed over patients
  (one score per patient per repeat) and averaged over repeats.
- Null: patient-level labels are permuted and the same CV is repeated to get a
  reference distribution (diagnostic only, printed to stdout).

Writes {"auc": <float>} to OUTPUT.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_REG = 0.01
N_SPLITS = 5
N_REPEATS = 10
N_PERM = 100
SEED = 0


def load(path):
    df = pd.read_csv(path)
    for col in ("patient_id", "outcome"):
        if col not in df.columns:
            raise ValueError(f"missing column: {col}")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_ columns found")
    X = df[genes].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    groups = df["patient_id"].to_numpy()
    patient_y = df.groupby("patient_id")["outcome"].first()
    return X, groups, patient_y


def grouped_auc(X, groups, patient_y, seeds):
    """Mean patient-level AUC over repeated stratified group k-fold CV."""
    cell_y = patient_y.loc[groups].to_numpy()
    n_splits = min(N_SPLITS, len(patient_y))
    aucs = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        score = np.zeros(len(cell_y))
        for tr, te in cv.split(X, cell_y, groups):
            if len(np.unique(cell_y[tr])) < 2:
                score[te] = 0.5
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=500))
            model.fit(X[tr], cell_y[tr])
            score[te] = model.predict_proba(X[te])[:, 1]
        per_patient = pd.DataFrame({"p": score, "g": groups}).groupby("g")["p"].mean()
        labels = patient_y.loc[per_patient.index].to_numpy()
        if len(np.unique(labels)) < 2:
            raise ValueError("need both outcome classes among patients")
        aucs.append(roc_auc_score(labels, per_patient.to_numpy()))
    return float(np.mean(aucs))


def main(inp, out):
    X, groups, patient_y = load(inp)
    if patient_y.nunique() < 2:
        raise ValueError("outcome has only one class")

    seeds = range(N_REPEATS)
    auc = grouped_auc(X, groups, patient_y, seeds)

    # Diagnostic: permutation reference for the patient-level AUC.
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(N_PERM):
        perm = pd.Series(rng.permutation(patient_y.to_numpy()), index=patient_y.index)
        null.append(grouped_auc(X, groups, perm, seeds=[0]))
    null = np.array(null)
    p_value = float((np.sum(null >= auc) + 1) / (len(null) + 1))

    print(f"patients={len(patient_y)} cells={len(groups)} genes={X.shape[1]}")
    print(f"patient-level grouped-CV AUC={auc:.3f}")
    print(f"permutation null mean={null.mean():.3f} sd={null.std():.3f}; one-sided p(null>=obs)={p_value:.2f}")

    with open(out, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
