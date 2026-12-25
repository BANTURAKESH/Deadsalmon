"""ECG -> heart condition classifier with patient-grouped validation.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <number>} to OUTPUT.json, where <number> is the estimated AUC on
new patients (out-of-fold AUC under patient-grouped cross-validation, averaged
over repeated splits). Extra diagnostics are printed to stdout only, so the
output file keeps the required format.

Why grouped CV: a patient contributes several recordings (rows) with the same
outcome. Ungrouped CV lets the model recognise patients it has already seen,
which inflates AUC badly. Every split here keeps each patient entirely in
train or entirely in test.
"""
import sys
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 3
N_PERMUTATIONS = 200
RANDOM_STATE = 0


def load_features(path):
    df = pd.read_csv(path)
    required = {"patient_id", "outcome"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"input is missing columns: {sorted(missing)}")
    feats = df[[c for c in df.columns if c.startswith("feature_")]].apply(
        pd.to_numeric, errors="coerce"
    )
    # Drop columns that are entirely empty and exact duplicate columns.
    feats = feats.loc[:, feats.notna().any()]
    feats = feats.loc[:, ~feats.T.duplicated()]
    y = df["outcome"].astype(int).to_numpy()
    groups = df["patient_id"].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")
    return df, feats, y, groups


def make_models():
    return {
        "logreg": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=5000),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
        ),
    }


def grouped_oof_auc(model, X, y, groups, seed):
    """Out-of-fold AUC with each patient confined to one fold."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, oof)


def permutation_p_value(X, y, groups, observed):
    """Shuffle outcomes across patients (keeping each patient's label constant)
    and see how often grouped CV reaches the observed AUC by chance."""
    rng = np.random.default_rng(RANDOM_STATE)
    patients, first_idx = np.unique(groups, return_index=True)
    patient_label = y[first_idx]
    patient_pos = {p: i for i, p in enumerate(patients)}
    row_pos = np.array([patient_pos[p] for p in groups])
    model = make_models()["logreg"]
    null = []
    for _ in range(N_PERMUTATIONS):
        shuffled = rng.permutation(patient_label)[row_pos]
        null.append(grouped_oof_auc(model, X, shuffled, groups, seed=RANDOM_STATE))
    null = np.array(null)
    p = (1 + np.sum(null >= observed)) / (1 + len(null))
    return float(p), float(np.mean(null)), float(np.percentile(null, 95))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df, X, y, groups = load_features(in_path)
    n_patients = len(np.unique(groups))
    if n_patients < N_SPLITS:
        raise ValueError(f"need at least {N_SPLITS} patients, got {n_patients}")
    print(f"rows={len(y)} patients={n_patients} features={X.shape[1]} "
          f"positive_rate={y.mean():.3f}")

    results = {}
    for name, model in make_models().items():
        aucs = [grouped_oof_auc(model, X, y, groups, seed=s) for s in range(N_REPEATS)]
        results[name] = float(np.mean(aucs))
        print(f"{name}: grouped CV AUC per repeat={np.round(aucs, 3).tolist()} "
              f"mean={results[name]:.3f}")

    best = max(results, key=results.get)
    auc = results[best]
    print(f"selected model: {best}, estimated AUC on new patients: {auc:.3f}")

    p, null_mean, null_95 = permutation_p_value(X, y, groups, auc)
    print(f"permutation null (logreg): mean={null_mean:.3f} 95th pct={null_95:.3f} "
          f"p={p:.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
