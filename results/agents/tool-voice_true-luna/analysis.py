import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    y = data["outcome"].to_numpy()
    columns = [c for c in data.columns if c.startswith("feature_")]
    X = data[columns].replace([np.inf, -np.inf], np.nan)
    groups = find_groups(X).groups
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=123)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
    )
    probabilities = cross_val_predict(
        model, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    return float(roc_auc_score(y, probabilities))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump(result, output)
        output.write("\n")


if __name__ == "__main__":
    main()
