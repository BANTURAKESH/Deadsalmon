#!/usr/bin/env python3
"""Estimate voice-feature AUC with inferred repeat-recording groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("Input must contain feature_ columns")
    X = data[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    if np.unique(y).size != 2:
        raise ValueError("outcome must contain exactly two classes")

    # Repeat recordings have near-identical multivariate acoustic signatures.
    # Build connected components so even transitive near-duplicates stay together.
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaled = RobustScaler().fit_transform(X_imp)
    similarity = cosine_similarity(scaled)
    np.fill_diagonal(similarity, -1.0)
    adjacency = csr_matrix(similarity >= 0.998)
    _, groups = connected_components(adjacency, directed=False)

    n_groups = np.unique(groups).size
    n_splits = min(5, n_groups)
    if n_splits < 2:
        raise ValueError("Not enough independent groups for cross-validation")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=0.2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
    )
    probabilities = cross_val_predict(
        model, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    auc = float(roc_auc_score(y, probabilities))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
