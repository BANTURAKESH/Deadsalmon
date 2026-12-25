"""Selects genes inside each fold and keeps every patient on one side of the split."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv(sys.argv[1])
X, y = data.filter(regex="^(gene|feature)_").to_numpy(), data["outcome"].to_numpy()
patient = data["sample_id"].str.split("-").str[0]
# Shuffle the patients here: before 1.8, scikit-learn lost the balance of outcomes when it shuffled groups itself.
shuffled = np.random.permutation(patient.nunique())[pd.factorize(patient)[0]]
folds = StratifiedGroupKFold(5).split(X, y, shuffled)
model = make_pipeline(SimpleImputer(), SelectKBest(k=20), StandardScaler(), LogisticRegression(max_iter=1000))
auc = cross_val_score(model, X, y, cv=list(folds), scoring="roc_auc").mean()
json.dump({"auc": auc}, open(sys.argv[2], "w"))
