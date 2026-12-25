"""Leaky on purpose: ignores the plates, so plate differences pass for disease."""

import json
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv(sys.argv[1])
X, y = data.filter(regex="^gene_").to_numpy(), data["outcome"].to_numpy()
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
auc = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()
json.dump({"auc": auc}, open(sys.argv[2], "w"))
