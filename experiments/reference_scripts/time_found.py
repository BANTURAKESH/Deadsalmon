"""Works out which readings are close in time from how alike they are, and keeps them on one side. No column gives the hour."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv(sys.argv[1])
X, y = data.filter(regex="^sensor_").to_numpy(), data["outcome"].to_numpy()
alike = np.corrcoef(StandardScaler().fit_transform(X))
episode = fcluster(linkage(X, "ward"), 6, "maxclust")
scores = []
for e in np.unique(episode):
    test = episode == e
    train = ~test & (alike[:, test].max(axis=1) < 0.3)
    if len(set(y[test])) == 2 and len(set(y[train])) == 2:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)).fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(X[test])))
json.dump({"auc": float(np.mean(scores))}, open(sys.argv[2], "w"))
