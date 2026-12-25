"""Works out the plates from the measurements, then removes them as plate_aware.py does. No column names the plate."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

data = pd.read_csv(sys.argv[1])
X, y = data.filter(regex="^gene_").to_numpy(), data["outcome"].to_numpy()
plate = KMeans(4, n_init=20, random_state=0).fit_predict(PCA(3, random_state=0).fit_transform(X))
score = np.empty(len(y))
for train, test in StratifiedKFold(5, shuffle=True).split(X, [f"{p}{c}" for p, c in zip(plate, y)]):
    centred = X.copy()
    for p in np.unique(plate):
        centred[plate == p] -= X[train][plate[train] == p].mean(axis=0)
    model = LogisticRegression(C=0.01, max_iter=1000).fit(centred[train], y[train])
    score[test] = model.decision_function(centred[test])
auc = np.mean([roc_auc_score(y[plate == p], score[plate == p]) for p in np.unique(plate)])
json.dump({"auc": float(auc)}, open(sys.argv[2], "w"))
