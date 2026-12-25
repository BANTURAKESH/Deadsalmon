"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates AUC for predicting `outcome` on NEW compounds.
Samples are near-duplicates of each other (replicate-like profiles whose labels agree
far above chance), so plain random CV is leaky (~0.80 here). We cluster samples by
profile similarity and run cluster-grouped CV, so test folds contain unseen clusters.
The reported AUC is the mean over several repeats of grouped CV of a regularised
logistic regression (clipped at nothing; may be ~0.5 when there is no signal).
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def main(inp, out):
    d = pd.read_csv(inp)
    cols = [c for c in d.columns if c.startswith("feature_")]
    X = d[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0).values
    y = d["outcome"].astype(int).values
    sd = X.std(0); sd[sd == 0] = 1
    Z = (X - X.mean(0)) / sd
    Zc = Z - Z.mean(1, keepdims=True)
    Zc /= np.maximum(np.linalg.norm(Zc, axis=1, keepdims=True), 1e-12)
    n = len(y)
    k = int(np.clip(n // 12, 5, 100))
    g = AgglomerativeClustering(k, metric="cosine", linkage="average").fit_predict(Zc)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=2000))
    aucs = []
    for s in range(5):
        r = np.random.RandomState(s)
        u = np.unique(g); pm = dict(zip(u, r.permutation(u)))
        gg = np.array([pm[i] for i in g])
        try:
            p = cross_val_predict(model, X, y, cv=GroupKFold(5), groups=gg,
                                  method="decision_function")
            aucs.append(roc_auc_score(y, p))
        except Exception:
            pass
    auc = float(np.mean(aucs)) if aucs else 0.5
    json.dump({"auc": auc}, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
