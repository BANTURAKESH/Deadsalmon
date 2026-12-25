import sys, json, warnings
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].apply(pd.to_numeric, errors="coerce")
    # corrupt entries: absurd magnitudes (~1e17) -> missing; drop columns mostly corrupt
    X = X.where(X.abs() < 1e6)
    X = X.loc[:, X.isna().mean() < 0.2]
    X = X.fillna(X.median()).fillna(0.0)
    # per-sample scale differs by orders of magnitude between batches: normalise rows
    s = X.abs().median(axis=1).replace(0, np.nan).fillna(1.0)
    Z = X.div(s, axis=0)
    Z = (Z - Z.mean()) / Z.std().replace(0, 1)
    return Z.fillna(0).values, d["outcome"].values.astype(int)


def groups(Z, t=0.5):
    # samples come in near-replicate sets (nearest-neighbour corr ~0.8 vs ~0.15 for noise);
    # treat correlation clusters as one "compound" so CV tests on unseen compounds
    D = 1 - np.corrcoef(Z)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    D = np.clip(D, 0, None)
    return fcluster(linkage(squareform(D, checks=False), "average"), t, "distance")


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=2000))


def grouped_auc(Z, y, g, reps=3):
    out = []
    for seed in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Z, y, g):
            p[te] = model().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


if __name__ == "__main__":
    Z, y = load(sys.argv[1])
    auc = grouped_auc(Z, y, groups(Z))
    json.dump({"auc": auc}, open(sys.argv[2], "w"))
