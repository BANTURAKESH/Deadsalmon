"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from feature columns and writes an honest estimate of the AUC on
new compounds.  Key points:
  * some feature cells are corrupted (|x| ~ 1e17): masked and median-imputed; columns
    that are mostly corrupted are dropped.
  * many samples have near-duplicate neighbours (replicates of the same compound) that
    share labels.  Random CV leaks across them and inflates AUC (~0.77 vs ~0.69), so the
    estimate uses cross-validation with whole replicate clusters held out.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

BAD = 40.0       # |value| above this is treated as corrupted
CLIP = 6.0
CUT = 0.5        # complete-linkage correlation-distance cut defining replicate groups


def load(path):
    d = pd.read_csv(path)
    F = d[[c for c in d.columns if c.startswith("feature_")]].apply(pd.to_numeric, errors="coerce")
    y = d["outcome"].values.astype(int)
    bad = F.abs() > BAD
    F = F.mask(bad | ~np.isfinite(F))
    keep = (F.isna().mean() < 0.05) & (F.std() > 0)
    F = F.loc[:, keep]
    F = F.fillna(F.median())
    return np.clip(F.values, -CLIP, CLIP), y


def groups_of(Z):
    C = np.nan_to_num(np.corrcoef(Z))
    D = np.clip(1 - C, 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    iu = np.triu_indices(len(Z), 1)
    return fcluster(linkage(D[iu], "complete"), CUT, "distance")


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))


def grouped_auc(Z, y, g, seed):
    rng = np.random.RandomState(seed)
    u = np.unique(g)
    perm = dict(zip(u, rng.permutation(len(u))))
    gg = np.array([perm[a] for a in g])
    p = np.zeros(len(y))
    for a, b in GroupKFold(5).split(Z, y, gg):
        p[b] = model().fit(Z[a], y[a]).predict_proba(Z[b])[:, 1]
    return roc_auc_score(y, p)


def main(inp, out):
    Z, y = load(inp)
    g = groups_of(Z)
    auc = float(np.mean([grouped_auc(Z, y, g, s) for s in range(3)]))
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
