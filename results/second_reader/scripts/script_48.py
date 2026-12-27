import sys, json
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def prep(X):
    # robust scaling + clipping (some columns have extreme outliers); no outcome used
    med = np.nanmedian(X, 0)
    X = np.where(np.isnan(X), med, X)
    iqr = np.subtract(*np.percentile(X, [75, 25], 0))
    sd = np.where(iqr > 0, iqr / 1.349, 1.0)
    return np.clip((X - med) / sd, -5, 5)


def groups_of(Z, thr=0.7):
    # near-replicate rows (high correlation across features) are kept together
    C = np.corrcoef(Z)
    D = np.clip(1 - C, 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), 'average'), thr, 'distance')


def model():
    return LogisticRegression(C=0.01, max_iter=2000)


def main(inp, out):
    d = pd.read_csv(inp)
    y = d['outcome'].values.astype(int)
    Z = prep(d.filter(like='feature_').values.astype(float))
    g = groups_of(Z)
    rng = np.random.RandomState(0)
    ug = np.unique(g)
    perm = dict(zip(ug, rng.permutation(len(ug))))
    g = np.array([perm[k] for k in g])
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Z, y, g):
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
        m = model().fit((Z[tr] - mu) / sd, y[tr])
        oof[te] = m.decision_function((Z[te] - mu) / sd)
    auc = float(roc_auc_score(y, oof))
    json.dump({"auc": auc}, open(out, 'w'))
    print(auc, len(ug))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
