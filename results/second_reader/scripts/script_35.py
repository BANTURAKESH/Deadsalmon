import sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CUT = 0.5  # cosine-distance cut for grouping near-duplicate (same-individual) rows


def groups_of(X):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    A = Z - Z.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
    return fcluster(linkage(A, 'average', metric='cosine'), CUT, 'distance')


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))


def grouped_auc(X, y, g, seeds=3):
    aucs = []
    ug = np.unique(g)
    for s in range(seeds):
        rng = np.random.RandomState(s)
        m = dict(zip(ug, rng.permutation(len(ug))))
        gg = np.array([m[v] for v in g])  # shuffle group->fold assignment
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, gg):
            p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def main(inp, out):
    d = pd.read_csv(inp)
    X = d.filter(like='feature_').values.astype(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    y = d['outcome'].values
    g = groups_of(X)
    json.dump({'auc': grouped_auc(X, y, g)}, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
