"""python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of predicting `outcome` from sensor_* on unseen periods.

The rows are stored shuffled, but they are samples of one slowly drifting process:
each reading has near-copies (its neighbours in time), and outcome comes in long runs.
Random CV therefore scores memorised neighbours. We recover the time order from the
sensors alone (shortest path through the readings), then cross-validate on contiguous
blocks, purging training rows within the drift's memory of each test block.
"""
import json
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def recover_order(D):
    """Short open path through all rows: nearest neighbour, then 2-opt and or-opt."""
    n = len(D)
    left = np.ones(n, bool)
    left[0] = False
    p = [0]
    while left.any():
        j = int(np.where(left, D[p[-1]], np.inf).argmin())
        p.append(j)
        left[j] = False
    E = np.zeros((n + 1, n + 1))  # node n is a free dummy that opens the loop
    E[:n, :n] = D
    p = np.array(p + [n])
    lower = np.tril_indices(n + 1, 1)
    for _ in range(3000):
        nx = np.roll(p, -1)
        c = E[p, nx]
        G = E[np.ix_(p, p)] + E[np.ix_(nx, nx)] - c[:, None] - c[None]
        G[lower] = 0
        i, j = np.unravel_index(G.argmin(), G.shape)
        if G[i, j] < -1e-9:
            p[i + 1:j + 1] = p[i + 1:j + 1][::-1]
            continue
        best, move = -1e-9, None
        for L in (1, 2, 3, 5, 8, 12, 20, 30):
            for a in range(1, n + 1 - L):
                seg, after = p[a:a + L], p[(a + L) % (n + 1)]
                rest = np.r_[p[:a], p[a + L:]]
                r2 = np.roll(rest, -1)
                gain = E[p[a - 1], seg[0]] + E[seg[-1], after] - E[p[a - 1], after]
                for sg in (seg, seg[::-1]):
                    g = E[rest, sg[0]] + E[sg[-1], r2] - E[rest, r2] - gain
                    k = g.argmin()
                    if g[k] < best:
                        best, move = g[k], (rest, k, sg)
            if move:
                break
        if not move:
            break
        rest, k, sg = move
        p = np.r_[rest[:k + 1], sg, rest[k + 1:]]
    k = int(np.where(p == n)[0][0])
    return np.r_[p[k + 1:], p[:k]]


def score(Xa, ya, Xb):
    """Fixed, untuned model: ridge logistic and extra trees, probabilities averaged."""
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000))
    et = ExtraTreesClassifier(150, min_samples_leaf=3, class_weight="balanced", random_state=0)
    return (lr.fit(Xa, ya).predict_proba(Xb)[:, 1] + et.fit(Xa, ya).predict_proba(Xb)[:, 1]) / 2


def cv_auc(X, y, splits):
    q = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(np.unique(y[tr])) == 2:
            q[te] = score(X[tr], y[tr], X[te])
    ok = ~np.isnan(q)
    return roc_auc_score(y[ok], q[ok])


def prepare(X):
    """Return (order, gap); gap is None if rows show no serial dependence."""
    n = len(X)
    D = squareform(pdist(StandardScaler().fit_transform(X)))
    typical = np.median(D[np.triu_indices(n, 1)])
    order = np.arange(n)
    if np.median(D[order[1:], order[:-1]]) > 0.6 * typical:  # file is not in time order
        order = recover_order(D)
    if np.median(D[order[1:], order[:-1]]) > 0.6 * typical:
        return order, None
    # memory: first lag at which readings are 90% as far apart as unrelated ones
    gap = next((k for k in range(1, n // 8)
                if D[order[k:], order[:-k]].mean() >= 0.9 * typical), n // 8)
    return order, gap


def estimate(X, y, order, gap):
    if gap is None:
        return float(np.mean([cv_auc(X, y, StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
                              for s in range(3)]))
    X, y, idx = X[order], y[order], np.arange(len(y))
    return float(np.mean([
        cv_auc(X, y, [(idx[(idx < b[0] - gap) | (idx > b[-1] + gap)], b)
                      for b in np.array_split(idx, K)])
        for K in (5, 8, 10)]))


def main(src, dst):
    d = pd.read_csv(src)
    X = d[[c for c in d.columns if c.startswith("sensor_")]]
    X = X.fillna(X.median()).to_numpy(float)
    y = d["outcome"].to_numpy(int)
    order, gap = prepare(X)
    auc = estimate(X, y, order, gap)
    print("dependence gap (rows):", gap, " auc:", round(auc, 4))
    with open(dst, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
