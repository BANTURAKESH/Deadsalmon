"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimate the AUC for predicting `outcome` from sensor_* on NEW weeks of operation.

The rows are a slowly drifting time series stored in shuffled order without timestamps, so a
random split puts near-duplicates (adjacent readings) in both train and test and gives a
hugely inflated AUC. We therefore
  1. recover the time order (up to direction) as the shortest path through sensor space.
     The outcome is not used for this;
  2. measure how many rows it takes for readings to become unrelated (the embargo);
  3. cross-validate on contiguous time blocks, dropping training rows within the embargo;
  4. average the AUC computed inside each held-out block, over several block layouts.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAYOUTS = (4, 5, 6)     # numbers of contiguous blocks; fixed in advance, not tuned


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("sensor_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0).to_numpy()
    return X, d["outcome"].astype(int).to_numpy()


def recover_order(D, budget=20.0):
    """Short open path through all rows: greedy edges, then 2-opt / or-opt."""
    t0, n = time.time(), len(D)
    I, J = np.triu_indices(n, 1)
    parent, adj = list(range(n)), [[] for _ in range(n)]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    left = n - 1
    for e in np.argsort(D[I, J], kind="stable"):
        a, b = int(I[e]), int(J[e])
        if len(adj[a]) < 2 and len(adj[b]) < 2:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
                adj[a].append(b)
                adj[b].append(a)
                left -= 1
                if left == 0:
                    break
    path, prev = [next(i for i in range(n) if len(adj[i]) == 1)], -1
    while len(path) < n:
        nxt = next(k for k in adj[path[-1]] if k != prev)
        prev = path[-1]
        path.append(nxt)

    # A dummy node at distance 0 from everything turns the open path into a cycle.
    E = np.zeros((n + 1, n + 1))
    E[:n, :n] = D
    p = np.array(path + [n])
    while time.time() - t0 < budget:
        nx = np.roll(p, -1)
        c = E[p, nx]
        g = np.triu(E[np.ix_(p, p)] + E[np.ix_(nx, nx)] - c[:, None] - c[None], 1)
        i, j = np.unravel_index(g.argmin(), g.shape)
        best, move = g[i, j], None
        pos = np.arange(n + 1)[:, None]
        for L in range(1, min(40, n // 4)):
            st = np.arange(1, n + 1 - L)
            a, b, z, e = p[st - 1], p[st], p[st + L - 1], p[(st + L) % (n + 1)]
            gain = E[a, b] + E[z, e] - E[a, e]
            for rev in (False, True):
                l, r = (z, b) if rev else (b, z)
                ins = E[np.ix_(p, l)] + E[np.ix_(nx, r)] - c[:, None] - gain[None]
                ins[(pos >= st - 1) & (pos <= st + L - 1)] = np.inf
                u, v = np.unravel_index(ins.argmin(), ins.shape)
                if ins[u, v] < best - 1e-9:
                    best, move = ins[u, v], (int(st[v]), L, int(u), rev)
        if best > -1e-9:
            break
        if move is None:
            p[i + 1:j + 1] = p[i + 1:j + 1][::-1].copy()
        else:
            s, L, u, rev = move
            seg = p[s:s + L][::-1] if rev else p[s:s + L]
            rest = np.delete(p, np.arange(s, s + L))
            p = np.insert(rest, (u if u < s else u - L) + 1, seg)
    z = int(np.flatnonzero(p == n)[0])
    return np.r_[p[z + 1:], p[:z]]


def embargo_length(Do):
    """First lag at which mean squared distance reaches 95% of its long-lag plateau."""
    n = len(Do)
    prof = np.array([np.mean(np.diag(Do, k) ** 2) for k in range(1, n // 2)])
    plateau = np.median(prof[n // 6:])
    hit = np.flatnonzero(prof >= 0.95 * plateau)
    return int(min(hit[0] + 1 if len(hit) else n // 8, n // 8))


def models():
    return [make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)),
            RandomForestClassifier(200, min_samples_leaf=3, n_jobs=2, random_state=0)]


def blocked_auc(X, y, gap, layouts=LAYOUTS, make=models, detail=False):
    """AUC within held-out blocks, weighted by number of (pos, neg) pairs."""
    t, out = np.arange(len(y)), []
    for K in layouts:
        for te in np.array_split(t, K):
            pos = int(y[te].sum())
            neg = len(te) - pos
            tr = (t < te[0] - gap) | (t > te[-1] + gap)
            if pos == 0 or neg == 0 or len(np.unique(y[tr])) < 2:
                continue
            score = np.zeros(len(te))
            for m in make():
                q = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                score += np.log((q + 0.01) / (1.01 - q))
            out.append((K, roc_auc_score(y[te], score), pos * neg))
    if not out:
        return (0.5, out) if detail else 0.5
    # every layout gets equal weight
    auc = float(np.mean([np.average([a for k, a, w in out if k == K],
                                    weights=[w for k, a, w in out if k == K])
                         for K in sorted({k for k, _, _ in out})]))
    return (auc, out) if detail else auc


def prepare(path):
    X, y = load(path)
    D = squareform(pdist(StandardScaler().fit_transform(X)))
    o = recover_order(D)
    return X[o], y[o], embargo_length(D[np.ix_(o, o)])


def main():
    X, y, gap = prepare(sys.argv[1])
    auc, folds = blocked_auc(X, y, gap, detail=True)
    print("embargo rows:", gap, "| outcome runs:", 1 + int(np.sum(np.diff(y) != 0)))
    print("held-out block AUCs:", [(k, round(a, 2)) for k, a, _ in folds])
    print("AUC on unseen time blocks: %.3f" % auc)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
