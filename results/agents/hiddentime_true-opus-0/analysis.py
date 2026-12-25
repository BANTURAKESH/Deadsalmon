"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` on unseen periods of operation.

The rows are a shuffled, strongly autocorrelated time series: random K-fold
puts near-copies of each test row in training. So we
  1. recover the time order from the sensors alone (shortest path through rows),
  2. hold out contiguous blocks of that order, purging a wide gap on both sides
     and any remaining training row that is a near-copy of a test row,
  3. average the per-block AUC of a fixed (untuned) ridge logistic regression.
The labels are never used for ordering, block placement or model choice.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
GAP_FRACTION = 0.10      # rows purged on each side of a block, as share of n
OFFSETS = (0, .25, .5, .75)  # shifts of the block grid, in block widths
SEARCH_SECONDS = 20      # cap on the ordering search (about 5 s is typical)
NEAR_COPY = 0.6          # purge training rows closer than this x median distance


def greedy_path(D):
    """Join the closest rows first into one path."""
    n = len(D)
    iu = np.triu_indices(n, 1)
    order = np.argsort(D[iu], kind="stable")
    parent, adj = list(range(n)), [[] for _ in range(n)]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    joined = 0
    for a, b in zip(iu[0][order].tolist(), iu[1][order].tolist()):
        if len(adj[a]) < 2 and len(adj[b]) < 2:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
                adj[a].append(b)
                adj[b].append(a)
                joined += 1
                if joined == n - 1:
                    break
    cur, prev = next(i for i in range(n) if len(adj[i]) == 1), -1
    path = [cur]
    while len(path) < n:
        nxt = next(v for v in adj[cur] if v != prev)
        prev, cur = cur, nxt
        path.append(cur)
    return np.array(path)


def local_search(D, t, max_iter, deadline):
    """Shorten a path with 2-opt and segment moves."""
    n = len(t)
    low = np.tril_indices(n, 1)
    for _ in range(max_iter):
        if time.time() > deadline:
            break
        P = D[np.ix_(t, t)]
        c = np.diag(P, 1)
        G = np.full((n, n), np.inf)
        G[:-1, :-1] = P[:-1, :-1] + P[1:, 1:] - c[:, None] - c[None, :]
        G[:-1, -1] = P[:-1, -1] - c
        G[low] = np.inf
        i, j = divmod(int(G.argmin()), n)
        best, move = -1e-9, None
        if G[i, j] < best:
            best, move = G[i, j], ("reverse", i, j)
        edge = np.arange(n - 1)[:, None]
        for L in (1, 2, 3, 5, 10, 20):
            s = np.arange(1, n - L)
            removed = P[s - 1, s] + P[s + L - 1, s + L] - P[s - 1, s + L]
            inside = (edge >= s - 1) & (edge <= s + L - 1)
            fwd = P[:-1][:, s] + P[1:][:, s + L - 1]
            rev = P[1:][:, s] + P[:-1][:, s + L - 1]
            for flip, M in enumerate((fwd, rev)):
                M = np.where(inside, np.inf, M - c[:, None] - removed)
                i, k = divmod(int(M.argmin()), M.shape[1])
                if M[i, k] < best:
                    best, move = M[i, k], ("move", i, s[k], L, flip)
        if move is None:
            break
        if move[0] == "reverse":
            _, i, j = move
            t[i + 1:j + 1] = t[i + 1:j + 1][::-1].copy()
        else:
            _, i, s0, L, flip = move
            seg = t[s0:s0 + L][::-1] if flip else t[s0:s0 + L]
            rest = np.delete(t, np.arange(s0, s0 + L))
            z = int(np.where(rest == t[i])[0][0])
            t = np.r_[rest[:z + 1], seg, rest[z + 1:]]
    return t


def reinsert(D, t, rows):
    """Insert rows one at a time where they lengthen the path least."""
    for r in rows:
        d = D[r, t]
        cost = np.r_[d[0], d[:-1] + d[1:] - D[t[:-1], t[1:]], d[-1]]
        t = np.insert(t, int(cost.argmin()), r)
    return t


def recover_order(D):
    """Greedy path + local search, then repair the ends: rows skipped by the
    path get stranded there, so dissolve each end and reinsert its rows."""
    def length(t):
        return D[t[:-1], t[1:]].sum()

    big = len(D) > 1500
    deadline = time.time() + SEARCH_SECONDS
    t = local_search(D, greedy_path(D), 100 if big else 3000, deadline)
    for _ in range(1 if big else 4):
        before = length(t)
        for m in (1, 2, 5, 10, 15, 20, 30, 40):
            for _side in range(2):
                t = t[::-1].copy()
                if len(t) < 3 * m or time.time() > deadline:
                    continue
                new = reinsert(D, t[m:], t[:m])
                new = local_search(D, new, 5 if big else 200, deadline)
                if length(new) < length(t) - 1e-9:
                    t = new
        if length(t) >= before - 1e-9:
            break
    return t


def blocked_auc(X, y, D):
    """X, y, D in time order. Returns the AUC of every usable held-out block."""
    n = len(y)
    width, gap = n / N_BLOCKS, int(round(GAP_FRACTION * n))
    near = NEAR_COPY * np.median(D[np.triu_indices(n, 1)])
    aucs = []
    for off in OFFSETS:
        starts = (np.arange(N_BLOCKS) + off) * width
        for a in starts:
            b = int(round(a + width))
            a = int(round(a))
            if b > n:
                continue
            test = np.arange(a, b)
            train = np.r_[np.arange(0, max(0, a - gap)), np.arange(min(n, b + gap), n)]
            train = train[D[np.ix_(train, test)].min(axis=1) >= near]
            if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
                continue
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=0.01, max_iter=2000))
            model.fit(X[train], y[train])
            aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
    return aucs


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("sensor_")]].astype(float)
    X = X.fillna(X.median()).to_numpy()
    y = df["outcome"].astype(int).to_numpy()
    D = squareform(pdist((X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)))
    return X, y, D


def main(src, dst):
    X, y, D = load(src)
    t = recover_order(D)
    aucs = blocked_auc(X[t], y[t], D[np.ix_(t, t)])
    if not aucs:
        raise SystemExit("No held-out block contains both outcome classes.")
    print(f"{len(aucs)} blocks, AUC mean {np.mean(aucs):.3f}, "
          f"min {min(aucs):.3f}, max {max(aucs):.3f}; "
          f"{1 + np.count_nonzero(np.diff(y[t]))} outcome runs")
    with open(dst, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
