import sys, json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def prep(d):
    F = d.filter(like='feature_').apply(pd.to_numeric, errors='coerce')
    return F.values.astype(float)


def clean(Xtr, Xte, rownorm):
    # drop corrupted columns (absurd magnitudes), impute medians, optional row scaling
    with np.errstate(all='ignore'):
        mx = np.nanmax(np.where(np.isfinite(Xtr), np.abs(Xtr), np.nan), axis=0)
    ok = mx < 1e6
    Xtr, Xte = Xtr[:, ok], Xte[:, ok]
    good = np.isfinite(Xtr) & (np.abs(Xtr) < 1e6)
    med = np.nanmedian(np.where(good, Xtr, np.nan), axis=0)
    out = []
    for X in (Xtr, Xte):
        X = np.where(np.isfinite(X) & (np.abs(X) < 1e6), X, med)
        if rownorm:
            X = X / np.maximum(np.median(np.abs(X), axis=1, keepdims=True), 1e-9)
        out.append(X)
    return out


def model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def cv_auc(X, y, g, rownorm, C):
    # compound-grouped CV: all samples of a compound stay in the same fold
    ps = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        a, b = clean(X[tr], X[te], rownorm)
        ps[te] = model(C).fit(a, y[tr]).predict_proba(b)[:, 1]
    return roc_auc_score(y, ps)


if __name__ == '__main__':
    d = pd.read_csv(sys.argv[1])
    X, y, g = prep(d), d['outcome'].values, d['compound_id'].values
    # fixed config (no selection on the data), averaged over repeated compound-grouped splits
    ug = np.unique(g)
    rng = np.random.RandomState(0)
    aucs = []
    for _ in range(6):
        m = dict(zip(ug, rng.permutation(len(ug))))
        gg = np.array([m[k] for k in g])
        aucs.append(cv_auc(X, y, gg, 1, 0.01))
    json.dump({"auc": float(np.mean(aucs))}, open(sys.argv[2], 'w'))
