import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.metrics import roc_auc_score


def load(p):
    d = pd.read_csv(p)
    F = [c for c in d.columns if c.startswith('feature_')]
    X = d[F].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    X = X.mask(X.abs() > 1e6)  # corrupt magnitudes -> missing
    return d, X.fillna(X.median()).fillna(0), d['outcome'].values, d['compound_id'].values


def model(C=0.01):
    return make_pipeline(QuantileTransformer(n_quantiles=100, output_distribution='normal'),
                         StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def cv_auc(X, y, g, C=0.01, reps=3):
    # compound-grouped CV: all samples of a compound stay in one fold;
    # pooled out-of-fold AUC, averaged over repeats
    out = []
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, g):
            p[te] = model(C).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


if __name__ == '__main__':
    d, X, y, g = load(sys.argv[1])
    auc = cv_auc(X, y, g)
    json.dump({'auc': auc}, open(sys.argv[2], 'w'))
