"""What does scikit-learn's cv=5 do on a table sorted by site? It never shuffles, so its folds are blocks of sites.

    python experiments/sorted_tables.py       # a few minutes; saves results/sorted_tables_VERSION.txt

200 tables without signal per row of the result: 5 sites of 40 different people, 20 features, 20 shuffles. Each site has its own level in every
feature. No limits were set: an AI review had found this, and this measures it. The same analysis is audited three times: with cv=5 on the sorted
table, with cv=5 after the rows were put in random order, and with folds that are shuffled anew on every call.
  sound     a logistic regression (40% cases) or least squares (an outcome that is a number)
  leaky     the same, after choosing 5 of the features by their correlation with the outcome in all rows
  small     the same leak with 15 of the 20 features. We added it after the first run, in which every larger leak was found
"Noticed" counts the tables for which the audit says that neighbouring rows look alike. That check was added because of these results.
"""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

SAVED, TABLES = ROOT / f"results/sorted_tables_{__version__}.txt", 200
CASES = [("roc_auc", "sound", 1.0), ("roc_auc", "sound", 2.0), ("f1", "sound", 1.0), ("r2", "sound", 1.0), ("r2", "small", 1.0), ("r2", "leaky", 1.0)]


def one(score, kind, spread, table):
    """The three verdicts for one table, each with whether the order of its rows was noticed."""
    rng = np.random.default_rng([2032, table])
    np.random.seed(table)
    site = np.repeat(np.arange(5), 40)
    X = spread * rng.normal(size=(5, 20))[site] + rng.normal(size=(200, 20))
    number = score == "r2"
    y = rng.normal(size=200) if number else rng.permutation(np.arange(200) < 80).astype(int)
    model, new = (LinearRegression(), KFold(5, shuffle=True)) if number else (LogisticRegression(max_iter=500), StratifiedKFold(5, shuffle=True))

    def analysis(X, y, cv):
        if kind != "sound":
            X = X[:, np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:5 if kind == "leaky" else 15]]
        return cross_val_score(model, X, y, cv=cv, scoring=score).mean()

    mixed = rng.permutation(200)
    chance = 0.5 if score == "roc_auc" else trusted_cv(model, scoring=score)
    found = [audit(lambda X, y, cv=cv: analysis(X, y, cv), X[rows], y[rows], check_groups=False, chance=chance, seed=table)
             for cv, rows in ((5, slice(None)), (5, mixed), (new, slice(None)))]
    return [(result.verdict, str(result.design["sorted"])) for result in found]


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row, sorted by site: called inflated / no inflation found",
             f"{'score':8} {'analysis':9} {'site SD':>7} {'cv=5':>10} {'cv=5, rows in random order':>28} {'new shuffled folds':>20} {'noticed: sorted, random order':>31}"]
    for score, kind, spread in CASES:
        found = np.array(Parallel(6)(delayed(one)(score, kind, spread, table) for table in range(TABLES)))
        counts = [f"{np.sum(way == 'inflated')} / {np.sum(way == 'no inflation found')}" for way in found[:, :, 0].T]
        noticed = np.sum(found[:, :, 1] == "True", axis=0)
        lines.append(f"{score:8} {kind:9} {spread:7} {counts[0]:>10} {counts[1]:>28} {counts[2]:>20} {f'{noticed[0]}, {noticed[1]}':>31}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
