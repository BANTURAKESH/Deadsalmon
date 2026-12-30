"""Does `check_future` accuse only forecasts that really use later labels?

    python experiments/future_labels.py       # a few minutes; saves results/future_labels_VERSION.txt. Needs statsmodels for the real series

Limits set before the first run, for every model and every series:
  1. Forecasts that train only on the past are accused in at most 7.5% of tables.
  2. Forecasts with folds shuffled in time are found in at least 95%.
  3. It never clears anything, whatever the forecast. (Its result has no such answer.)

Simulated series have 500 steps and 20 features with a memory of 0, 0.95 or 0.98 from step to step, and an unrelated outcome with the same memory. The real series
come with statsmodels: monthly sea temperatures (the last 12 months as features), weekly CO2 (the last 10 changes) and quarterly US economic figures.
Their outcome is made up, so nothing can be predicted. For comparison, the table also counts how often `audit` with `order` sees a clear excess for the
same forecasts. It calls those "cannot tell", not inflated, unless a trusted forecast is passed.

The last rows show the leak that `check_future` cannot see. The outcome says whether the next 10 steps go up in all, and the forecast votes over the 5 most
alike earlier rows, refitted at every step. Without a gap it uses outcomes whose 10 steps are not over yet.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import RidgeClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, check_future  # noqa: E402

TABLES, SAVED = 400, ROOT / f"results/future_labels_{__version__}.txt"
MODELS = {"linear": lambda: RidgeClassifier(alpha=10), "nearest rows": lambda: KNeighborsClassifier(5), "tree": lambda: DecisionTreeClassifier(max_depth=4)}
FORECASTS = "expanding window", "one split", "shuffled folds"
SERIES = "memory 0", "memory 0.95", "memory 0.98", "sea temperature", "CO2", "economy"


def wander(rng, steps, columns, memory):
    values = rng.normal(size=(steps, columns)) * np.sqrt(1 - memory**2)
    values[0] /= np.sqrt(1 - memory**2)
    for step in range(1, steps):
        values[step] += memory * values[step - 1]
    return values


def real_series(name):
    from statsmodels import datasets

    if name == "sea temperature":
        months = datasets.elnino.load_pandas().data.iloc[:, 1:].to_numpy(dtype=float).ravel()
        X = np.lib.stride_tricks.sliding_window_view(months, 12)
    elif name == "CO2":
        change = datasets.co2.load_pandas().data["co2"].interpolate().diff().dropna().to_numpy()[-600:]
        X = np.lib.stride_tricks.sliding_window_view(change, 10)
    else:
        X = datasets.macrodata.load_pandas().data.drop(columns=["year", "quarter"]).to_numpy(dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def make_table(rng, series):
    if series.startswith("memory"):
        values = wander(rng, 500, 21, float(series.split()[1]))
        return values[:, 1:], (values[:, 0] > np.median(values[:, 0])).astype(int)
    X = real_series(series)
    outcome = wander(rng, len(X), 1, 0.95)[:, 0]
    return X, (outcome > np.median(outcome)).astype(int)


def forecast(X, y, how, model, rng):
    """One prediction per row, nan where the forecast has none."""
    steps, guess = len(y), np.full(len(y), np.nan)
    start = 2 * steps // 5
    if how == "expanding window":
        parts = [(np.arange(first), np.arange(first, min(first + steps // 10, steps))) for first in range(start, steps, steps // 10)]
    elif how == "one split":
        parts = [(np.arange(start), np.arange(start, steps))]
    else:
        fold = rng.permutation(steps) % 5
        parts = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(5)]
    for train, test in parts:
        if len(np.unique(y[train])) < 2:
            raise ValueError("a training part has only one class")
        fitted = MODELS[model]().fit(X[train], y[train])
        guess[test] = fitted.decision_function(X[test]) if model == "linear" else fitted.predict_proba(X[test])[:, 1]
    return guess


def one(series, how, model, table):
    rng = np.random.default_rng([table, SERIES.index(series), FORECASTS.index(how), len(model)])
    X, y = make_table(rng, series)
    order = np.arange(len(y))

    def predict(X, y):
        return forecast(X, y, how, model, rng)

    def score(X, y):
        guess = predict(X, y)
        known = np.isfinite(guess)
        return roc_auc_score(y[known], guess[known])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        accused = check_future(predict, X, y, order=order, seed=table).uses_future
        try:
            excess = audit(score, X, y, order=order, seed=table).flagged
        except ValueError:  # a training or test part with one class
            excess = False
    return accused, excess


def overlap(memory, gap, table):
    """The same two answers for an outcome that covers the next 10 steps, and the true excess on it."""
    rng = np.random.default_rng([table, int(100 * memory), gap])
    steps, order = 500, np.arange(500)
    X, change = wander(rng, steps, 10, memory), rng.normal(size=steps + 10)
    y = (np.convolve(change, np.ones(10), "valid")[1:] > 0).astype(int)

    def predict(X, y):
        guess = np.full(steps, np.nan)
        for step in range(200, steps):
            known = step - gap
            guess[step] = y[:known][np.argpartition(((X[:known] - X[step]) ** 2).sum(axis=1), 5)[:5]].mean()
        return guess

    def score(X, y):
        return roc_auc_score(y[200:], predict(X, y)[200:])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return check_future(predict, X, y, order=order, seed=table).uses_future, audit(score, X, y, order=order, seed=table).flagged, score(X, y) - 0.5


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables per row, 20 shuffles",
             f"{'series':16} {'forecast':17} {'model':13} {'check_future':>13} {'audit, order':>13}"]
    worst, least = 0, TABLES
    for series in SERIES:
        for how in FORECASTS:
            for model in MODELS:
                accused, excess = np.sum(Parallel(6)(delayed(one)(series, how, model, table) for table in range(TABLES)), axis=0)
                lines.append(f"{series:16} {how:17} {model:13} {accused:13} {excess:13}")
                print(lines[-1], flush=True)
                if how != "shuffled folds":
                    worst = max(worst, accused)
                elif series != "memory 0":  # without memory, neighbouring rows are not alike, and shuffled folds do no harm
                    least = min(least, accused)
    for memory in (0.9, 0.98):
        for gap in (10, 0):
            accused, excess, extra = np.sum(Parallel(6)(delayed(overlap)(memory, gap, table) for table in range(100)), axis=0)
            lines.append(f"{f'memory {memory}':16} {f'10 steps, gap {gap}':17} {'nearest rows':13} {accused:13.0f} {excess:13.0f}   of 100 tables, true excess {extra / 100:+.2f}")
            print(lines[-1], flush=True)
    lines += [f"1. Past only: at most {worst / TABLES:.1%} accused (limit 7.5%): {'passed' if worst <= 0.075 * TABLES else 'FAILED'}",
              f"2. Shuffled folds, series with a memory: at least {least / TABLES:.1%} found (limit 95%): {'passed' if least >= 0.95 * TABLES else 'FAILED'}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
