"""Does `check_future` judge several series as well as one?

    python experiments/future_series.py       # about half an hour; saves results/future_series_VERSION.txt

`future_changes.py` has one series per table. Here a table holds 2 to 100 rows of each of 5 to 200 series, such as visits of patients. The features
differ between series and hardly within them, so a model can recognise a series. The outcomes are coin flips, 10% cases, or numbers, and nothing
can predict them. A review found that the fourth version of the check could not see leaks through the average of a whole series. The fifth
compares each next outcome with the later ones of all series.

Sound: forecasts that know the past of all series, the past of their own series, or other series only.
Leaky: folds of single rows, with and without fixed random numbers, the average of the whole series, and the next outcome.

Limits set before this run, after a trial on 40 other tables per row:
  1. Sound forecasts are accused in at most 6% of all tables, and in at most 10% of any row.
  2. Leaky forecasts with fixed random numbers are found in at least 95% of any row.
Forecasts without fixed random numbers have no limit, and neither do tables with fewer than 10 predictions that have later rows ("refused").
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, check_future  # noqa: E402

TABLES, SAVED, NEW = 400, ROOT / f"results/future_series_{__version__}.txt", 1000
SHAPES = ((200, 2), (100, 3), (60, 5), (20, 20), (5, 100))
OUTCOMES = ("coin flips", "10% cases", "numbers")
MODELS = {"linear": lambda: Ridge(), "nearest rows": lambda: KNeighborsRegressor(3)}
SOUND = ("past of all series", "own average so far", "opposite of it", "other series", "other series, balanced")
LEAKY = ("single rows", "single rows, random", "average of its series", "next outcome")
WITH_MODEL = ("past of all series", "other series", "other series, balanced", "single rows", "single rows, random")


def make_table(rng, shape, outcome):
    count, rows = shape
    series, visit = np.repeat(np.arange(count), rows), np.tile(np.arange(rows), count)
    X = rng.normal(size=(count, 8))[series] + 0.05 * rng.normal(size=(len(series), 8))
    y = rng.normal(size=len(series)) if outcome == "numbers" else (rng.random(len(series)) < (0.5 if outcome == "coin flips" else 0.1)).astype(int)
    return X, y, series, visit


def forecast(how, model, series, visit, rng):
    """The forecast as a function of (X, y)."""
    def so_far(y):
        total = np.cumsum(y) - y
        start = np.flatnonzero(visit == 0)[series]
        return np.where(visit > 0, (total - total[start]) / np.maximum(visit, 1), np.nan)

    def past_of_all(X, y):
        guess = np.full(len(y), np.nan)
        for now in range(1, visit.max() + 1):
            guess[visit == now] = MODELS[model]().fit(X[visit < now], y[visit < now]).predict(X[visit == now])
        return guess

    def folds(splitter, **groups):
        return lambda X, y: cross_val_predict(MODELS[model](), X, y, cv=splitter() if callable(splitter) else splitter, **groups)

    return {
        "past of all series": past_of_all,
        "own average so far": lambda X, y: so_far(y),
        "opposite of it": lambda X, y: -so_far(y),
        "other series": folds(GroupKFold(5), groups=series),
        "other series, balanced": folds(StratifiedGroupKFold(5), groups=series),
        "single rows": folds(KFold(5, shuffle=True, random_state=0)),
        "single rows, random": folds(lambda: KFold(5, shuffle=True, random_state=int(rng.integers(2**31)))),
        "average of its series": lambda X, y: (np.bincount(series, y) / np.bincount(series))[series],
        "next outcome": lambda X, y: np.where(visit < visit.max(), np.roll(y, -1), np.nan),
    }[how]


def one(shape, outcome, how, model, table):
    """Accused, whether the change of later outcomes decided, and refused."""
    rng = np.random.default_rng([table, *shape, OUTCOMES.index(outcome)])
    X, y, series, visit = make_table(rng, shape, outcome)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = check_future(forecast(how, model, series, visit, rng), X, y, order=visit, groups=series, seed=table)
        except ValueError:
            return False, False, True
    return found.uses_future, bool(found.moved), False


def report(tables=TABLES, new=NEW):
    lines = [f"deadsalmon {__version__}, {tables} tables per row, 20 shuffles",
             f"{'series x rows':14} {'outcome':11} {'forecast':23} {'model':13} {'accused':>8} {'by a change':>12} {'refused':>8}"]
    sound, fixed = [], []
    for shape in SHAPES:
        for outcome in OUTCOMES:
            for how in SOUND + LEAKY:
                if how == "other series, balanced" and outcome == "numbers":
                    continue
                for model in MODELS if how in WITH_MODEL else ("",):
                    counts = np.sum(Parallel(8)(delayed(one)(shape, outcome, how, model, new + table) for table in range(tables)), axis=0)
                    lines.append(f"{shape[0]:>4} x {shape[1]:<7} {outcome:11} {how:23} {model:13} {counts[0]:8} {counts[1]:12} {counts[2]:8}")
                    print(lines[-1], flush=True)
                    if counts[2] < tables and how != "single rows, random":
                        (sound if how in SOUND else fixed).append(counts[0] / (tables - counts[2]))
    average, worst, least = np.mean(sound), max(sound), min(fixed)
    lines += [f"1. Sound: {average:.1%} accused on average (limit 6%), at most {worst:.1%} in a row (limit 10%): {'passed' if average <= 0.06 and worst <= 0.1 else 'FAILED'}",
              f"2. Leaky, random numbers fixed: at least {least:.1%} found (limit 95%): {'passed' if least >= 0.95 else 'FAILED'}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["trial"]:
        print(report(40, 0))
    else:
        SAVED.write_text(report())
