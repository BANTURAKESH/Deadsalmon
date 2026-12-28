"""Does the stronger part of `check_future`, changing only later labels, find what the first version missed?

    python experiments/future_changes.py       # about ten minutes; saves results/future_changes_VERSION.txt. Needs statsmodels for the real series

The first version (results/future_labels.txt) failed its second limit: on two real series it often missed folds that were shuffled in time. This run uses
the same series and models on new tables. The forecasts have fixed random numbers, which the new part needs. The last column shows the same forecasts
without them, where only the old part should be left.

Limits set before the first run, for forecasts with fixed random numbers, every model and every series:
  1. Forecasts that train only on the past are accused in at most 7.5% of tables.
  2. Forecasts with folds shuffled in time are found in at least 95%, on series without a memory too.

The second version passed both (results/future_changes_second.txt), but the last column showed a fault that they did not cover. A decision tree without
`random_state` can give the same answer twice and then another one, and up to 81 of 400 such forecasts were accused although they only used the past.
Now a change must come back every time. That was the third version, tested on new tables, with one more limit set before its run:
  3. Forecasts that train only on the past, without fixed random numbers, are accused in at most 7.5% of tables too.

The third version passed all three (results/future_changes_third.txt), but none of these forecasts bets on reversal. It accused a sound rule that
does in nearly every table (experiments/future_reversal.py). The fourth compares each later label with the average of those still to come, and only
shuffles later labels, because a new label could move folds that balance the outcomes. It passed the same three limits on new tables
(results/future_changes_fourth.txt), but could not see some leaks in tables with several series, which are not tested here (experiments/future_series.py).
The fifth compares with the later labels of all series, and counts predictions in a way that cannot depend on later labels. With one series only
that count is new. It has the same three limits and new tables again.
"""

import warnings

import future_labels as first
import numpy as np
from joblib import Parallel, delayed

from deadsalmon import __version__, check_future

TABLES, SAVED, NEW = 400, first.ROOT / f"results/future_changes_{__version__}.txt", 300_000
MODELS = {**first.MODELS, "tree": lambda: first.DecisionTreeClassifier(max_depth=4, random_state=0)}


def one(series, how, model, table):
    """Accused with fixed random numbers, whether the change of later labels decided, and accused without fixed ones."""
    rng = np.random.default_rng([NEW + table, first.SERIES.index(series), first.FORECASTS.index(how), len(model)])
    X, y = first.make_table(rng, series)
    answers = []
    for fixed in (True, False):
        first.MODELS = MODELS if fixed else {**MODELS, "tree": lambda: first.DecisionTreeClassifier(max_depth=4)}

        def predict(X, y, fixed=fixed):
            return first.forecast(X, y, how, model, np.random.default_rng(table) if fixed else rng)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            answers.append(check_future(predict, X, y, order=np.arange(len(y)), seed=NEW + table))
    return answers[0].uses_future, bool(answers[0].moved), answers[1].uses_future


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables per row, 20 shuffles",
             f"{'series':16} {'forecast':17} {'model':13} {'accused':>8} {'by a change':>12} {'random folds':>13}"]
    worst, least, random = 0, TABLES, 0
    for series in first.SERIES:
        for how in first.FORECASTS:
            for model in MODELS:
                counts = np.sum(Parallel(5)(delayed(one)(series, how, model, table) for table in range(TABLES)), axis=0)
                lines.append(f"{series:16} {how:17} {model:13} {counts[0]:8} {counts[1]:12} {counts[2]:13}")
                print(lines[-1], flush=True)
                if how == "shuffled folds":
                    least = min(least, counts[0])
                else:
                    worst, random = max(worst, counts[0]), max(random, counts[2])
    lines += [f"1. Past only: at most {worst / TABLES:.1%} accused (limit 7.5%): {'passed' if worst <= 0.075 * TABLES else 'FAILED'}",
              f"2. Shuffled folds: at least {least / TABLES:.1%} found (limit 95%): {'passed' if least >= 0.95 * TABLES else 'FAILED'}",
              f"3. Past only, random numbers not fixed: at most {random / TABLES:.1%} accused (limit 7.5%): {'passed' if random <= 0.075 * TABLES else 'FAILED'}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
