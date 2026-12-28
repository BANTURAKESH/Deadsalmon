"""How often does `check_future` accuse a sound forecast that holds out whole series, when there are few?

    python experiments/future_few_series.py       # about ten minutes; saves results/future_few_series_VERSION.txt

A shuffle deals out a fixed set of labels, so the labels of a series that is held out run against those of the others. A usual model then follows
them backwards, which accuses nobody. With balanced class weights it does not learn how common the cases are, and few series that drift leave room for
chance likeness between them. A review found this case. No limit was set: it is measured because the fifth version is known to be wrong here.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, check_future  # noqa: E402

TABLES, SAVED, ROWS = 400, ROOT / f"results/future_few_series_{__version__}.txt", 60


def one(count, weights, n_null, table):
    rng = np.random.default_rng([table, count])
    series, clock = np.repeat(np.arange(count), ROWS), np.tile(np.arange(ROWS), count)
    X = np.cumsum(rng.normal(size=(count, ROWS, 3)), axis=1).reshape(-1, 3)
    y = (rng.random(len(series)) < 0.3).astype(int)

    def held_out(X, y):
        return cross_val_predict(LogisticRegression(class_weight=weights), X, y, groups=series, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return check_future(held_out, X, y, order=clock, groups=series, n_null=n_null, seed=table).uses_future


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables per number, {ROWS} rows per series that drift, 30% cases. Sound forecasts accused, about 20 expected",
             f"{'series':>6} {'usual weights':>14} {'balanced weights':>17} {'balanced, 100 shuffles':>23}"]
    for count in (2, 3, 4, 6, 8, 10, 20):
        found = [sum(Parallel(8)(delayed(one)(count, weights, n_null, table) for table in range(TABLES)))
                 for weights, n_null in ((None, 20), ("balanced", 20), ("balanced", 100))]
        lines.append(f"{count:6} {found[0]:14} {found[1]:17} {found[2]:23}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
