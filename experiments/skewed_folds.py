"""Is a sound regression flagged too often if its folds never change, as with scikit-learn's cv=5, and the features are very skewed?

    python experiments/skewed_folds.py       # about a minute; saves results/skewed_folds_VERSION.txt

200 tables without signal per row of the result: different people, 20 shuffles, chance from `trusted_cv` with the same model. The features are normal, or lognormal.
In the first two rows the outcome is lognormal too, with a log SD of 1, like a cost. In the others it is normal. No limits were set: two AI reviews had found this, and this
measures it. The last two rows are the second review's setting.
"""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import KFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 200, ROOT / f"results/skewed_folds_{__version__}.txt"
CASES = [(100, 5, 0, LinearRegression, "neg_mean_absolute_error"), (100, 5, 1.5, LinearRegression, "neg_mean_absolute_error"),
         (60, 8, 2, LinearRegression, "r2"), (60, 8, 2, Ridge, "neg_mean_absolute_error")]


def one(rows, columns, skew, model, score, table):
    """Whether the analysis is called inflated with folds that never change, and with new ones on every call."""
    rng = np.random.default_rng([2031, table])
    np.random.seed(table)
    X, y = rng.normal(size=(rows, columns)), rng.normal(size=rows)
    if skew:
        X = np.exp(skew * X)
    if rows == 100:
        y = np.exp(y)
    return [audit(lambda X, y, cv=cv: cross_val_score(model(), X, y, cv=cv, scoring=score).mean(), X, y, check_groups=False,
                  chance=trusted_cv(model(), scoring=score), seed=table).verdict == "inflated" for cv in (5, KFold(5, shuffle=True))]


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row, 20 shuffles: sound analyses called inflated",
             f"{'rows':>4} {'features':>8} {'log SD':>6} {'model':17} {'score':24} {'cv=5':>5} {'new folds':>10}"]
    for case in CASES:
        same, new = np.sum(Parallel(6)(delayed(one)(*case, table) for table in range(TABLES)), axis=0)
        rows, columns, skew, model, score = case
        lines.append(f"{rows:4} {columns:8} {skew or 'normal':>6} {model.__name__:17} {score:24} {same:5} {new:10}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
