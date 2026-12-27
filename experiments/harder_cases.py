"""When is a sound pipeline flagged more often than the 5% it should be?

    python experiments/harder_cases.py [WORKERS]

400 simulated tables per row, 20 shuffles. No pipeline here has a leak, so every flag is a false alarm. A flagged series is
only called inflated when `chance` is a forecast to compare with. With a fixed level the verdict is "cannot tell".
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402

from deadsalmon import __version__, audit  # noqa: E402

TABLES, FOLDS = 400, 5


def auc(X, y, train, test):
    """The simplest linear model: the difference between the two class means."""
    score = X[test] @ (X[train & (y == 1)].mean(axis=0) - X[train & (y == 0)].mean(axis=0))
    return np.mean(score[y[test] == 1][:, None] > score[y[test] == 0])


def people(rng, per_class, effect, fixed):
    """Two rows per person, sorted by outcome. Whole people go to folds, with both outcomes spread evenly."""
    person, label = np.repeat(np.arange(2 * per_class), 2), np.repeat([0, 1], per_class)
    y = label[person]
    X = rng.normal(size=(len(y), 20)) + rng.normal(size=(2 * per_class, 20))[person]
    X[:, 0] += effect * y

    def pipeline(X, y):
        draw = np.random.default_rng(99) if fixed else rng
        fold, labels = np.empty(2 * per_class, dtype=int), y[::2]
        for value in (0, 1):
            members = np.flatnonzero(labels == value)
            fold[draw.permutation(members)] = np.arange(per_class) % FOLDS
        return np.mean([auc(X, y, fold[person] != k, fold[person] == k) for k in range(FOLDS)])

    return pipeline, X, y, {"groups": person}


def drifting(rng, memory, trusted=False):
    """A forecast: train on the past, test after a gap. Features and outcome change slowly and are unrelated.

    With `trusted`, `chance` is another sound forecast, which starts 50 steps later.
    """
    steps = rng.normal(size=(800, 6))
    for t in range(1, 800):
        steps[t] += memory * steps[t - 1]
    now, y = np.arange(800), (steps[:, 0] > np.median(steps[:, 0])).astype(int)
    options = {"order": now}
    if trusted:
        options["chance"] = lambda X, y: auc(X, y, (now >= 50) & (now < 350), now >= 600)
    return lambda X, y: auc(X, y, now < 300, now >= 550), steps[:, 1:], y, options


CASES = {
    "10 people per class, one fixed split": lambda rng: people(rng, 10, 0, True),
    "10 people per class, changing splits": lambda rng: people(rng, 10, 0, False),
    "20 per class, real signal, one fixed split": lambda rng: people(rng, 20, 2, True),
    "20 per class, real signal, changing splits": lambda rng: people(rng, 20, 2, False),
    "forecast, no memory": lambda rng: drifting(rng, 0),
    "forecast, slow changes (memory 0.95)": lambda rng: drifting(rng, 0.95),
    "forecast, slower changes (memory 0.98)": lambda rng: drifting(rng, 0.98),
    "no memory, against a trusted forecast": lambda rng: drifting(rng, 0, True),
    "slow changes, against a trusted forecast": lambda rng: drifting(rng, 0.95, True),
    "slower changes, against a trusted forecast": lambda rng: drifting(rng, 0.98, True),
}


def flags(job):
    warnings.simplefilter("ignore")
    name, seed = job
    pipeline, X, y, rules = CASES[name](np.random.default_rng([2027, seed]))
    try:
        result = audit(pipeline, X, y, n_null=20, **{"chance": 0.5, **rules})
    except ValueError:  # a test period with only one outcome has no AUC
        return None
    return result.flagged, result.verdict == "inflated", *(replace(result, min_inflation=least).flagged for least in (0.02, 0.05))


if __name__ == "__main__":
    print(f"deadsalmon {__version__}. Sound pipelines, 20 shuffles.")
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as pool:
        for name in CASES:
            done = [each for each in pool.map(flags, [(name, seed) for seed in range(TABLES)], chunksize=10) if each]
            plain, called, small, large = np.sum(done, axis=0)
            print(f"{name:43} flagged {plain:3} of {len(done)} ({plain / len(done):5.1%}), called inflated {called:3},"
                  f" with min_inflation=0.02 flagged {small:3}, with 0.05 {large:3}", flush=True)
