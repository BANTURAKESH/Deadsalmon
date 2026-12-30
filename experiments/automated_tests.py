"""How often does `assert_not_inflated` fail for a sound analysis, and how often for a leaky one, by the number of shuffles and `alpha`?

    python experiments/automated_tests.py [WORKERS]    # about 2 minutes; saves results/automated_tests_VERSION.txt

Tables without signal from harder_cases.py: people with two rows each and 20 features, whole people in each fold. The leaky analyses first choose the features that
fit the outcome best on all rows, so many of 20 as the line says. "Then 100" runs 100 shuffles with the same seed if 20 failed, and lets those decide. No limits
were set: an outside critique led to this. Forecasts are in slow_series.py.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import harder_cases  # first, because it sets one thread per worker
import numpy as np

from deadsalmon import __version__, audit

SAVED = Path(__file__).resolve().parents[1] / f"results/automated_tests_{__version__}.txt"
SETTINGS = [(20, 0.05), (100, 0.05), (40, 0.01)]
LINES = ([(people, fixed, 20, 1000) for people in (10, 20, 40, 80) for fixed in (False, True)]
         + [(people, False, chosen, 400) for people in (20, 40, 80) for chosen in (18, 14, 8)])


def one(job):
    """Whether each setting fails, then 20 followed by 100, and the average excess over 100 shuffles."""
    warnings.simplefilter("ignore")
    people, fixed, chosen, seed = job
    pipeline, X, y, rules = harder_cases.people(np.random.default_rng([2070, people, seed]), people // 2, 0, fixed)
    known = []

    def analysis(X, y):
        best = np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:chosen]
        return pipeline(X[:, best], y)

    def replayed(n):
        """The scores of the first run again, because the shuffles are the same."""
        left = iter(known[: n + 1])
        return lambda X, y: next(left)

    whole = audit(lambda X, y: known.append(analysis(X, y)) or known[-1], X, y, chance=0.5, n_null=100, **rules)
    fails = [audit(replayed(n), X, y, chance=0.5, n_null=n, alpha=alpha, **rules).verdict in ("inflated", "cannot tell") for n, alpha in SETTINGS]
    return *fails, fails[0] and fails[1], whole.inflation


def report(workers):
    lines = [f"deadsalmon {__version__}. How often assert_not_inflated fails, by shuffles and alpha. Two rows per person, no signal.",
             f"{'analysis':14} {'people':>6} {'folds':>8} {'excess':>7} {'tables':>6}" + "".join(f"{f'{n} at {alpha}':>12}" for n, alpha in SETTINGS) + f"{'20, then 100':>14}"]
    with ProcessPoolExecutor(workers) as pool:
        for people, fixed, chosen, tables in LINES:
            each = np.array(list(pool.map(one, [(people, fixed, chosen, seed) for seed in range(tables)], chunksize=10)))
            name = "sound" if chosen == 20 else f"leaky, {chosen}"
            shares = each[:, :-1].mean(axis=0)
            lines.append(f"{name:14} {people:6} {'fixed' if fixed else 'changing':>8} {each[:, -1].mean():+7.3f} {tables:6}"
                         + "".join(f"{share:>12.1%}" for share in shares[:-1]) + f"{shares[-1]:>14.1%}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
