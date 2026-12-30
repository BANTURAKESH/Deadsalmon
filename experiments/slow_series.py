"""Series that change slowly: do more shuffles settle a false alarm, and does a longer series help?

    python experiments/slow_series.py [WORKERS]    # about 2 minutes; saves results/slow_series_VERSION.txt

The sound forecasts of harder_cases.py, against a trusted forecast, on the same 400 tables per line. The outcome and the features change slowly and are unrelated, so
every "inflated" is a false alarm. The last column is the old advice of the guide: if 20 shuffles say so, run 100 with another seed, and let those decide. The longer series has every cut point moved out in proportion. No limits were set: an outside critique led to this.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import harder_cases  # first, because it sets one thread per worker
import numpy as np

from deadsalmon import __version__, audit

SAVED = Path(__file__).resolve().parents[1] / f"results/slow_series_{__version__}.txt"
SETTINGS = [(20, 0.05), (50, 0.05), (100, 0.05), (40, 0.01)]
LINES = [(0, 800, 400), (0.95, 800, 400), (0.98, 800, 400), (0.95, 6400, 200), (0.98, 6400, 200)]


def one(job):
    """Which of the settings call the sound forecast inflated, or None if a period had only one outcome."""
    warnings.simplefilter("ignore")
    memory, rows, seed = job
    rng, longer = np.random.default_rng([2027, seed]), rows // 800
    steps = rng.normal(size=(rows, 6))
    for t in range(1, rows):
        steps[t] += memory * steps[t - 1]
    now, y = np.arange(rows), (steps[:, 0] > np.median(steps[:, 0])).astype(int)
    known = {}

    def forecast(X, y):
        key = y.tobytes()  # the first 20 of 100 shuffles are those of an audit with 20
        if key not in known:
            known[key] = harder_cases.auc(X, y, now < 300 * longer, now >= 550 * longer)
        return known[key]

    def trusted(X, y):
        return harder_cases.auc(X, y, (now >= 50 * longer) & (now < 350 * longer), now >= 600 * longer)

    def flagged(n, alpha, seed=0):
        return audit(forecast, steps[:, 1:], y, order=now, chance=trusted, n_null=n, alpha=alpha, seed=seed).verdict == "inflated"

    try:
        found = [flagged(n, alpha) for n, alpha in SETTINGS]
        return [*found, found[0] and flagged(100, 0.05, seed=1)]
    except ValueError:
        return None


def report(workers):
    lines = [f"deadsalmon {__version__}. Sound forecasts called inflated, against a trusted forecast, by the number of shuffles and alpha.",
             f"{'memory':>6} {'rows':>5} {'tables':>6}" + "".join(f"{f'{n} at {alpha}':>16}" for n, alpha in SETTINGS) + f"{'20, then 100':>16}"]
    with ProcessPoolExecutor(workers) as pool:
        for memory, rows, tables in LINES:
            done = [each for each in pool.map(one, [(memory, rows, seed) for seed in range(tables)], chunksize=5) if each]
            lines.append(f"{memory:6} {rows:5} {len(done):6}" + "".join(f"{f'{count} ({count / len(done):.1%})':>16}" for count in np.sum(done, axis=0)))
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
