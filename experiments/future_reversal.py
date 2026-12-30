"""How often does `check_future` accuse a sound rule that bets on reversal?

    python experiments/future_reversal.py       # under a minute; saves results/future_reversal_VERSION.txt

The rules predict the opposite of the average outcome so far, or of the last one, so they only know the past. The outcomes are coin flips. After
many high outcomes, a shuffled series has fewer high ones left. The third version of the check compared predictions with the next outcomes
themselves, and accused the first rule in 399 or 400 of 400 series of every length. The fourth compares the next outcome with the average of those
still to come. This run was planned after that fault was found, and no limit was set: about 20 of 400 are expected by chance.
"""

import future_labels as first
import numpy as np
from joblib import Parallel, delayed

from deadsalmon import __version__, check_future

TABLES, SAVED = 400, first.ROOT / f"results/future_reversal_{__version__}.txt"


def opposite(X, y):
    """Minus the average of all earlier outcomes, from the tenth row on."""
    before = np.cumsum(y) - y
    return np.where(np.arange(len(y)) < 10, np.nan, -before / np.maximum(np.arange(len(y)), 1))


def opposite_of_last(X, y):
    return np.r_[np.nan, -y[:-1].astype(float)]


def one(rule, rows, table):
    rng = np.random.default_rng([rows, table])
    found = check_future(rule, np.zeros((rows, 1)), rng.integers(2, size=rows), order=np.arange(rows), seed=table)
    return found.uses_future, bool(found.moved)


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} series per row, 20 shuffles", f"{'opposite of':20} {'rows':>5} {'accused':>8} {'by a change':>12}"]
    for name, rule in (("the average so far", opposite), ("the last outcome", opposite_of_last)):
        for rows in (60, 100, 200, 400, 1000):
            accused, moved = np.sum(Parallel(5)(delayed(one)(rule, rows, table) for table in range(TABLES)), axis=0)
            lines.append(f"{name:20} {rows:5} {accused:8} {moved:12}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
