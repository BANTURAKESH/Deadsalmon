"""Are repeats noticed if individuals differ in only a few independent ways, as cells or samples of a few types can?

    python experiments/few_ways_to_differ.py       # about 3 minutes; saves results/few_ways_to_differ_VERSION.txt

40 tables without signal per row of the result: 40 people with 4 rows each and 500 features. People differ in `ways` independent directions, which hold `share` of the variance.
"All" means a value of its own in every feature. 16 of the 40 people get a second ID for half of their rows. The analysis is a model of the 3 nearest neighbours. It splits
single rows in the first part, and keeps the given IDs together in the second. An AI review had found this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, find_groups, trusted_cv  # noqa: E402

TABLES, SAVED = 40, ROOT / f"results/few_ways_to_differ_{__version__}.txt"


def one(ways, share, table):
    """Repeats noticed without IDs and the inflation of single rows; then a second ID noticed, called clean, and the inflation of the given IDs."""
    warnings.simplefilter("ignore")
    rng, person = np.random.default_rng([2044, table]), np.repeat(np.arange(40), 4)
    people = rng.normal(size=(40, 500)) if ways is None else rng.normal(size=(40, ways)) @ rng.normal(size=(ways, 500)) / np.sqrt(ways)
    X, y = np.sqrt(share) * people[person] + np.sqrt(1 - share) * rng.normal(size=(160, 500)), rng.permutation(40)[person] % 2
    given = np.where((person < 16) & (np.arange(160) % 4 > 1), person + 100, person)

    def model(groups):
        return trusted_cv(KNeighborsClassifier(3), scoring="roc_auc", groups=groups)

    single = audit(model(None), X, y, groups=person, chance=0.5, seed=table, check_groups=False)
    split = audit(model(given), X, y, groups=given, chance=0.5, seed=table)
    truth = audit(model(given), X, y, groups=person, chance=0.5, seed=table, check_groups=False)
    return find_groups(X).suspicious, single.inflation, split.alike_groups > 0, split.verdict == "no inflation found", truth.inflation


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row, 20 shuffles", f"{'':10} | {'no IDs given':^20} | {'16 of 40 people with two IDs':^35}",
             f"{'ways':>4} {'share':>5} | {'noticed':>8} {'inflation':>11} | {'warned':>8} {'called clean':>13} {'inflation':>12}"]
    for ways in (5, 10, 20, None):
        for share in (0.5, 0.9):
            rows = np.array(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(ways, share, table) for table in range(TABLES)), dtype=float)
            noticed, single, warned, clean, inflation = rows.sum(axis=0)
            lines.append(f"{ways or 'all':>4} {share:5} | {noticed:8.0f} {single / TABLES:+11.3f} | {warned:8.0f} {clean:13.0f} {inflation / TABLES:+12.3f}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
