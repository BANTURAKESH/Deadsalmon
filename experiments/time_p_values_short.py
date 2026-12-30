"""With `order`, how often is p at or below 0.05 in a short series without signal? It should be 5% of tables.

    python experiments/time_p_values_short.py       # about 2 minutes; saves results/time_p_values_short_VERSION.txt

The same as time_p_values.py, for short series in which nothing changes slowly, with 4,000 series per number. The score is the correlation of the outcome with one feature,
which nothing can make wrong. A series of 12 has few different rotations, and `audit` then draws some of them several times. No limits were set: a review had found
this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

TABLES, SAVED = 4000, ROOT / f"results/time_p_values_short_{__version__}.txt"


def one(rows, table):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2060, rows, table])
    X, y = rng.normal(size=(rows, 1)), rng.normal(size=rows)
    return audit(lambda X, y: np.corrcoef(X[:, 0], y)[0, 1], X, y, order=np.arange(rows), chance=0.0, seed=table, check_groups=False).p_value <= 0.05


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} series without signal per number, 20 rotations: p at or below 0.05", f"{'rows':>5} {'share':>7}"]
    for rows in (12, 24, 36, 60, 100, 200):
        found = Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(rows, table) for table in range(TABLES))
        lines.append(f"{rows:5} {np.mean(found):7.1%}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
