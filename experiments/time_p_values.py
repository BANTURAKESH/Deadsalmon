"""With `order`, how often is p at or below 0.05 when there is no signal? It should be 5% of tables.

    python experiments/time_p_values.py       # about 4 minutes; saves results/time_p_values_VERSION.txt

400 series per number: an outcome with two values and three features that have nothing to do with it. `Memory` is how much of a value stays until the next time, for the
outcome and the features alike. One analysis trains on the past only, with a gap of 30. The other shuffles its five folds, as people often do. An AI review had found this
with shuffled folds, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import RidgeClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

TABLES, SAVED = 400, ROOT / f"results/time_p_values_{__version__}.txt"


def one(rows, memory, table):
    warnings.simplefilter("ignore")
    rng, now = np.random.default_rng([2043, table]), np.arange(rows)
    values = rng.normal(size=(rows, 4))
    for t in range(1, rows):
        values[t] += memory * values[t - 1]
    X, y = values[:, 1:], (values[:, 0] > np.median(values[:, 0])).astype(int)

    def past_only(X, y):
        found = []
        for start in range(2 * rows // 5, rows, rows // 5):
            train, test = now < start - 30, (now >= start) & (now < start + rows // 5)
            if len(set(y[train])) == len(set(y[test])) == 2:
                found.append(roc_auc_score(y[test], RidgeClassifier().fit(X[train], y[train]).decision_function(X[test])))
        return np.mean(found) if found else 0.5

    def shuffled(X, y):
        return cross_val_score(RidgeClassifier(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**31))), scoring="roc_auc").mean()

    return [audit(analysis, X, y, order=now, chance=0.5, seed=table, check_groups=False).p_value <= 0.05 for analysis in (past_only, shuffled)]


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} series without signal per number, 20 rotations: p at or below 0.05",
             f"{'rows':>5} {'memory':>6} {'past only':>12} {'shuffled folds':>15}"]
    for rows in (200, 1000):
        for memory in (0, 0.9, 0.98):
            past, shuffled = np.mean(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(rows, memory, table) for table in range(TABLES)), axis=0)
            lines.append(f"{rows:5} {memory:6} {past:12.1%} {shuffled:15.1%}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
