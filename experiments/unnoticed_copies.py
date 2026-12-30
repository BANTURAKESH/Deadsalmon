"""People entered twice whose copies 0.5.1 did not notice: several alike visits, a PCA, another precision, and tables of mostly zeros.

    python experiments/unnoticed_copies.py    # about 2 minutes; saves results/unnoticed_copies_VERSION.txt

100 tables without signal per line. Some people are there once more under another name, with the same outcome. A model of the 3 nearest neighbours, 5 folds that keep the given names
together and are new for every shuffle, 20 shuffles. "Visits" are 3 per person, at which 12 of 14 columns do not change. In "coarse visits", 6 answers from 0 to 2 never change. The others have one
row per person and check_groups=False: 20 parts of a PCA of 60 columns, 20 columns whose second entry went through single precision, the same with a hospital number, and 1,024 yes/no columns of which 5% are yes.
No limits were set: an AI review had found this, and this measures it.
"""

import os
import sys
import warnings
import zlib
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

TABLES, PEOPLE, SAVED = 100, 120, ROOT / f"results/unnoticed_copies_{__version__}.txt"


def table_of(kind, copied, rng):
    """The table and the name of the person in each row."""
    again = np.arange(copied)
    if "visits" in kind:
        person = np.repeat(np.arange(PEOPLE), 3)
        X = (rng.integers(0, 3, (PEOPLE, 6))[person].astype(float) if kind == "coarse visits" else
             np.hstack([rng.normal(size=(PEOPLE, 12))[person], rng.normal(size=(len(person), 2))]))
        twice = person < copied
        return np.vstack([X, X[twice]]), np.r_[person, person[twice] + PEOPLE]
    X = (rng.random((PEOPLE, 1024)) < 0.05).astype(float) if kind == "mostly zeros" else rng.normal(size=(PEOPLE, 60 if kind == "PCA" else 20))
    second = X[again].astype(np.float32).astype(float) if "precision" in kind else X[again]
    X = np.vstack([X, second])
    if kind == "PCA":
        X = PCA(20).fit_transform(X)
    if "number" in kind:
        X = np.column_stack([rng.choice(90_000, len(X), replace=False), X])
    return X, np.arange(len(X))


def one(kind, copied, table):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2052, KINDS.index(kind), copied, table])
    X, name = table_of(kind, copied, rng)
    outcome = rng.permutation(PEOPLE) % 2
    y = outcome[name % PEOPLE]

    def analysis(X, y):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=zlib.crc32(y.tobytes()))
        return cross_val_score(KNeighborsClassifier(3), X[:, 1:] if "number" in kind else X, y, groups=name, cv=folds, scoring="roc_auc").mean()

    found = audit(analysis, X, y, chance=0.5, seed=table, **({"groups": name} if "visits" in kind else {"check_groups": False}))
    return [found.real_score, *(found.verdict == each for each in ("inflated", "cannot tell", "no inflation found")), found.shared_copies > 0, getattr(found, "unsure_copies", 0) > 0]


KINDS = ["visits", "coarse visits", "PCA", "other precision", "other precision, number", "mostly zeros"]


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per line",
             f"{'kind':24} {'entered twice':>13} {'real AUC':>9} {'inflated':>9} {'cannot tell':>12} {'cleared':>8} {'copies noticed':>15} {'unsure copies':>21}"]
    for kind in KINDS:
        for copied in (0, 30):
            auc, *counts = np.sum(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(kind, copied, table) for table in range(TABLES)), axis=0)
            lines.append(f"{kind:24} {copied:13} {auc / TABLES:9.3f}" + "".join(f" {count:{width}.0f}" for count, width in zip(counts, (9, 12, 8, 15, 21))))
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
