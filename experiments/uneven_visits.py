"""The outcome changes within a person, and some people have many more rows than others. How often is a sound analysis then called inflated?

    python experiments/uneven_visits.py    # about 3 minutes; saves results/uneven_visits_VERSION.txt

200 tables without signal per row of the result: 40 people with 2 to 19 rows each, 8 features, 4 classes, naive Bayes, 20 shuffles, and trusted_cv with the people as
groups as the baseline. The analysis is sound: 5 folds that keep each person together, from scikit-learn's StratifiedGroupKFold with shuffle=True and a new
random_state on every call, or from a trusted_cv with another seed. No limits were set: an AI review had found this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 200, ROOT / f"results/uneven_visits_{__version__}.txt"


def one(changes, score, table):
    """Whether the sound analysis is called inflated, with scikit-learn's folds and with those of trusted_cv."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2043, table])
    person = np.repeat(np.arange(40), rng.integers(2, 20, 40))
    X = rng.normal(size=(40, 8))[person] + rng.normal(size=(len(person), 8))
    often = rng.beta(1, 1.5, 40)  # how often each person has the higher outcomes
    y = rng.binomial(3, often[person]) if changes else rng.binomial(3, often)[person]
    known = {"strata": person} if changes else {"groups": person}

    def sound(X, y):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=int(rng.integers(1e9))).split(X, y, person)
        return cross_val_score(GaussianNB(), X, y, cv=list(folds), scoring=score).mean()

    ours, chance = (trusted_cv(GaussianNB(), scoring=score, groups=person, seed=seed) for seed in (1, 0))
    return [audit(analysis, X, y, **known, check_groups=False, chance=chance, seed=table).verdict == "inflated" for analysis in (sound, ours)]


def report():
    lines = [f"deadsalmon {__version__}. Sound analyses called inflated, of {TABLES} tables without signal",
             f"{'outcome':24} {'score':10} {'StratifiedGroupKFold':>20} {'trusted_cv, seed=1':>20}"]
    for changes in (True, False):
        for score in ("accuracy", "f1_macro"):
            rows = Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(changes, score, table) for table in range(TABLES))
            ours, theirs = np.sum(rows, axis=0)[::-1]
            lines.append(f"{'changes within a person' if changes else 'one per person':24} {score:10} {theirs:20} {ours:20}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
