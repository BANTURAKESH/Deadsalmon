"""Is `trusted_cv` a fair comparison for scores other than AUC? It must clear sound analyses and still expose leaks.

    python experiments/trusted_baseline.py       # a few minutes; saves results/trusted_baseline_VERSION.txt

Limits set before the first run: over all cases, at most 6.5% of sound analyses flagged, and at most 9% in any one case.
A first version of `trusted_cv` gave each fold the same number of people, not of rows. It was stopped after flagging 20 of 200 sound analyses for
accuracy with uneven rows (10%). The version tested here balances the rows, and runs on new tables.

Tables without signal, 20 shuffles. Every analysis chooses 10 of 40 columns and fits a logistic or ridge regression. The sound one uses
scikit-learn's own splitters, with new folds on every call, as a careful user would.
  rows      120 people with one row each. Leak: choosing the columns before the split.
  even      40 people with 4 rows each. Leak: splitting single rows. Small leak: the same, where people differ only a little.
  uneven    the same with 1 to 7 rows per person.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif, f_regression  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

SAVED, TABLES = ROOT / f"results/trusted_baseline_{__version__}.txt", 200
SCORES = ("accuracy", "f1", "average_precision", "r2", "neg_mean_absolute_error")


def make_table(rng, design, number, likeness):
    people = 120 if design == "rows" else 40
    size = {"rows": 1, "even": 4, "uneven": rng.integers(1, 8, people)}[design]
    person = np.repeat(np.arange(people), size)
    outcome = rng.normal(size=people) if number else (rng.permutation(people) < people * 0.3).astype(int)
    X = rng.normal(size=(len(person), 40)) + likeness * (design != "rows") * rng.normal(size=(people, 40))[person]
    return X, outcome[person], person


def one(table, score, design, kind):
    """Whether one analysis is flagged against `trusted_cv`."""
    rng = np.random.default_rng([table, 2, SCORES.index(score), len(design)])
    number = score in ("r2", "neg_mean_absolute_error")
    X, y, person = make_table(rng, design, number, 0.5 if kind == "small leak" else 1.5)
    best, model = (f_regression, Ridge()) if number else (f_classif, LogisticRegression(max_iter=500))
    whole = make_pipeline(SelectKBest(best, k=10), model)

    def sound(X, y):
        if design == "rows":
            return cross_val_score(whole, X, y, cv=(KFold if number else StratifiedKFold)(5, shuffle=True), scoring=score).mean()
        renamed = rng.permutation(person.max() + 1)[person]
        return cross_val_score(whole, X, y, groups=renamed, cv=(GroupKFold if number else StratifiedGroupKFold)(5), scoring=score).mean()

    def leaky(X, y):
        folds = (KFold if number else StratifiedKFold)(5, shuffle=True)
        if design == "rows":
            return cross_val_score(model, SelectKBest(best, k=10).fit_transform(X, y), y, cv=folds, scoring=score).mean()
        return cross_val_score(whole, X, y, cv=folds, scoring=score).mean()

    known = dict(check_groups=False) if design == "rows" else dict(groups=person)
    np.random.seed(table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return audit(sound if kind == "sound" else leaky, X, y, chance=trusted_cv(whole, scoring=score, groups=known.get("groups")), seed=table, **known).flagged


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per number, 20 shuffles: how many analyses are flagged",
             f"{'score':24} {'table':7} {'sound':>6} {'small leak':>11} {'leak':>6}"]
    total = 0
    for score in SCORES:
        for design in ("rows", "even", "uneven"):
            counts = [sum(Parallel(6)(delayed(one)(table, score, design, kind) for table in range(TABLES))) if (design, kind) != ("rows", "small leak") else "-"
                      for kind in ("sound", "small leak", "leak")]
            total += counts[0]
            lines.append(f"{score:24} {design:7} {counts[0]:6} {counts[1]:>11} {counts[2]:6}")
            print(lines[-1], flush=True)
    lines.append(f"Sound analyses flagged in all: {total} of {15 * TABLES} ({total / 15 / TABLES:.1%})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
