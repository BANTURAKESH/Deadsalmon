"""What does scikit-learn's `permutation_test_score` say about two leaky analyses, and what does `audit` say?

    python experiments/permutation_test_score.py       # a few minutes; saves results/permutation_test_score_VERSION.txt

100 tables without signal: 40 people with 4 rows each, one outcome per person. 20 shuffles for both tools, which is why p cannot be below 0.048.
  rows       30 columns that differ between people. A logistic regression, and single rows are split, so people land in training and test.
  selection  2,000 columns of noise. 20 are chosen before the split. `permutation_test_score` takes a model and not a function, so it gets the chosen columns.
             `audit` gets a function that does the choosing.
No limits were set.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_selection import SelectKBest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

TABLES, SAVED = 100, ROOT / f"results/permutation_test_score_{__version__}.txt"
PERSON, OUTCOME = np.repeat(np.arange(40), 4), np.repeat([0, 1], 80)


def one(example, table):
    """For each way: the score on the real outcomes, the average on shuffled ones, p, and whether audit says "inflated"."""
    rng = np.random.default_rng([2029, table])
    if example == "rows":
        X = rng.normal(size=(160, 30)) + rng.normal(size=(40, 30))[PERSON]
    else:
        X = rng.normal(size=(160, 2000))
    folds = StratifiedKFold(5, shuffle=True, random_state=table)
    model = LogisticRegression()

    def chosen(X, y):
        return X if example == "rows" else SelectKBest(k=20).fit_transform(X, y)

    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for groups in (None, PERSON):
            real, shuffled, p = permutation_test_score(model, chosen(X, OUTCOME), OUTCOME, groups=groups, cv=folds, scoring="roc_auc", n_permutations=20, random_state=table)
            found.append((real, shuffled.mean(), p, np.nan))
        result = audit(lambda X, y: cross_val_score(model, chosen(X, y), y, cv=folds, scoring="roc_auc").mean(), X, OUTCOME, groups=PERSON, chance=0.5, seed=table)
    found.append((result.real_score, result.null_scores.mean(), result.p_value, result.verdict == "inflated"))
    return found


def report():
    lines = [f"deadsalmon {__version__}, scikit-learn {sklearn.__version__}, {TABLES} tables without signal per row, 20 shuffles. Averages, and in how many tables",
             f"{'leak':10} {'tool':42} {'real AUC':>9} {'shuffled AUC':>13} {'p <= 0.05':>10} {'inflated':>9}"]
    for example in ("rows", "selection"):
        found = np.array(Parallel(4)(delayed(one)(example, table) for table in range(TABLES)))
        for tool, name in enumerate(("permutation_test_score", "permutation_test_score, groups=person", "audit, groups=person")):
            real, shuffled, p, inflated = found[:, tool].T
            lines.append(f"{example:10} {name:42} {real.mean():9.3f} {shuffled.mean():13.3f} {np.sum(p <= 0.05):10d} {'-' if np.isnan(inflated).any() else int(inflated.sum()):>9}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
