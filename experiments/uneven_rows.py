"""Some people have many more rows than others, and the score is an AUC over rows. How often is a sound analysis called inflated against chance=0.5?

    python experiments/uneven_rows.py    # about 20 minutes; saves results/uneven_rows_VERSION.txt

100 tables without signal per line: 80 people, 12 features, a linear model, 50 shuffles. In most lines one feature follows how many rows a person has, as visits so far do.
The sound analysis has 5 folds that hold out whole people and are new on every call (trusted_cv with a new seed). The leaky one is the same, but chooses 4 of the 12
features on all rows first. "0.4.0" is what the rule before 0.5.0 says about the same scores: inflated whenever the excess is clear.

The second part scores people by a fixed rule: the fewer rows, the higher. It uses no outcome, so nothing can leak. It is the worst case, and what `uneven_rows` works out, but for five folds
only. trusted_cv scores the same rule with the same number of folds.

The third part has smaller leaks and three outcomes, with naive Bayes: the leaky analysis chooses 8 of the 12 features, or 4 for three outcomes. Their score is the average AUC of each outcome against the rest.
No limits were set: a review had found this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.feature_selection import f_classif  # noqa: E402
from sklearn.linear_model import RidgeClassifier  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, PEOPLE, SAVED = 100, 80, ROOT / f"results/uneven_rows_{__version__}.txt"
MODEL = make_pipeline(StandardScaler(), RidgeClassifier())
ROWS = {
    "5 each": lambda rng: np.full(PEOPLE, 5),
    "2 to 8": lambda rng: rng.integers(2, 9, PEOPLE),
    "1 to 30": lambda rng: np.minimum(rng.geometric(0.2, PEOPLE), 30),
    "1 to 100": lambda rng: np.clip(np.exp(rng.normal(2, 1.2, PEOPLE)).astype(int), 1, 100),
    "5 of 200": lambda rng: np.r_[np.full(5, 200), rng.integers(1, 9, PEOPLE - 5)]}
DESIGNS = [("5 each", 0.1, True), ("2 to 8", 0.1, True), ("1 to 30", 0.1, True), ("1 to 100", 0.1, True), ("1 to 100", 0.1, False), ("1 to 100", 0.2, True), ("1 to 100", 0.5, True), ("5 of 200", 0.1, True)]
SMALLER = [("2 to 8", (72, 8)), ("2 to 8", (64, 16)), ("1 to 30", (72, 8)), ("1 to 30", (64, 16)), ("2 to 8", (37, 37, 6)), ("1 to 30", (37, 37, 6)), ("1 to 30", (56, 16, 8))]
RULES = [("5 each", 0.1), ("1 to 30", 0.1), ("1 to 100", 0.1), ("1 to 100", 0.2), ("5 of 200", 0.1)]


def one(rows, share, follows, table):
    """For the sound and the leaky analysis: called inflated by 0.4.0, inflated and "cannot tell" now, inflated against trusted_cv, and the excess. Then what uneven rows explain."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2050, table])
    count = ROWS[rows](rng)
    person = np.repeat(np.arange(PEOPLE), count)
    X = rng.normal(size=(PEOPLE, 12))[person] + rng.normal(size=(len(person), 12))
    if follows:
        X[:, 0] = np.log(count)[person] + 0.3 * rng.normal(size=len(person))
    y = (rng.permutation(PEOPLE) < round(share * PEOPLE)).astype(int)[person]

    def sound(X, y):
        return trusted_cv(MODEL, scoring="roc_auc", groups=person, seed=int(rng.integers(1, 2**31)))(X, y)

    def leaky(X, y):
        return sound(X[:, np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:4]], y)

    found = []
    for analysis in (sound, leaky):
        number, trusted = (audit(analysis, X, y, groups=person, chance=chance, n_null=50, seed=table, check_groups=False)
                           for chance in (0.5, trusted_cv(MODEL, scoring="roc_auc", groups=person)))
        found += [number.flagged, number.verdict == "inflated", number.verdict == "cannot tell", trusted.verdict == "inflated", number.inflation]
    return [*found, number.uneven_rows]


class FewestRows(ClassifierMixin, BaseEstimator):
    """Scores by the first column, whatever the outcomes are."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return -X[:, 0]


def rule(rows, share, folds, table):
    """For the fixed rule: called inflated by 0.4.0, inflated and "cannot tell" now, inflated against trusted_cv, the excess, and what uneven rows explain."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2052, table])
    count = ROWS[rows](rng)
    person = np.repeat(np.arange(PEOPLE), count)
    y = (rng.permutation(PEOPLE) < round(share * PEOPLE)).astype(int)[person]
    X = count[person][:, None] + rng.random(PEOPLE)[person][:, None] / 2  # so that people with equally many rows do not tie

    def analysis(X, y):
        return trusted_cv(FewestRows(), scoring="roc_auc", groups=person, folds=folds, seed=int(rng.integers(1, 2**31)))(X, y)

    number, trusted = (audit(analysis, X, y, groups=person, chance=chance, n_null=50, seed=table, check_groups=False)
                       for chance in (0.5, trusted_cv(FewestRows(), scoring="roc_auc", groups=person, folds=folds)))
    return [number.flagged, number.verdict == "inflated", number.verdict == "cannot tell", trusted.verdict == "inflated", number.inflation, number.uneven_rows]


def smaller(rows, outcomes, table):
    """As `one`, for naive Bayes with a smaller leak, or with three outcomes."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2053, table])
    count = ROWS[rows](rng)
    person = np.repeat(np.arange(PEOPLE), count)
    X = rng.normal(size=(PEOPLE, 12))[person] + rng.normal(size=(len(person), 12))
    X[:, 0] = np.log(count)[person] + 0.3 * rng.normal(size=len(person))
    y = rng.permutation(np.repeat(np.arange(len(outcomes)), outcomes))[person]
    score, chosen = ("roc_auc", 8) if len(outcomes) == 2 else ("roc_auc_ovr", 4)

    def sound(X, y):
        return trusted_cv(GaussianNB(), scoring=score, groups=person, seed=int(rng.integers(1, 2**31)))(X, y)

    def leaky(X, y):
        return sound(X[:, np.argsort(-f_classif(X, y)[0])[:chosen]], y)

    found = []
    for analysis in (sound, leaky):
        number, trusted = (audit(analysis, X, y, groups=person, chance=chance, n_null=50, seed=table, check_groups=False)
                           for chance in (0.5, trusted_cv(GaussianNB(), scoring=score, groups=person)))
        found += [number.flagged, number.verdict == "inflated", number.verdict == "cannot tell", trusted.verdict == "inflated", number.inflation]
    return [*found, number.uneven_rows]


def tables(work, *design):
    return np.array(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(work)(*design, table) for table in range(TABLES)), dtype=float)


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per line, {PEOPLE} people, 50 shuffles",
             f"{'':37} {'sound analysis: called inflated':^43}   {'leak: called inflated':^43}",
             f"{'rows':8} {'cases':>5} {'feature follows rows':>21} " + "  ".join([f"{'excess':>6} {'0.4.0':>6} {'now':>4} {'cannot tell':>12} {'trusted_cv':>11}"] * 2) + f" {'explained':>10}"]
    for rows, share, follows in DESIGNS:
        each = tables(one, rows, share, follows)
        halves = [f"{part[:, 4].mean():+6.3f} {part[:, 0].sum():6.0f} {part[:, 1].sum():4.0f} {part[:, 2].sum():12.0f} {part[:, 3].sum():11.0f}" for part in (each[:, :5], each[:, 5:10])]
        lines.append(f"{rows:8} {share:5.0%} {'yes' if follows else 'no':>21} {'  '.join(halves)} {each[:, 10].mean():+10.3f}")
        print(lines[-1], flush=True)
    lines += ["", "Smaller leaks and three outcomes, naive Bayes: called inflated, sound and then leaky",
              f"{'rows':8} {'people with each outcome':>24} " + "  ".join([f"{'excess':>6} {'0.4.0':>6} {'now':>4} {'cannot tell':>12} {'trusted_cv':>11}"] * 2) + f" {'explained':>10}"]
    for rows, outcomes in SMALLER:
        each = tables(smaller, rows, outcomes)
        halves = [f"{part[:, 4].mean():+6.3f} {part[:, 0].sum():6.0f} {part[:, 1].sum():4.0f} {part[:, 2].sum():12.0f} {part[:, 3].sum():11.0f}" for part in (each[:, :5], each[:, 5:10])]
        lines.append(f"{rows:8} {'/'.join(map(str, outcomes)):>24} {'  '.join(halves)} {each[:, 10].mean():+10.3f}")
        print(lines[-1], flush=True)
    lines += ["", "A fixed rule, the fewer rows the higher: called inflated", f"{'rows':8} {'cases':>5} {'folds':>5} {'excess':>6} {'0.4.0':>6} {'now':>4} {'cannot tell':>12} {'trusted_cv':>11} {'explained':>10}"]
    for rows, share in RULES:
        for folds in (5, 8):
            each = tables(rule, rows, share, folds)
            lines.append(f"{rows:8} {share:5.0%} {folds:5} {each[:, 4].mean():+6.3f} {each[:, 0].sum():6.0f} {each[:, 1].sum():4.0f} {each[:, 2].sum():12.0f} {each[:, 3].sum():11.0f} {each[:, 5].mean():+10.3f}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
