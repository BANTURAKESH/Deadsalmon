"""Does `audit` flag the right pipelines for scores other than AUC? It depends on what is taken as chance.

    python experiments/other_scores.py [WORKERS]
    python experiments/other_scores.py folds [WORKERS]

200 simulated tables without signal per case, 20 shuffles. Every pipeline chooses 20 columns, fits a logistic regression (or a ridge
regression for a number) and averages 5 folds.
  Independent rows   150 people. Leak: choosing 20 of 200 columns before the split. Small leak: choosing them from the first 40.
  Repeats            50 people with 3 rows each and one outcome. Leak: splitting single rows. Small leak: doing so for 10 of the people.

Chance is one of four baselines, all scored on the same shuffled labels:
  dummy              a model that ignores the columns: the most common class, or the average
  shuffled rows      the sound pipeline after shuffling the rows of X, with folds that keep the real people of each outcome together
  same, no IDs       the same with folds that split single rows, as someone would do who forgets the groups (repeats only)
  sound pipeline     the sound pipeline itself, without shuffling the rows of X

With `folds`, it asks instead what happens when the trusted cross-validation has another number of folds than the audited pipeline.
Both are then the sound pipeline, on the same tables, so every flag is a false alarm.
"""

import os
import sys
import warnings
from itertools import product
from pathlib import Path
from zlib import crc32

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import binomtest, rankdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deadsalmon import __version__, audit  # noqa: E402

SAVED = Path(__file__).resolve().parents[1] / f"results/other_scores_{__version__}.txt"
SAVED_FOLDS = SAVED.with_name(f"other_scores_folds_{__version__}.txt")
TABLES, ROWS, FEATURES, CHOSEN, FOLDS = 200, 150, 200, 20, 5
FOLD_PAIRS = (5, 5), (10, 5), (5, 10)  # folds of the audited pipeline, folds of the trusted one


def make_table(rng, cases, repeats):
    """Columns that say nothing about the outcome: a class (`cases` is the share of ones) or, without `cases`, a number."""
    person = np.repeat(np.arange(ROWS // 3), 3) if repeats else np.arange(ROWS)
    people = person[-1] + 1
    outcome = rng.normal(size=people) if cases is None else rng.permutation(np.arange(people) < round(cases * people)).astype(int)
    shared = rng.normal(size=(people, FEATURES))[person] if repeats else 0
    return rng.normal(size=(ROWS, FEATURES)) + shared, outcome[person], person


def folds(y, unit, rng, count=FOLDS):
    """Whole units go to `count` folds, with the classes spread evenly."""
    _, first = np.unique(unit, return_index=True)
    label, fold = y[first], np.empty(len(first), dtype=int)
    for value in np.unique(label) if label.dtype.kind == "i" else [None]:
        members = np.arange(len(label)) if value is None else np.flatnonzero(label == value)
        fold[rng.permutation(members)] = np.arange(len(members)) % count
    return fold[np.unique(unit, return_inverse=True)[1]]


def strongest(X, y):
    centred = X - X.mean(axis=0)
    return np.argsort(-np.abs((y - y.mean()) @ centred) / np.sqrt((centred**2).sum(axis=0)))[:CHOSEN]


def ridge(X, y, new):
    middle = X.mean(axis=0)
    slope = np.linalg.solve((X - middle).T @ (X - middle) + np.eye(X.shape[1]), (X - middle).T @ (y - y.mean()))
    return y.mean() + (new - middle) @ slope


def auc(y, score):
    ones = y.sum()
    return (rankdata(score)[y == 1].sum() - ones * (ones + 1) / 2) / (ones * (len(y) - ones))


def f1(y, guess):
    return 2 * np.sum(guess & (y == 1)) / max(np.sum(guess) + np.sum(y == 1), 1)


def average_precision(y, score):
    levels = np.unique(score)[::-1]
    above = score >= levels[:, None]
    found = (above & (y == 1)).sum(axis=1)
    return np.sum(np.diff(found, prepend=0) * found / above.sum(axis=1)) / y.sum()


CLASS_SCORES = {
    "AUC": auc,
    "balanced accuracy": lambda y, score: (np.mean(score[y == 1] > 0) + np.mean(score[y == 0] <= 0)) / 2,
    "accuracy": lambda y, score: np.mean((score > 0) == (y == 1)),
    "F1": lambda y, score: f1(y, score > 0),
    "macro F1": lambda y, score: (f1(y, score > 0) + f1(1 - y, score <= 0)) / 2,
    "average precision": average_precision,
}
NUMBER_SCORES = {
    "R2": lambda y, guess: 1 - np.sum((y - guess) ** 2) / np.sum((y - y.mean()) ** 2),
    "minus absolute error": lambda y, guess: -np.mean(np.abs(y - guess)),
    "minus root squared error": lambda y, guess: -np.sqrt(np.mean((y - guess) ** 2)),
}


def pipelines(person, scores, rng, count=FOLDS):
    """Functions of (X, y) that return every score at once, averaged over `count` folds. The folds change between calls."""
    rows = np.arange(len(person))

    def predict(X, y, new):
        return ridge(X, y, new) if scores is NUMBER_SCORES else LogisticRegression(max_iter=500).fit(X, y).decision_function(new)

    def dummy(X, y, new):
        return np.full(len(new), y.mean() if scores is NUMBER_SCORES else y.mean() - 0.5)

    def evaluate(X, y, unit=person, choose_from=0, model=predict):
        if choose_from:
            X = X[:, strongest(X[:, :choose_from], y)]
        fold, each = folds(y, unit, rng, count), []
        for k in range(count):
            train, test = fold != k, fold == k
            columns = strongest(X[train], y[train])
            guess = model(X[train][:, columns], y[train], X[test][:, columns])
            each.append([score(y[test], guess) for score in scores.values()])
        return np.mean(each, axis=0)

    repeats, some_rows = person[-1] + 1 < len(person), np.where(person < 10, len(person) + rows, person)
    checked = {
        "sound": evaluate,
        "leak": lambda X, y: evaluate(X, y, unit=rows) if repeats else evaluate(X, y, choose_from=FEATURES),
        "small leak": lambda X, y: evaluate(X, y, unit=some_rows) if repeats else evaluate(X, y, choose_from=40),
    }
    chance = {
        "dummy": lambda X, y: evaluate(X, y, model=dummy), "shuffled rows": shuffled_rows(evaluate),
        **({"same, no IDs": shuffled_rows(lambda X, y: evaluate(X, y, unit=rows))} if repeats else {}), "sound pipeline": evaluate,
    }
    return checked, chance


def shuffled_rows(score):
    """`score` on rows of X that no longer belong to their label. The order depends only on y, so it is the same on every run."""
    def shuffled(X, y):
        order = np.random.default_rng(crc32(np.unique(y, return_inverse=True)[1].tobytes())).permutation(len(y))
        return score(X[order], y)

    return shuffled


def one_score(function, position, memory):
    """One of the scores of `function`, which runs once for each set of labels."""
    def score(X, y):
        key = y.tobytes()
        if key not in memory:
            memory[key] = function(X, y)
        return memory[key][position]

    return score


def table_and_rng(cases, repeats, table):
    rng = np.random.default_rng([4100, table, repeats, 0 if cases is None else round(100 * cases)])
    return *make_table(rng, cases, repeats), rng


def try_table(cases, repeats, table):
    """For each pipeline, baseline and score: whether the audit flags it, and how far above the baseline it is."""
    warnings.simplefilter("ignore")
    X, y, person, rng = table_and_rng(cases, repeats, table)
    scores = NUMBER_SCORES if cases is None else CLASS_SCORES
    checked, chance = pipelines(person, scores, rng)
    memories = {name: {} for name in (*checked, *chance)} | {"sound pipeline": {}}
    found = {}
    for (which, pipeline), (level, baseline), (position, score) in product(checked.items(), chance.items(), enumerate(scores)):
        result = audit(one_score(pipeline, position, memories[which]), X, y, groups=person, seed=[4200, table],
                       chance=one_score(baseline, position, memories[level]))
        found[score, which, level] = result.flagged, result.below_chance, result.inflation
    return found


def try_folds(cases, repeats, table):
    """The same for the sound pipeline alone, against itself with the same or another number of folds."""
    warnings.simplefilter("ignore")
    X, y, person, rng = table_and_rng(cases, repeats, table)
    scores = NUMBER_SCORES if cases is None else CLASS_SCORES
    sound = {count: pipelines(person, scores, rng, count)[0]["sound"] for count in (5, 10)}
    audited, trusted = {5: {}, 10: {}}, {5: {}, 10: {}}  # apart, so that the two never share their folds
    found = {}
    for (ours, theirs), (position, score) in product(FOLD_PAIRS, enumerate(scores)):
        result = audit(one_score(sound[ours], position, audited[ours]), X, y, groups=person, seed=[4200, table],
                       chance=one_score(sound[theirs], position, trusted[theirs]))
        found[score, "sound", f"{ours} against {theirs}"] = result.lower_bound > result.chance, result.below_chance, result.inflation
    return found


def main():
    arguments = sys.argv[1:]
    other_folds = arguments[:1] == ["folds"]
    workers = int(arguments[other_folds]) if len(arguments) > other_folds else 5
    try_one, saved = (try_folds, SAVED_FOLDS) if other_folds else (try_table, SAVED)
    lines = [f"deadsalmon {__version__}. Audits flagged of {TABLES} tables, and the average excess over the baseline.",
             "Sound pipelines should be flagged about 10 times. 95% intervals of these rates: " + ", ".join(
                 "{} is {:.0%} to {:.0%}".format(count, *binomtest(count, TABLES).proportion_ci(method="wilson"))
                 for count in (0, 10, 20, 50, 100, 150, 200) if count <= TABLES),
             "A star: the audit warned in most tables that the scores are clearly below the baseline."]
    if other_folds:
        lines += ["Command: python experiments/other_scores.py folds",
                  "Settings: 20 shuffles. Tables without signal, 150 rows and 200 columns: 50 people with 3 rows each, or 150 people with one.",
                  "Both sides are the same sound pipeline, so every flag is a false alarm. Only the number of folds differs: "
                  "\"10 against 5\" is",
                  "an audited pipeline with 10 folds and a trusted cross-validation with 5. Each score is the average over the folds."]
    with Parallel(n_jobs=workers) as run:
        for repeats, cases in product((True, False), (0.2, 0.5, None)):
            tables = run(delayed(try_one)(cases, repeats, table) for table in range(TABLES))
            levels = list(dict.fromkeys(level for *_, level in tables[0]))
            title = f"{'Repeats' if repeats else 'Independent rows'}, {'a number' if cases is None else f'{cases:.0%} cases'}"
            block = ["", f"{title:37}" + "".join(f"{level:>19}" for level in levels)]
            for score, which in dict.fromkeys(key[:2] for key in tables[0]):
                cells = []
                for level in levels:
                    flagged, below, excess = np.array([table[score, which, level] for table in tables], dtype=float).T
                    cells.append(f"{flagged.sum():9.0f} ({excess.mean():+.3f}){'*' if below.mean() > 0.5 else ' '}")
                block.append(f"  {score:25}{which:10}" + "".join(cells))
            print("\n".join(block), flush=True)
            lines += block
    saved.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
