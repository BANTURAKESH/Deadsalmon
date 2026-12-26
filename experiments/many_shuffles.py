"""How often is a sound pipeline flagged as the number of shuffles grows? It should stay near 5%.

    python experiments/many_shuffles.py [WORKERS]

With one fixed split, a pipeline can sit slightly above or below 0.5 on a given dataset without any leak. More
shuffles measure that offset more precisely, so in the end they flag the datasets where it is above. `min_inflation` ignores offsets below a size you choose.
"""

import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deadsalmon import __version__, audit  # noqa: E402

PEOPLE, SAMPLES, FEATURES, FOLDS = 40, 4, 20, 5
PERSON = np.repeat(np.arange(PEOPLE), SAMPLES)
SHUFFLES, TABLES = (20, 100, 400, 1600), 600


def person_folds(y, rng):
    """Whole people go to folds, with both outcomes spread evenly, as StratifiedGroupKFold(shuffle=True) aims to do."""
    label, fold = y[::SAMPLES], np.empty(PEOPLE, dtype=int)
    for value in (0, 1):
        people = np.flatnonzero(label == value)
        fold[rng.permutation(people)] = np.arange(len(people)) % FOLDS
    return fold[PERSON]


def grouped_auc(X, y, rng):
    """Cross-validated AUC of the simplest linear model: the difference between the two class means."""
    fold, aucs = person_folds(y, rng), []
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        score = X[test] @ (X[train & (y == 1)].mean(axis=0) - X[train & (y == 0)].mean(axis=0))
        aucs.append(np.mean(score[y[test] == 1][:, None] > score[y[test] == 0]))
    return np.mean(aucs)


def flags(seed, fixed):
    """Whether one table without signal is flagged for each number of shuffles, without and with a margin."""
    warnings.simplefilter("ignore")  # some tables sit below 0.5, which is the same offset in the other direction
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(PERSON), FEATURES)) + rng.normal(size=(PEOPLE, FEATURES))[PERSON]
    y = (np.arange(PEOPLE) % 2)[PERSON]
    scores = []

    def pipeline(X, y):
        return grouped_auc(X, y, np.random.default_rng(0) if fixed else rng)

    def remembered(score, labels):
        """The first shuffles are the same for every n_null, so each is scored once."""
        scores.extend(score(y) for y in labels[len(scores):])
        return scores[:len(labels)]

    results = [audit(pipeline, X, y, groups=PERSON, n_null=n, mapper=remembered) for n in SHUFFLES]
    return [(result.flagged, replace(result, min_inflation=0.02).flagged) for result in results]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"deadsalmon {__version__}. {TABLES} tables without signal, sound pipeline. Rates are uncertain by up to 4 points.")
    with Parallel(n_jobs=workers) as run:
        for fixed in (True, False):
            found = np.sum(run(delayed(flags)(seed, fixed) for seed in range(TABLES)), axis=0)
            for n, (plain, margin) in zip(SHUFFLES, found):
                print(f"{'one fixed split' if fixed else 'changing splits'}  {n:4} shuffles  flagged {plain:3} ({plain / TABLES:.1%})"
                      f"  with min_inflation=0.02 {margin:3} ({margin / TABLES:.1%})", flush=True)


if __name__ == "__main__":
    main()
