"""Few individuals, or very uneven ones, when the chance level comes from `trusted_cv`.

    python experiments/few_individuals_baseline.py       # a few minutes; saves results/few_individuals_baseline_VERSION.txt

Few: the tables of few_individuals.py, scored on AUC, with 10 rows per individual. `trusted_cv` picks its folds from the outcomes, so when there are few ways to
hand the outcomes out, repeated outcomes repeat their score, and 20 shuffles say less than they seem to. Since 0.3.0, `audit` calls nothing
inflated against a baseline when there are 20 ways or fewer (6 individuals or fewer).

Uneven: 40 people with 1 to 100 rows each (median about 7), scored on F1, accuracy and R2. scikit-learn's own group folds put the largest groups
first, so giving people new names hardly changes the folds. `trusted_cv` as the analysis does not have that problem.

There is no signal in any table. No limits were set: a reviewer had found both problems, and this measures them.
"""

import warnings

import few_individuals as first
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_score

from deadsalmon import __version__, audit, trusted_cv

FEW, UNEVEN, SAVED = 400, 400, first.ROOT / f"results/few_individuals_baseline_{__version__}.txt"
WAYS = ("trusted_cv", "scikit-learn, same folds", "scikit-learn, new names")


def verdict(pipeline, X, y, person, baseline, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = audit(pipeline, X, y, groups=person, chance=baseline, seed=seed)
    return found.flagged, found.verdict == "inflated"


def few(people, way, table):
    rng = np.random.default_rng([people, table, 7])
    person = np.repeat(np.arange(people), 10)
    y = person % 2
    X = rng.normal(size=(len(y), 20)) + rng.normal(size=(people, 20))[person] * 0.5
    return analyse(X, y, person, "roc_auc", LogisticRegression(), min(5, people // 2), way, rng, table)


def uneven(score, way, table):
    rng = np.random.default_rng([len(score), table, 8])
    size = np.clip(np.round(np.exp(rng.normal(2, 1.2, 40))), 1, 100).astype(int)
    person = np.repeat(np.arange(40), size)
    outcome = rng.normal(size=40) if score == "r2" else (rng.permutation(40) < 14).astype(int)
    X = rng.normal(size=(len(person), 20)) + rng.normal(size=(40, 20))[person]
    return analyse(X, outcome[person], person, score, Ridge() if score == "r2" else LogisticRegression(max_iter=500), 5, way, rng, table)


def analyse(X, y, person, score, model, folds, way, rng, table):
    splitter = (GroupKFold if score == "r2" else StratifiedGroupKFold)(folds)

    def with_scikit_learn(X, y):
        names = rng.permutation(person.max() + 1)[person] if "new" in way else person
        return cross_val_score(model, X, y, groups=names, cv=splitter, scoring=score).mean()

    baseline = trusted_cv(model, scoring=score, groups=person, folds=folds, seed=1)
    try:
        return verdict(trusted_cv(model, scoring=score, groups=person, folds=folds) if way == "trusted_cv" else with_scikit_learn, X, y, person, baseline, table)
    except ValueError:  # a fold with one class
        return False, False


def report():
    lines = [f"deadsalmon {__version__}, {FEW} tables without signal per number, 20 shuffles, chance from trusted_cv: sound analyses with a clear excess / "
             f"called inflated. About {FEW // 20} clear excesses are expected by chance.",
             f"{'table':22} " + " ".join(f"{way:>25}" for way in WAYS)]
    for name, one, choices in (("{} individuals", few, (4, 5, 6, 8, 10, 16, 30)), ("uneven, {}", uneven, ("f1", "accuracy", "r2"))):
        for choice in choices:
            cells = []
            for way in WAYS:
                found = np.sum(Parallel(4)(delayed(one)(choice, way, table) for table in range(FEW if one is few else UNEVEN)), axis=0)
                cells.append(f"{found[0]} / {found[1]}")
            lines.append(f"{name.format(choice):22} " + " ".join(f"{cell:>25}" for cell in cells))
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
