"""Why does row shuffling score above 0.5 when patients overlap across folds?

Hypothesis: StratifiedKFold with a fixed random_state sends the k-th row of each class to a
fixed fold. Rows are sorted by patient, so whether two visits of one patient land in different
folds depends on whether they share a label. Visits split across train and test would then
agree more (or less) often than chance, by an amount set by the seed.
"""

import numpy as np
from joblib import Parallel, delayed
from kill_test import cv_auc, make_data
from sklearn.model_selection import StratifiedKFold

PATIENT = np.repeat(np.arange(40), 4)
PAIRS = np.array([(i, j) for i in range(160) for j in range(i + 1, 160) if PATIENT[i] == PATIENT[j]])


def folds(y, state):
    fold = np.empty(len(y), int)
    for k, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=state).split(y, y)):
        fold[test] = k
    return fold


def excess_agreement(state, n=3000):
    """P(same label | same patient, different folds) - 0.5 under row shuffling. No model involved."""
    rng = np.random.default_rng(0)
    state = np.random.RandomState(0) if state == "varies" else state
    same = total = 0
    for _ in range(n):
        y = rng.permutation(np.repeat([0, 1], 80))
        f = folds(y, state)
        split = f[PAIRS[:, 0]] != f[PAIRS[:, 1]]
        same += np.sum(y[PAIRS[split, 0]] == y[PAIRS[split, 1]])
        total += split.sum()
    return same / total - 0.5


def null_auc(state, seed, n=20):
    d, rng = make_data(5000 + seed), np.random.default_rng(seed)
    state = np.random.RandomState(seed) if state == "varies" else state
    splitter = StratifiedKFold(5, shuffle=True, random_state=state)
    scores = []
    for _ in range(n):
        y = rng.permutation(d.y)
        scores.append(cv_auc(d.X, y, splitter.split(d.X, y), select=True))
    return np.mean(scores)


if __name__ == "__main__":
    with Parallel(n_jobs=6) as run:
        states = [*range(12), "varies"]
        excess = dict(zip(states, run(delayed(excess_agreement)(s) for s in states)))
        print("excess same-label rate:", {s: round(e, 4) for s, e in excess.items()})
        fixed = sorted(range(12), key=excess.get)
        chosen = [fixed[0], 0, fixed[-1], "varies"]
        auc = run(delayed(null_auc)(s, seed) for s in chosen for seed in range(60))
        for s, a in zip(chosen, np.reshape(auc, (len(chosen), -1))):
            print(f"random_state={s!s:7} excess {excess[s]:+.4f}  null AUC {a.mean():.4f} +/- {a.std(ddof=1) / len(a) ** 0.5:.4f}")
