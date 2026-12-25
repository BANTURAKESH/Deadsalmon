"""Run a whole ML pipeline on data with no signal and see whether it finds some."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .groups import find_groups


def shuffle_labels(y, rng, groups=None, strata=None, order=None):
    """Return a shuffled copy of `y`.

    groups: rows sharing a value (a patient, say) move together and keep one label.
    strata: labels only move between units in the same stratum (a batch or site).
    order: time or position. Labels are rotated along it instead of shuffled, so episodes stay in one piece.
        With `groups`, each group is a series of its own and its labels may vary.
        The end of a series is joined to its start, so one false change of label can appear there.
    """
    y = np.asarray(y)
    if order is not None:
        if strata is not None:
            raise ValueError("order cannot be combined with strata")
        return _rotate(y, rng, np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups), np.asarray(order))
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    strata = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)

    _, first_row, unit = np.unique(groups, return_index=True, return_inverse=True)
    unit_label, unit_stratum = y[first_row], strata[first_row]
    if not np.array_equal(unit_label[unit], y):
        raise ValueError("labels vary within a group, so groups cannot be shuffled as units")
    if not np.array_equal(unit_stratum[unit], strata):
        raise ValueError("a group belongs to more than one stratum")

    shuffled = unit_label.copy()
    for stratum in np.unique(unit_stratum):
        members = np.flatnonzero(unit_stratum == stratum)
        shuffled[members] = unit_label[rng.permutation(members)]
    return shuffled[unit]


def _rotate(y, rng, series, order):
    """Move each series' labels along by 10% to 90% of its length, so they no longer line up with the features."""
    rotated = y.copy()
    for name in np.unique(series):
        rows = np.flatnonzero(series == name)
        n = len(rows)
        if n < 10:
            raise ValueError("each series needs at least 10 rows to rotate its labels")
        rows = rows[np.argsort(order[rows], kind="stable")]
        rotated[rows] = np.roll(y[rows], rng.integers(-(-n // 10), 9 * n // 10 + 1))
    return rotated


@dataclass(frozen=True)
class AuditResult:
    real_score: float
    null_scores: np.ndarray
    chance: float
    """The fixed chance level, or the baseline function's mean score on the same null data."""
    lower_bound: float
    """One-sided lower confidence bound on the pipeline's mean score on null data."""
    inferred_groups: bool = False
    """True when the groups were guessed. A flag still means a leak, but no flag does not clear the pipeline."""
    min_inflation: float = 0.0
    """How far above chance the lower bound must be for a flag."""

    @property
    def inflation(self):
        """How far above chance the pipeline scores when there is nothing to find."""
        return float(self.null_scores.mean() - self.chance)

    @property
    def flagged(self):
        return self.lower_bound > self.chance + self.min_inflation

    @property
    def p_value(self):
        """Permutation p-value of the real score against the null scores."""
        exceed = int(np.sum(self.null_scores >= self.real_score))
        return (1 + exceed) / (1 + len(self.null_scores))


def audit(pipeline, X, y, *, groups=None, strata=None, order=None, n_null=20, chance=0.5, alpha=0.05,
          seed=0, mapper=map, check_groups=True, min_inflation=0.0):
    """Score `pipeline(X, y)` on the real labels, then on `n_null` shuffled versions.

    `pipeline` must do everything that touched the labels: feature selection,
    tuning, model choice and cross-validation. Higher scores must mean better.

    `groups` says which rows belong to one individual. Without it, rows are shuffled one by one, and a
    warning is given if many rows look like repeats (`check_groups=False` switches that off).
    `groups="inferred"` uses the guess from `find_groups`. It can expose a leak but cannot rule one out.

    With `strata`, scores above chance can come from the strata predicting the label
    (batch confounding) as well as from leakage.

    `order` is for time series: labels are rotated along it, which keeps their episodes and shows leaks between
    neighbouring times. It assumes the series behaves the same way throughout.

    `chance` is the score expected without signal: 0.5 for ROC AUC. For other scores, pass a function
    `baseline(X, y)`, such as the same cross-validation with a model that ignores the features. It is
    scored on the same shuffled labels.

    `min_inflation` is the excess over chance you are willing to ignore. A pipeline whose folds never change can sit
    a little above chance on one dataset without any leak, and enough shuffles will flag that. Use about 0.02
    with 100 shuffles or more, or let the folds change between calls.

    `mapper` runs the null scores; pass an executor's `map` to run them in parallel.
    """
    if n_null < 2:
        raise ValueError("n_null must be at least 2")
    if min_inflation < 0:
        raise ValueError("min_inflation cannot be negative")
    if isinstance(chance, str):
        raise ValueError(f"chance={chance!r}: pass a number, or a function that scores a baseline model on (X, y)")
    y = np.asarray(y)
    inferred = isinstance(groups, str)
    if inferred:
        if groups != "inferred":
            raise ValueError('groups must be one value per row, or "inferred"')
        groups = infer_units(X, y, strata)
    elif groups is None and order is None and check_groups:
        _warn_if_repeated(X)

    # Shuffled first, because that checks the groups, strata and order before any slow pipeline run.
    rng = np.random.default_rng(seed)
    shuffles = [shuffle_labels(y, rng, groups, strata, order) for _ in range(n_null)]
    _check_labels_can_move(y, groups, strata, order)

    real_score = float(pipeline(X, y))
    null_scores = np.array(list(mapper(lambda labels: pipeline(X, labels), shuffles)), dtype=float)
    if callable(chance):
        baseline = np.array(list(mapper(lambda labels: chance(X, labels), shuffles)), dtype=float)
    else:
        baseline = np.full(n_null, float(chance))
    if not np.isfinite([real_score, *null_scores, *baseline]).all():
        raise ValueError("pipeline or baseline returned a non-finite score")

    gain = null_scores - baseline
    standard_error = gain.std(ddof=1) / np.sqrt(n_null)
    level = float(baseline.mean())
    lower_bound = level + gain.mean() - stats.t.ppf(1 - alpha, n_null - 1) * standard_error
    if not callable(chance) and gain.mean() + stats.t.ppf(0.999, n_null - 1) * standard_error < 0:
        warnings.warn(
            f"null scores average {null_scores.mean():.3f}, clearly below chance ({level:g}). Pooling predictions "
            "across folds can do this to an AUC, and it can hide a leak of similar size. If the score is not an "
            "AUC, pass a baseline function as `chance`.", stacklevel=2)
    return AuditResult(real_score, null_scores, level, float(lower_bound), inferred, min_inflation)


def infer_units(X, y, strata=None):
    """Guessed groups that can be shuffled: a guess that mixes labels or strata is split."""
    found = find_groups(X)
    if not found.suspicious:
        reason = "found no repeats" if found.checked else "could not check this table and assumed no repeats"
        warnings.warn(f"deadsalmon {reason}, so rows are shuffled one by one", stacklevel=3)
    keys = [found.groups, y] if strata is None else [found.groups, y, strata]
    codes = np.stack([np.unique(np.asarray(key), return_inverse=True)[1] for key in keys])
    units = np.unique(codes, axis=1, return_inverse=True)[1].ravel()
    varies = "y" if strata is None else "y or the stratum"
    alone = _repeats_left_alone(found.groups, units)
    if found.suspicious and len(np.unique(units)) == len(y):
        warnings.warn(
            f"{varies} varies within the guessed groups, so rows are shuffled one by one and leaks from repeat "
            "samples cannot be checked", stacklevel=3)
    elif found.suspicious and alone:
        warnings.warn(
            f"{alone:.0%} of rows look like repeats but are shuffled one by one, because {varies} varies within "
            "their guessed group. A leak between them can be missed", stacklevel=3)
    return units


def _repeats_left_alone(guessed, units):
    """Share of rows that were guessed to have repeats but no longer move with any other row."""
    def size(names):
        _, unit, count = np.unique(names, return_inverse=True, return_counts=True)
        return count[unit.ravel()]

    return float(np.mean((size(guessed) > 1) & (size(units) == 1)))


def _warn_if_repeated(X):
    try:
        found = find_groups(X)
    except (TypeError, ValueError):  # not a table of numbers, so there is nothing to compare
        return
    if found.suspicious:
        warnings.warn(
            f"{found.linked:.0%} of rows look like repeats of another row, for example several samples from one "
            "person, or a small batch. Shuffling rows one by one hides the leak this can cause. Pass `groups`, "
            'or try groups="inferred" for a rough check.', stacklevel=3)


def _check_labels_can_move(y, groups, strata, order):
    """A stratum, or with `order` a series, whose labels are all the same comes out unchanged."""
    if order is None:
        within, one, several, moving = strata, "stratum", "strata", "Shuffling"
    else:
        within, one, several, moving = groups, "series", "series", "Rotating"
    within = np.zeros(len(y), dtype=int) if within is None else np.asarray(within)
    stuck = np.zeros(len(y), dtype=bool)
    for name in np.unique(within):
        rows = within == name
        stuck[rows] = len(np.unique(y[rows])) == 1
    if stuck.all():
        raise ValueError(f"no label can move: every row in each {one} has the same label")
    if stuck.any():
        warnings.warn(
            f"{stuck.mean():.0%} of rows are in {several} where every label is the same. {moving} leaves them "
            f"unchanged, so scores above chance may come from the {several}.", stacklevel=3)
