"""Run a whole ML pipeline on data with no signal and see whether it finds some."""

import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy import stats

from .groups import find_groups


def shuffle_labels(y, rng: np.random.Generator, groups=None, strata=None, order=None) -> np.ndarray:
    """Return a shuffled copy of `y`.

    groups: rows sharing a value (a patient, say) move together and keep one label.
    strata: labels only move between units in the same stratum (a batch or site).
    order: time or position. Labels are rotated along it instead of shuffled, so episodes stay in one piece.
        With `groups`, each group is a series of its own and its labels may vary.
        The end of a series is joined to its start, so one false change of label can appear there.
        If the labels are periodic (day and night, weekends) or have only a few episodes, moved labels still line
        up with the real ones, so real signal can look like inflation.
    """
    y = np.asarray(y)
    _check_rows(len(y), groups=groups, strata=strata, order=order)
    return _shuffle(y, rng, groups, strata, order)


def _shuffle(y, rng, groups, strata, order):
    if order is not None:
        if strata is not None:
            raise ValueError("order cannot be combined with strata")
        return _rotate(y, rng, np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups), np.asarray(order))
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    strata = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)

    _, first_row, unit = np.unique(groups, return_index=True, return_inverse=True)
    unit_label, unit_stratum = y[first_row], strata[first_row]
    if not np.array_equal(unit_label[unit], y):
        example = groups[np.flatnonzero(unit_label[unit] != y)[0]] if y.ndim == 1 else "the first"
        raise ValueError(
            f"labels vary within a group, or are missing (see group {example}), so groups cannot be shuffled as units. "
            'If the groups are your own guess, groups="inferred" splits groups that mix labels. If the label really '
            "changes within an individual, this audit cannot check for overlap: keep each individual in one fold")
    if not np.array_equal(unit_stratum[unit], strata):
        raise ValueError("a group belongs to more than one stratum")

    shuffled = unit_label.copy()
    for stratum in np.unique(unit_stratum):
        members = np.flatnonzero(unit_stratum == stratum)
        shuffled[members] = unit_label[rng.permutation(members)]
    return shuffled[unit]


def _check_rows(n, **columns):
    """Refuse groups, strata or order without exactly one value per row."""
    for name, values in columns.items():
        if values is None:
            continue
        if np.shape(values) != (n,):
            raise ValueError(f"{name} must have one value per row: expected {n} values, got shape {np.shape(values)}")
        array = np.asarray(values)
        if array.dtype.kind in "OSU":  # a list with a gap becomes the text "nan" as an array, so look at the values themselves
            missing = any(value is None or str(value) in ("<NA>", "NaT") or value != value for value in values)
        else:
            missing = (array != array).any()
        if missing:
            raise ValueError(f"{name} has missing values. Drop those rows, or give each unknown one its own value")


def _rotate(y, rng, series, order):
    """Move each series' labels along by 10% to 90% of its length, so they no longer line up with the features."""
    rotated = y.copy()
    for name in np.unique(series):
        rows = np.flatnonzero(series == name)
        n = len(rows)
        if n < 10:
            raise ValueError("each series needs at least 10 rows to rotate its labels")
        rows = rows[np.argsort(order[rows], kind="stable")]
        rotated[rows] = np.roll(y[rows], rng.integers(-(-n // 10), 9 * n // 10 + 1), axis=0)
    return rotated


@dataclass(frozen=True, eq=False)
class AuditResult:
    """What `audit` found. `print(result)` says it in words."""

    real_score: float
    """The pipeline's score on the labels as given."""
    null_scores: np.ndarray
    """Its scores on shuffled labels, one per shuffle."""
    chance: float
    """The fixed chance level, or the baseline function's mean score on the same null data."""
    lower_bound: float
    """One-sided lower confidence bound on the pipeline's mean score on null data."""
    inferred_groups: bool = False
    """True when the groups were guessed. No flag then does not clear the pipeline."""
    min_inflation: float = 0.0
    """How far above chance the lower bound must be for a flag."""
    may_miss_repeats: bool = False
    """True when groups were guessed, or when rows were shuffled one by one although they may be repeats."""

    @property
    def inflation(self):
        """How far above chance the pipeline scores when there is nothing to find."""
        return float(self.null_scores.mean() - self.chance)

    @property
    def flagged(self) -> bool:
        """The pipeline finds signal where there is none. A sound one is flagged in about `alpha` of audits."""
        return self.lower_bound > self.chance + self.min_inflation

    @property
    def upper_bound(self) -> float:
        """One-sided upper confidence bound on the mean score on null data, as far from the mean as `lower_bound`."""
        return float(2 * self.null_scores.mean() - self.lower_bound)

    @property
    def verdict(self) -> str:
        """"inflated", "no inflation found", or "cannot tell" when repeats could hide a leak from this audit.

        With `min_inflation`, a clear but smaller excess is "slightly above chance".
        """
        if self.flagged:
            return "inflated"
        if self.lower_bound > self.chance:
            return "slightly above chance"
        return "cannot tell" if self.may_miss_repeats else "no inflation found"

    @property
    def p_value(self) -> float:
        """Permutation p-value of the real score against the null scores: is there signal beyond the inflation?

        It cannot be smaller than 1 / (1 + number of shuffles). With `order`, one short series has few different
        rotations, so very small values mean nothing.
        """
        exceed = int(np.sum(self.null_scores >= self.real_score))
        return (1 + exceed) / (1 + len(self.null_scores))

    def __str__(self):
        lines = [
            f"{self.verdict}: {self.null_scores.mean():.3f} on average over {len(self.null_scores)} shuffles, "
            f"where chance is {self.chance:.3f}. Real labels: {self.real_score:.3f} (p = {self.p_value:.2g})."]
        if self.verdict == "slightly above chance":
            lines.append(f"The excess of {self.inflation:+.3f} is clear, but min_inflation = {self.min_inflation:g} says to ignore it.")
        elif self.verdict == "cannot tell":
            lines.append("Repeats that were not grouped would hide a leak. Pass the real groups to find out.")
        elif not self.flagged:
            lines.append(self.in_doubt())
        return "\n".join(lines)

    def in_doubt(self) -> str:
        """What an audit without a flag cannot rule out."""
        if self.upper_bound < self.chance:
            return f"The null scores are below chance, which can hide a leak of about {-self.inflation:.2f}."
        return f"With {len(self.null_scores)} shuffles, inflation up to {self.upper_bound - self.chance:+.3f} cannot be ruled out."


def audit(pipeline: Callable, X, y, *, groups=None, strata=None, order=None, n_null: int = 20,
          chance: float | Callable = 0.5, alpha: float = 0.05, seed=0, mapper: Callable = map,
          check_groups: bool = True, min_inflation: float = 0.0) -> AuditResult:
    """Score `pipeline(X, y)` on the real labels, then on `n_null` shuffled versions.

    `pipeline` must do everything that touched the labels: feature selection,
    tuning, model choice and cross-validation. It returns one number, and higher must mean better.
    Each call gets its own copy of X, unless X cannot be copied (an open file), and y as a numpy array.

    `groups` says which rows belong to one individual. Without it, rows are shuffled one by one, with a
    warning if many rows look like repeats or if that cannot be checked. If every row is a different individual,
    say so with `check_groups=False`.
    `groups="inferred"` uses the guess from `find_groups`. It can expose a leak but cannot rule one out. If the
    pipeline was itself built on that guess, the audit is blind to leaks between rows that the guess missed.

    With `strata`, scores above chance can come from the strata predicting the label
    (batch confounding) as well as from leakage.

    `order` is for time series: labels are rotated along it, which keeps their episodes and shows leaks between
    neighbouring times. It assumes the series behaves the same way throughout, and an outcome that is neither
    periodic nor made of a few long episodes: otherwise real signal can look like inflation.

    `chance` is the score expected without signal. The default, 0.5, is only right for ROC AUC and balanced
    accuracy. For other scores, pass a function `baseline(X, y)`, such as the same cross-validation with a model
    that ignores the features. It is scored on the same shuffled labels. For accuracy its folds must keep the
    class shares equal (StratifiedKFold, StratifiedGroupKFold), or the baseline lands too low and sound
    pipelines are flagged.

    `n_null` is the number of shuffles. Use at least 5, and at least 19 if you want `p_value` to reach 0.05.

    `alpha` is how often a sound pipeline may be flagged by chance.

    `seed` picks the shuffles. Do not make folds in the pipeline from the same number with numpy, because the
    first shuffle can then line up with the folds.

    `min_inflation` is the excess over chance you are willing to ignore. A pipeline whose folds never change can sit
    a little above chance on one dataset without any leak, and enough shuffles will flag that. Use about 0.02
    with 100 shuffles or more, or let the folds change between calls. With `order` and slow changes, even 0.02 can be
    too little.

    `mapper` runs the null scores; pass an executor's `map` to run them in parallel. With processes, `pipeline`
    and a `chance` function must be defined at the top level of a file.
    """
    if n_null < 2:
        raise ValueError("n_null must be at least 2")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, such as 0.05")
    if not min_inflation >= 0:
        raise ValueError("min_inflation cannot be negative")
    if isinstance(chance, str):
        raise ValueError(f"chance={chance!r}: pass a number, or a function that scores a baseline model on (X, y)")
    y = np.asarray(y)
    inferred = may_miss_repeats = isinstance(groups, str)
    if inferred:
        if groups != "inferred":
            raise ValueError('groups must be one value per row, or "inferred"')
        groups = infer_units(X, y, strata)
    elif groups is None and order is None and check_groups:
        may_miss_repeats = _warn_if_repeated(X)

    # Shuffled first, because that checks the groups, strata and order before any slow pipeline run.
    _check_rows(len(y), groups=groups, strata=strata, order=order)
    rng = np.random.default_rng(seed)
    shuffles = [_shuffle(y, rng, groups, strata, order) for _ in range(n_null)]
    _check_labels_can_move(y, groups, strata, order)
    if order is not None:
        _warn_if_still_alike(y, shuffles)

    real_score = _score(pipeline, X, y)
    if not np.isfinite(real_score):
        raise ValueError("the pipeline gave a non-finite score on the real labels")
    null_scores = np.array(list(mapper(partial(_score, pipeline, X), shuffles)))
    if callable(chance):
        baseline = np.array(list(mapper(partial(_score, chance, X), shuffles)))
    else:
        baseline = np.full(n_null, float(chance))
    failed = int(np.sum(~np.isfinite(null_scores + baseline)))
    if failed:
        raise ValueError(
            f"the pipeline or baseline gave a non-finite score on {failed} of {n_null} shuffles. A shuffle can leave a "
            "fold with only one class when groups differ in size: use fewer folds, or a score that copes with that")

    gain = null_scores - baseline
    standard_error = gain.std(ddof=1) / np.sqrt(n_null)
    level = float(baseline.mean())
    lower_bound = level + gain.mean() - stats.t.ppf(1 - alpha, n_null - 1) * standard_error
    if not callable(chance) and gain.mean() + stats.t.ppf(0.999, n_null - 1) * standard_error < 0:
        warnings.warn(
            f"null scores average {null_scores.mean():.3f}, clearly below chance ({level:g}). Pooling predictions "
            "across folds can do this to an AUC, and it can hide a leak of similar size. If the score is not an "
            "AUC, pass a baseline function as `chance`.", stacklevel=2)
    return AuditResult(real_score, null_scores, level, float(lower_bound), inferred, min_inflation, may_miss_repeats)


def _score(function, X, y):
    """One call on fresh copies, so a pipeline that edits its data cannot affect the next call."""
    try:
        X = deepcopy(X)
    except Exception:  # such as an open file, which the pipeline then gets as it is
        pass
    score = function(X, y.copy("K"))
    if np.prod(np.shape(score)) != 1:
        raise ValueError(f"the pipeline must return one number, but returned {np.shape(score)}. Is a .mean() missing?")
    return float(score if np.shape(score) == () else np.ravel(score)[0])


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
    """Warn, and return True, when shuffling row by row could hide a leak."""
    try:
        found = find_groups(X)
    except (IndexError, TypeError, ValueError):  # not a table of numbers
        found = None
    if found is None or not found.checked:
        warnings.warn(
            "deadsalmon could not look for repeats in this data: it needs a table with 20 to 5,000 rows and at least 20 "
            "numeric columns that vary. Pass `groups` if some rows come from the same individual, or check_groups=False "
            "if every row is a different one", stacklevel=3)
        return True
    if found.suspicious:
        warnings.warn(
            f"{found.linked:.0%} of rows look like repeats of another row, for example several samples from one "
            "person, or rows from one batch, tissue or cell type. Shuffling rows one by one hides the leak this can cause. Pass `groups`, "
            'or try groups="inferred" for a rough check.', stacklevel=3)
    return found.suspicious


def _warn_if_still_alike(y, shuffles):
    """Rotated labels that line up with the real ones carry real signal into the null."""
    if y.ndim > 1 or len(y) < 30:  # short series look alike by chance
        return
    values, codes = np.unique(y, return_inverse=True)
    alike = np.mean([abs(np.corrcoef(codes, np.searchsorted(values, labels))[0, 1]) for labels in shuffles])
    if alike > 0.3:
        warnings.warn(
            f"rotated outcomes still resemble the real ones (average correlation {alike:.2f}), because the outcome is "
            "periodic, has only a few episodes, or differs in level between the series. Genuine signal can then look "
            "like inflation", stacklevel=3)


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
