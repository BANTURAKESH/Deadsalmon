"""Run a whole ML pipeline on data with no signal and see whether it finds some."""

import re
import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy import sparse, stats

from .groups import find_groups

SORTABLE_DATE = r"\d{4}-\d\d(-\d\d([T ]\d\d(:\d\d(:\d\d([.,]\d+)?)?)?(Z|[+-]\d\d:?\d\d)?)?)?"
"""Dates that sort in the order of time even as text, such as 2024-01-31 or 2024-01-31T09:30."""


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
            f"labels vary within a group (see group {example}), so groups cannot be shuffled as units. "
            'If the groups are your own guess, groups="inferred" splits groups that mix labels. If the label really '
            "changes within an individual, such as before and after treatment, pass the individual as `strata`, with check_groups=False")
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
        # A list with a gap becomes the text "nan" as an array, so look at the values themselves.
        if np.any(_missing(values if array.dtype.kind in "OSU" else array)):
            raise ValueError(f"{name} has missing values. Drop those rows, or give each unknown one its own value")
        if name == "order" and not _sorts_by_time(array):
            raise ValueError('order holds text, which sorts wrongly for dates like 31/01/2024 and numbers like "10". '
                             "Pass numbers, dates, or text like 2024-01-31")
        try:
            np.unique(array)
        except TypeError:
            raise ValueError(f"{name} mixes text and numbers. Convert it first, for example with .astype(str)") from None


def _sorts_by_time(order):
    """Numbers and dates do. Text only does when it is written like 2024-01-31."""
    return order.dtype.kind not in "OSU" or all(
        re.fullmatch(SORTABLE_DATE, str(value)) for value in order if isinstance(value, (str, bytes)))


def _missing(values):
    """Which values are missing: None, nan, NaT or pandas' NA."""
    if isinstance(values, np.ndarray) and values.dtype.kind not in "OSU":
        return values != values
    return np.array([value is None or str(value) in ("<NA>", "NaT") or bool(value != value) for value in values], dtype=bool)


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
    """The smallest average excess over chance that counts."""
    may_miss_repeats: bool = False
    """True when nobody said which rows belong together: no `groups`, or guessed ones."""
    may_show_signal: bool = False
    """True when shuffled labels can still carry some of the real ones. A flag then can come from real signal."""
    below_chance: bool = False
    """True when the null scores are clearly below chance, which can hide a leak."""
    same_as_baseline: bool = False
    """True when a baseline function gave exactly the pipeline's null scores."""
    ahead: int = 0
    """In how many shuffles the pipeline scored above chance, or above the baseline function."""

    @property
    def inflation(self) -> float:
        """How far above chance the pipeline scores when there is nothing to find."""
        return float(self.null_scores.mean() - self.chance)

    @property
    def _above_chance(self) -> bool:
        return bool(self.lower_bound - self.chance > _rounding(self.null_scores, self.chance))

    @property
    def flagged(self) -> bool:
        """Null scores are clearly above chance, and by at least `min_inflation` on average.

        A sound pipeline is flagged in about `alpha` of audits.
        """
        return self._above_chance and self.inflation >= self.min_inflation

    @property
    def upper_bound(self) -> float:
        """One-sided upper confidence bound on the mean score on null data, as far from the mean as `lower_bound`.

        It only counts shuffles. Repeats that were not passed as `groups` can hide far more.
        """
        return float(2 * self.null_scores.mean() - self.lower_bound)

    @property
    def verdict(self) -> str:
        """"inflated", "slightly above chance", "cannot tell" or "no inflation found". `reasons` explains it."""
        if self.flagged:
            return "cannot tell" if self.may_show_signal or self._ignores_labels else "inflated"
        if self._above_chance:
            return "slightly above chance"
        doubt = self.may_miss_repeats or self.below_chance or self.same_as_baseline or self._often_ahead
        return "cannot tell" if doubt else "no inflation found"

    @property
    def _often_ahead(self) -> bool:
        """Above chance in more shuffles than luck explains, whatever the average says."""
        return bool(stats.binom.sf(self.ahead - 1, len(self.null_scores), 0.5) < 0.001)

    @property
    def _unchanged(self) -> bool:
        return bool(np.all(np.abs(self.null_scores - self.real_score) <= _rounding(self.null_scores)))

    @property
    def _ignores_labels(self) -> bool:
        """Every score is the same. A total leak also does that, but then the score is perfect: 1, or an error of 0."""
        return self._unchanged and self.real_score not in (0.0, 1.0)

    @property
    def p_value(self) -> float:
        """Permutation p-value of the real score against the null scores: is there signal beyond the inflation?

        It cannot be smaller than 1 / (1 + number of shuffles). With `order`, one short series has few different
        rotations, so very small values mean nothing.
        """
        exceed = int(np.sum(self.null_scores >= self.real_score - _rounding(self.null_scores)))
        return (1 + exceed) / (1 + len(self.null_scores))

    def reasons(self) -> list[str]:
        """What the verdict rests on, and what would settle it."""
        why = []
        if self.flagged:
            if self._unchanged:
                why.append("The score did not change when the labels were shuffled. Does the pipeline use the y it is given, "
                           "or the script the input file it is given?")
            elif self.null_scores.min() <= self.real_score <= self.null_scores.max():
                why.append("The real labels score no better than shuffled ones. A leak does that when there is little signal, and so does a "
                           "mix-up: Does the pipeline use the y it is given, or the script the input file it is given?")
            if self.may_show_signal:
                why.append("The shuffled labels can still carry some of the real ones, so real signal can cause this excess as well as a "
                           "leak. To tell them apart, pass a cross-validation you trust as `chance`. "
                           f"Whether there is signal beyond the excess: p = {self.p_value:.2g}.")
            return why
        if self._above_chance:
            why.append(f"The excess of {self.inflation:+.3f} is clear, but below min_inflation = {self.min_inflation:g}, so it is ignored.")
        if self.below_chance:
            why.append(f"The null scores are clearly below chance, which can hide a leak of about {-self.inflation:.2f}.")
        if self.same_as_baseline:
            why.append("The pipeline gave exactly the same scores as the baseline. If they share their steps, they share their leaks, and those "
                       "cancel out. If you trust both, let the folds change between calls. Leave-one-out folds cannot change, so use 5 "
                       "or 10 folds in both.")
        elif self._often_ahead:
            why.append(f"The pipeline scored above chance in {self.ahead} of {len(self.null_scores)} shuffles, but the scores vary too much for a "
                       "clear average. A baseline with a few extreme scores does that, as R2 can on small folds.")
        if self.inferred_groups:
            why.append("Repeats that the guess missed would hide a leak. Pass the real `groups` to find out. If the pipeline was "
                       "built on the same guess, this audit cannot see what the guess missed.")
        elif self.may_miss_repeats:
            why.append("Nothing says which rows come from the same individual, and repeats would hide a leak. Pass `groups`, or "
                       "check_groups=False if every row is a different individual (with `order`: if all rows are one series) or the strata are the individuals.")
        if self.verdict == "no inflation found":
            most = self.upper_bound - self.chance
            why.append(
                f"The null scores lie about {-self.inflation:.3f} below chance, which can hide a leak of that size." if most < -_rounding(self.null_scores, self.chance) else
                f"With {len(self.null_scores)} shuffles, inflation up to {max(most, 0):+.3f} cannot be ruled out.")
        return why

    def __str__(self):
        return "\n".join([
            f"{self.verdict}: {self.null_scores.mean():.3f} on average over {len(self.null_scores)} shuffles, "
            f"where chance is {self.chance:.3f}. Real labels: {self.real_score:.3f} (p = {self.p_value:.2g}).", *self.reasons()])


def audit(pipeline: Callable, X, y, *, groups=None, strata=None, order=None, n_null: int = 20,
          chance: float | Callable | None = None, alpha: float = 0.05, seed=0, mapper: Callable = map,
          check_groups: bool = True, min_inflation: float = 0.0) -> AuditResult:
    """Score `pipeline(X, y)` on the real labels, then on `n_null` shuffled versions.

    `pipeline` must do everything that touched the labels: feature selection,
    tuning, model choice and cross-validation. It returns one number, and higher must mean better.
    Each call gets its own copy of X, unless X cannot be copied (an open file), and y as a numpy array.

    `groups` says which rows belong to one individual. Without it, rows are shuffled one by one, which hides leaks
    between repeats, so a pipeline is never cleared. If every row is a different individual, say so with
    `check_groups=False`. A warning says when many rows look like repeats, but weaker ones go unnoticed.
    `groups="inferred"` uses the guess from `find_groups`. It can expose a leak but cannot rule one out. If the
    pipeline was itself built on that guess, the audit is blind to leaks between rows that the guess missed.

    With `strata`, scores above chance can come from the strata predicting the label (batch confounding) as well as from
    leakage. If their shares of the outcomes differ, an excess over a fixed `chance` is therefore not called a leak. For an outcome that changes
    within an individual, such as before and after treatment, pass the individual as `strata`, with `check_groups=False`.
    That shows leaks such as feature selection before the split, and overlap only if individuals differ in how often they have the outcome.

    `order` is for time series: numbers, dates, or text like 2024-01-31. Labels are rotated along it, which keeps their
    episodes and shows leaks between neighbouring times. It assumes the series behaves the same way throughout. Rows of several
    individuals need `groups` too, one series each. Rotated labels keep daily cycles and each individual's own rate, which
    features can show, so an excess over a fixed `chance` is not called a leak. Pass a forecast you trust as `chance` for that.

    `chance` is the score expected without signal. With two classes the default is 0.5, which is right for ROC AUC
    and balanced accuracy only. A wrong level flags sound pipelines or hides leaks. For other scores, pass a function
    `baseline(X, y)`: a cross-validation you trust, that does every step inside its folds and keeps individuals together. Give it
    the same model, metric, number of folds and way of averaging as the pipeline: more folds alone raise some scores, such as average
    precision. It is scored on the same shuffled labels. Its own leaks go unseen, because they cancel out. A
    model that ignores the features is not a good baseline: it is wrong for F1 and average precision, and hides
    leaks in R2 and, with unequal classes, in accuracy.

    `n_null` is the number of shuffles. Use at least 5, and at least 19 if you want `p_value` to reach 0.05.

    `alpha` is how often a sound pipeline may be flagged by chance.

    `seed` picks the shuffles. Do not make folds in the pipeline from the same number with numpy, because the
    first shuffle can then line up with the folds.

    `min_inflation` is the smallest average excess over chance that counts. A pipeline whose folds never change can sit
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
    if callable(chance) and chance is pipeline:
        raise ValueError("chance is the pipeline itself, so its leaks would cancel out. Pass a cross-validation you trust")
    if isinstance(chance, str):
        raise ValueError(f"chance={chance!r}: pass a number, or a function that scores a baseline model on (X, y)")
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        raise ValueError(f"y has shape {y.shape}. Pass one column, such as table['outcome']")
    if unlabelled := int(np.sum(_missing(y.ravel()))):
        raise ValueError(f"{unlabelled} rows have no label. Drop them from X, y and groups first")
    may_miss_repeats = check_groups and groups is None
    inferred = isinstance(groups, str)
    if inferred:
        if groups != "inferred":
            raise ValueError('groups must be one value per row, or "inferred"')
        groups, may_miss_repeats = infer_units(X, y, strata), True
    elif may_miss_repeats and order is None:  # neighbouring times look like repeats, so a series is not searched
        _warn_if_repeated(X)

    # Shuffled first, because that checks the groups, strata and order before any slow pipeline run.
    _check_rows(len(y), groups=groups, strata=strata, order=order)
    rng = np.random.default_rng(seed)
    shuffles = [_shuffle(y, rng, groups, strata, order) for _ in range(n_null)]
    _check_labels_can_move(y, groups, strata, order)
    # A baseline function meets the same shuffled labels, so any signal they carry cancels out.
    may_show_signal = not callable(chance) and (
        order is not None or _shares_differ(y, strata, groups) or (inferred and _still_alike(y, shuffles)))
    if chance is None:
        if y.ndim > 1 or len(np.unique(y)) != 2:
            raise ValueError(
                "chance has no default unless the outcome has exactly two values. For R2, errors and most other scores, pass a function "
                "that scores a cross-validation you trust. Balanced accuracy has 1 / classes, and a one-against-the-rest AUC 0.5")
        chance = 0.5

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
            "fold with only one class when groups differ in size: use StratifiedGroupKFold (without shuffle=True before "
            "scikit-learn 1.8), fewer folds, or a score that copes with that")

    gain, rounding = null_scores - baseline, _rounding(null_scores, baseline)
    standard_error = gain.std(ddof=1) / np.sqrt(n_null)
    level = float(baseline.mean())
    lower_bound = level + gain.mean() - stats.t.ppf(1 - alpha, n_null - 1) * standard_error
    below_chance = bool(gain.mean() + stats.t.ppf(0.999, n_null - 1) * standard_error < -rounding)
    if below_chance:
        cause = (
            "This happens when lower scores are better (return errors as negative numbers) or when the pipeline overfits more "
            "than the baseline" if callable(chance) else
            "Pooling predictions across folds can do this to an AUC. If the score is not an AUC, pass a baseline function "
            "as `chance`")
        warnings.warn(
            f"null scores average {null_scores.mean():.3f}, clearly below chance ({level:.3g}), and that can hide a leak of "
            f"similar size. {cause}.", stacklevel=2)
    return AuditResult(
        real_score, null_scores, level, float(lower_bound), inferred, min_inflation, may_miss_repeats, may_show_signal, below_chance,
        same_as_baseline=callable(chance) and bool(np.all(np.abs(gain) <= rounding)),
        ahead=int(np.sum(gain > rounding)))


def _copy(X):
    """A deep copy in which sparse tables and DataFrames, also those inside lists and dicts, are copied by their own `copy`.

    A subset of an AnnData table needs that: `deepcopy` gives the whole table that it was taken from.
    """
    copied, waiting, seen = {}, [X], set()
    while waiting:
        part = waiting.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        if sparse.issparse(part) or hasattr(part, "iloc"):
            copied[id(part)] = part.copy()
        elif isinstance(part, dict):
            waiting.extend(part.values())
        elif isinstance(part, (list, tuple)):
            waiting.extend(part)
    return deepcopy(X, copied)  # which takes the parts that are already copied from here


def _score(function, X, y):
    """One call on fresh copies, so a pipeline that edits its data cannot affect the next call."""
    try:
        X = _copy(X)
    except Exception:  # such as an open file, which the pipeline then gets as it is
        pass
    score = function(X, y.copy("K"))
    if np.prod(np.shape(score)) != 1:
        raise ValueError(f"the pipeline must return one number, but returned {np.shape(score)}. Is a .mean() missing?")
    return float(score if np.shape(score) == () else np.ravel(score)[0])


def _combinations(columns):
    """A number per row, shared by the rows that agree in every column. Older numpy cannot compare whole rows of text."""
    codes = np.stack([np.unique(np.asarray(column), return_inverse=True)[1] for column in columns])
    return np.unique(codes, axis=1, return_inverse=True)[1].ravel()


def infer_units(X, y, strata=None):
    """Guessed groups that can be shuffled: a guess that mixes labels or strata is split."""
    try:
        found = find_groups(X)
    except (IndexError, TypeError, ValueError) as error:
        raise ValueError(f'groups="inferred" needs numeric columns, or a DataFrame ({error})') from None
    if not found.suspicious:
        reason = "found no repeats" if found.checked else "could not check this table and assumed no repeats"
        warnings.warn(f"deadsalmon {reason}, so rows are shuffled one by one", stacklevel=3)
    keys = [found.groups, y] if strata is None else [found.groups, y, strata]
    units = _combinations(keys)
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
    """Say so when many rows look like repeats. Without a warning, there can still be some."""
    try:
        found = find_groups(X)
    except (IndexError, TypeError, ValueError):  # not a table of numbers
        return
    if found.suspicious:
        warnings.warn(
            f"{found.linked:.0%} of rows look like repeats of another row, for example several samples from one "
            "person, or rows from one batch, tissue or cell type. Shuffling rows one by one hides the leak this can cause. "
            'Pass `groups`, or try groups="inferred" for a rough check.', stacklevel=3)


def _still_alike(y, shuffles):
    """Whether labels shuffled between guessed groups line up with the real ones, which carries real signal into the null."""
    if y.ndim > 1:
        return False
    values, codes = np.unique(y, return_inverse=True)
    alike = np.mean([abs(np.corrcoef(codes, np.searchsorted(values, labels))[0, 1]) for labels in shuffles])
    if alike <= 0.3:
        return False
    warnings.warn(
        f"shuffled outcomes still resemble the real ones (average correlation {alike:.2f}), because the guess found only a few "
        "groups. They may be the outcomes themselves. Genuine signal can then look like inflation", stacklevel=3)
    return True


def _rounding(*scores):
    """Scores that differ by less are the same score, computed in another order. Tiny scores need a tiny limit."""
    return 1e-9 * min(1.0, max(float(np.max(np.abs(each))) for each in scores))


def _shares_differ(y, strata, groups):
    """Whether some strata have an outcome more often than others. Shuffling within them keeps that, and features can show it.

    Labels move between whole groups, so each group counts once.
    """
    if strata is None:
        return False
    first = slice(None) if groups is None else np.unique(groups, return_index=True)[1]
    y = y[first]
    outcome, stratum = _combinations(y.reshape(len(y), -1).T), _combinations([np.asarray(strata)[first]])
    rows = np.zeros((stratum.max() + 1, outcome.max() + 1), dtype=int)
    np.add.at(rows, (stratum, outcome), 1)
    return bool(np.any(rows * len(y) != np.outer(rows.sum(axis=1), rows.sum(axis=0))))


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
