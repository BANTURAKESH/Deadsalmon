"""Run a whole ML pipeline on data with no signal and see whether it finds some."""

from __future__ import annotations

import json
import pickle
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from importlib import metadata
from io import BytesIO
from itertools import combinations
from pathlib import Path
from types import MethodType
from typing import Any, Literal, SupportsFloat

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse, stats
from scipy.special import gammaln

from .groups import _as_numpy, _numbers, copies_between, find_groups, neighbours_alike

SORTABLE_DATE = r"\d{4}-\d\d(-\d\d([T ]\d\d(:\d\d(:\d\d([.,]\d+)?)?)?(Z|[+-]\d\d:?\d\d)?)?)?"
"""Dates that sort in the order of time even as text, such as 2024-01-31 or 2024-01-31T09:30."""

FEW_ARRANGEMENTS = 20
"""With fewer ways to hand out the labels, no result can reach p = 0.05, and shuffles often repeat the real labels."""

Verdict = Literal["inflated", "slightly above chance", "cannot tell", "no inflation found"]
Scorer = Callable[[Any, np.ndarray], SupportsFloat]
"""A pipeline or a baseline: a function of (X, y) that returns one number."""


FEW = 20
"""With fewer individuals, folds that never change raise many false alarms (experiments/few_individuals.py)."""

SINGLE_ROWS = "trusted_cv of single rows"

POOLED = ("Then pass trusted_cv(..., pooled=True, folds=N) as `chance`, with the folds of your analysis: N is the number of individuals if you leave out one at a "
          "time, and KFold and GroupKFold need balanced=False")
"""The baseline for one AUC of the predictions of all folds together (experiments/pooled_auc.py)."""

SLOW_FORECAST = "If features and outcome change slowly, sound forecasts are flagged too often, and more shuffles do not settle it."
"""Why an excess along time is weaker evidence than it looks (experiments/slow_series.py)."""

SLOW = "If the outcome changes slowly along the order, or a single series has fewer than about 60 rows, p is somewhat too small."
"""What a p-value along time cannot promise (experiments/time_p_values.py and time_p_values_short.py)."""


def shuffle_labels(y: ArrayLike, rng: np.random.Generator | int, groups: ArrayLike | None = None, strata: ArrayLike | None = None,
                   order: ArrayLike | None = None) -> np.ndarray:
    """Return a shuffled copy of `y`.

    rng: a numpy random generator, or a number to start one.
    groups: rows sharing a value (a patient, say) move together and keep one label.
    strata: labels only move between units in the same stratum (a batch or site).
    order: time or position. Labels are rotated along it instead of shuffled, so episodes stay in one piece.
        With `groups`, each group is a series of its own and its labels may vary.
        The end of a series is joined to its start, so one false change of label can appear there.
        If the labels are periodic (day and night, weekends) or have only a few episodes, moved labels still line
        up with the real ones, so real signal can look like inflation.
    """
    _check_same_order({"y": y, "groups": groups, "strata": strata, "order": order})
    y, groups, strata, order = _checked_labels(y), _as_numpy(groups), _as_numpy(strata), _as_numpy(order)
    _check_rows(len(y), groups=groups, strata=strata, order=order)
    return _shuffle(y, np.random.default_rng(rng), groups, strata, order)


def _shuffle(y: np.ndarray, rng: np.random.Generator, groups: Any, strata: Any, order: Any) -> np.ndarray:
    if order is not None:
        if strata is not None:
            raise ValueError("order cannot be combined with strata. For a few visits per person, pass the person as `strata`, with check_groups=False, and no order. If the outcome does not change within a person, pass the person as `groups` instead")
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
    return np.asarray(shuffled[unit])


def _check_rows(n: int, **columns: Any) -> None:
    """Refuse groups, strata or order without exactly one value per row."""
    for name, values in columns.items():
        if values is None:
            continue
        if np.shape(values) != (n,):
            raise ValueError(f"{name} must have one value per row: expected {n} values, got shape {np.shape(values)}")
        array = np.asarray(values)
        # A list with a gap becomes the text "nan" as an array, so look at the values themselves.
        if np.any(_missing(values if array.dtype.kind in "OSUT" else array)):
            raise ValueError(f"{name} has missing values. Drop those rows, or give each unknown one its own value")
        if name == "order" and not _sorts_by_time(array):
            raise ValueError('order holds text, which sorts wrongly for dates like 31/01/2024 and numbers like "10". '
                             "Pass numbers, dates, or text like 2024-01-31, with all times in one zone, such as UTC")
        try:
            np.unique(array)
        except TypeError:
            raise ValueError(f"{name} mixes text and numbers. Convert it first, for example with .astype(str)") from None


def _check_same_order(inputs: dict[str, Any]) -> None:
    """Refuse pandas and AnnData inputs that name the same rows in another order. Rows are matched by their place, so outcomes would belong to other rows."""
    with_x = inputs.get("X") is not None
    if isinstance(inputs.get("X"), dict):  # which can hold tables about something else, such as the genes
        about_rows = {f'X["{key}"]': table for key, table in inputs["X"].items() if (names := _row_names(table)) is not None and (len(names),) == np.shape(inputs["y"])[:1]}
        inputs = {**about_rows, **{name: each for name, each in inputs.items() if name != "X"}}
    named = {name: names for name, each in inputs.items() if (names := _row_names(each)) is not None}
    for (one, first), (other, second) in combinations(named.items(), 2):
        matched = _in_another_order(first, second)
        if not matched:
            continue
        keep = f"pass {other}.to_numpy()" if hasattr(inputs[other], "to_numpy") else "give both the same names"
        unique = first.is_unique and second.is_unique
        says = f"{other} names the same rows as {one}, but in another order{'' if unique else ' or number'}, and rows are matched by their place, not by name. "
        if not unique:
            raise ValueError(f"{says}Names repeat, so they cannot tell which row is which, and sorting could mix rows up. Take both from one table, in the order it has. "
                             f"If the order is right and only the names are wrong, {keep}")
        text = matched == "as text"
        if with_x and not one.startswith("X"):  # X would have been compared first, so it has other names or none
            sort = (f"X has no such names, so this cannot tell which of the two is in the order of X. Put the other one in its order, "
                    f"{_in_order_of(other, one, inputs, text)} or {_in_order_of(one, other, inputs, text)}")
        else:
            sort = f"pass {_in_order_of(one, other, inputs, text)}" if hasattr(inputs[other], "loc") else "put both in the same order"
        numbered = [name for name, index in ((one, first), (other, second)) if _numbered_from_0(index)]
        if numbered:  # the names cannot tell which of the two it is
            raise ValueError(f"{says}{numbered[0]} is numbered from 0. If it got these numbers after its rows were sorted or picked, as from reset_index or a scaler, the order is right: {keep}. "
                             f"If not, outcomes would belong to other rows: {sort}")
        raise ValueError(f"{says}{sort[0].upper()}{sort[1:]}. If the order is right and only the names are wrong, {keep}")


def _in_order_of(one: str, other: str, inputs: dict[str, Any], text: bool) -> str:
    """The line that puts `other` in the order of `one`."""
    names = f"{one}.{'obs_names' if hasattr(inputs[one], 'obs_names') else 'index'}"
    return f"{other}.set_axis({other}.index.astype(str)).loc[{names}.astype(str)]" if text else f"{other}.loc[{names}]"


def _in_another_order(first: Any, second: Any) -> str:
    """How two different orders of the same names match: "as they are", or "as text", because AnnData turns numbers into text. Empty if they do not, or if the order is the same.

    Looks for the first names only at first, because comparing a million of them takes seconds.
    """
    if len(first) != len(second) or first.nlevels != second.nlevels or first.equals(second):
        return ""
    first, second = (names.astype(object) if hasattr(names, "categories") else names for names in (first, second))  # `in` can miss categories
    try:
        if not any(name != name or name is None or name in names or str(name) in names for name, names in ((first[0], second), (second[0], first))):
            return ""
        ours, theirs = _plain(first), _plain(second)
        if set(ours) == set(theirs):
            return "" if ours == theirs else "as they are"  # the same names can be stored in two ways, such as int64 and Int64
        if _all_text(ours) == _all_text(theirs):
            return ""
    except (TypeError, ValueError):  # names that cannot be compared are different ones
        return ""
    ours, theirs = [str(name) for name in ours], [str(name) for name in theirs]
    return "as text" if ours != theirs and set(ours) == set(theirs) else ""


def _plain(names: Any) -> list[Any]:
    """The names without their storage type, and None for a missing one."""
    return list(names) if names.nlevels > 1 else [None if gone else name for name, gone in zip(names, names.isna())]


def _all_text(names: list[Any]) -> bool:
    return all(isinstance(name, str) for name in names)


def _numbered_from_0(names: Any) -> bool:
    count = sys.modules["pandas"].RangeIndex(len(names))
    return bool(names.equals(count) or names.equals(count.map(str)))


def _row_names(values: Any) -> Any:
    """The names of the rows of a pandas or AnnData object, or None."""
    names = values.index if hasattr(values, "iloc") else getattr(values, "obs_names", None)
    return names if "pandas" in sys.modules and isinstance(names, sys.modules["pandas"].Index) else None


def _sorts_by_time(order: np.ndarray) -> bool:
    """Numbers and dates do. Text only does when it is written like 2024-01-31, in one time zone."""
    return order.dtype.kind not in "OSUT" or all(
        re.fullmatch(SORTABLE_DATE, str(value)) for value in order if isinstance(value, (str, bytes))) and len(_time_zones(order)) < 2


def _time_zones(order: np.ndarray) -> set[str]:
    """The offsets at the end of text times, or "" for none. Times from two zones do not sort as text."""
    ends = (re.search(r"(Z|[+-]\d\d:?\d\d)$", str(value)) for value in order if isinstance(value, (str, bytes)))
    return {end[0].replace("Z", "+00:00").replace(":", "") if end else "" for end in ends}


def _missing(values: Any) -> np.ndarray:
    """Which values are missing: None, nan, NaT or pandas' NA. Also the text "nan", which numpy makes of a gap in a list of text."""
    if isinstance(values, np.ndarray) and values.dtype.kind not in "OSUT":
        return np.asarray(values != values)
    return np.array([value is None or str(value) in ("<NA>", "NaT", "nan", "b'nan'") or bool(value != value) for value in values], dtype=bool)


def _rotate(y: np.ndarray, rng: np.random.Generator, series: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Move each series' labels along by 10% to 90% of its length, so they no longer line up with the features."""
    rotated = y.copy()
    for name in np.unique(series):
        rows = np.flatnonzero(series == name)
        n = len(rows)
        if n < 10:
            raise ValueError("each series needs at least 10 rows to rotate its labels. For a few visits per person, pass the person as `strata` instead of "
                             "`groups` and order, with check_groups=False, if the outcome changes within a person. If it does not, keep `groups` and leave out order")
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
    """True when a baseline function gave exactly the pipeline's null scores, though its folds could have been different ones."""
    ahead: int = 0
    """In how many shuffles the pipeline scored above chance, or above the baseline function."""
    few_arrangements: bool = False
    """True when so few individuals can swap outcomes that shuffled ones often repeat each other. An excess then proves nothing."""
    alike_groups: float = 0.0
    """Share of the given groups that look like another one, as if one individual had two names. 0 when there are too few of them to suspect
    that, or when they could not be compared: see `design["groups_compared"]`."""
    shared_copies: int = 0
    """How many rows are exact copies of a row in another group, or of any other row without `groups`. The audit cannot see a leak between those, so it does not
    clear the pipeline."""
    unsure_copies: int = 0
    """How many rows equal a row in another group, or any other row without `groups`, though that may be chance, as with few categories or mostly zeros. Rows that only
    differ in a whole number that no two individuals share count too. This does not change the verdict, but the answer mentions it."""
    design: dict[str, Any] = field(default_factory=dict)
    """How the audit was made: rows, units, groups, groups_compared, copies_compared, strata, order, chance, baseline, n_null, alpha, seed, commonest, sorted, averaged and versions.

    `chance` is "number", "function", "trusted_cv of single rows", or "assumed" when nobody gave it.
    `baseline` says how many folds a trusted_cv in `chance` has, and whether they are balanced by class (None for regression) and pooled. It is None for anything else, and if the pipeline is
    a trusted_cv with the same ones.
    `commonest` is the share of rows with the commonest outcome, or None if there are more than ten outcomes.
    `sorted` says whether neighbouring rows look alike, as in a table sorted by site, or is None if that was not judged.
    `averaged` is "r2" or "other" if the baseline is a trusted_cv that averages such a score over its folds and the pipeline is not, and otherwise None.
    `versions` names the deadsalmon, numpy, scipy and, if they are installed, pandas and scikit-learn that ran the audit."""
    uneven_rows: float = 0.0
    """About how far above a `chance` of 0.5 an AUC over rows gets if it only ranks the individuals by their number of rows. An excess that is not clearly larger needs no leak.

    It is an average for five folds that balance the classes, and over the outcomes or columns if there are several. More folds, folds that do not balance the classes, such as GroupKFold,
    and the AUC of one rare outcome of several can get further. trusted_cv(..., folds=N) with your number of folds as `chance` settles it, with balanced=False for GroupKFold."""

    def __bool__(self) -> bool:
        raise TypeError("a result is neither true nor false. Look at result.verdict, or in a test use assert_not_inflated(result) from deadsalmon.testing")

    @property
    def inflation(self) -> float:
        """How far above chance the pipeline scores when there is nothing to find."""
        return float(self.null_scores.mean() - self.chance)

    @property
    def above_chance(self) -> bool:
        """The null scores are clearly above chance, however little."""
        return bool(self.lower_bound - self.chance > _rounding(self.null_scores, self.chance))

    @property
    def flagged(self) -> bool:
        """Null scores are clearly above chance, and by at least `min_inflation` on average.

        A sound pipeline is flagged in about `alpha` of audits.
        """
        return self.above_chance and self.inflation >= self.min_inflation

    @property
    def upper_bound(self) -> float:
        """One-sided upper confidence bound on the mean score on null data, as far from the mean as `lower_bound`.

        It holds for this table and only counts shuffles. Repeats that were not passed as `groups` can hide far more.
        """
        return float(2 * self.null_scores.mean() - self.lower_bound)

    @property
    def verdict(self) -> Verdict:
        """"inflated", "slightly above chance", "cannot tell" or "no inflation found". `reasons` explains it."""
        if self._chance_assumed:
            return "cannot tell"
        if self.flagged:
            unclear = self.may_show_signal or self.few_arrangements or self._ignores_labels or self._uneven_rows_explain_it
            return "cannot tell" if unclear else "inflated"
        if self.above_chance and not self._strata_may_hide and not self._repeats_may_hide and not self._unchanged:
            return "slightly above chance"
        doubt = (self._repeats_may_hide or self._falls_short or self.same_as_baseline or self._often_ahead or self._unchanged
                 or self._strata_may_hide)
        return "cannot tell" if doubt else "no inflation found"

    @property
    def _repeats_may_hide(self) -> bool:
        """Rows of one individual may carry different shuffled outcomes. Then far more than the measured excess can be hidden."""
        return self.may_miss_repeats or self.alike_groups > 0 or self.shared_copies > 0

    @property
    def _uneven_rows_explain_it(self) -> bool:
        """The excess is not clearly larger than what people with very different numbers of rows can cause without a leak (experiments/uneven_rows.py)."""
        return self.lower_bound - self.chance <= self.uneven_rows

    @property
    def _sorted(self) -> str:
        """When folds that never change do most harm (experiments/sorted_tables.py)."""
        return (", above all in a table like this one, where neighbouring rows look alike" if self.design.get("sorted") else
                ", above all if the table is sorted by site, batch or person")

    @property
    def _fixed_folds(self) -> str:
        """The folds that make a sound analysis look inflated (experiments/few_individuals.py)."""
        if self._against_function:
            return "If your folds never change, as with cv=5"
        return "If your folds follow from the outcomes in a fixed way, as those of cv=5 do for a classifier without shuffling, or with a fixed random_state"

    @property
    def _falls_short(self) -> bool:
        """Even the upper bound is below chance, so a leak of the difference would not show."""
        return self.below_chance or bool(self.upper_bound - self.chance < -_rounding(self.null_scores, self.chance))

    @property
    def _too_low_for_accuracy(self) -> str:
        """The share of the commonest outcome, if a sound accuracy would explain the excess over a fixed chance level."""
        share = self.design.get("commonest") or 0.0
        if self.design.get("chance") != "number" or not self.chance < self.null_scores.mean() <= share + 1e-9:
            return ""
        return (f"The commonest outcome makes up {share:.0%} of the rows, so a score of {self._shown(self.chance)} is too low if it is accuracy, "
                "which reaches that share without any signal. ")

    @property
    def _often_ahead(self) -> bool:
        """Above chance in more shuffles than luck explains, whatever the average says."""
        return bool(stats.binom.sf(self.ahead - 1, len(self.null_scores), 0.5) < 0.001)

    @property
    def _chance_assumed(self) -> bool:
        return self.design.get("chance") == "assumed"

    @property
    def _against_function(self) -> bool:
        return self.design.get("chance") in ("function", SINGLE_ROWS)

    @property
    def _strata_may_hide(self) -> bool:
        """Shuffling within strata can push sound scores below a fixed chance level (experiments/follow_the_advice.py)."""
        return bool(self.design.get("strata")) and self.design.get("chance") == "number"

    @property
    def _unchanged(self) -> bool:
        return bool(np.all(np.abs(self.null_scores - self.real_score) <= _rounding(self.null_scores)))

    @property
    def _mostly_zero(self) -> bool:
        return self.design.get("commonest") is not None and bool(np.mean(self.null_scores == 0) >= 0.5 and self.null_scores.min() == 0 <= self.real_score)

    @property
    def _ignores_labels(self) -> bool:
        """Every score is the same. A total leak also does that, but then the score is perfect: 1, or an error of 0."""
        return self._unchanged and self.real_score != 0 and abs(self.real_score - 1) > 1e-9

    @property
    def p_value(self) -> float:
        """Permutation p-value of the real score against the null scores: is there signal beyond the inflation?

        It cannot be smaller than 1 / (1 + number of shuffles). With `order`, one short series has few different
        rotations, so very small values mean nothing, and values up to 0.05 are more common than 1 in 20 if the outcome changes slowly.
        """
        exceed = int(np.sum(self.null_scores >= self.real_score - _rounding(self.null_scores)))
        return (1 + exceed) / (1 + len(self.null_scores))

    def _shown(self, value: float, sign: str = "") -> str:
        """Three decimals, or three digits when every score is small, as errors in small units are."""
        largest = max(abs(self.real_score), abs(self.chance), float(np.abs(self.null_scores).max()))
        return f"{value:{sign}{'.3f' if largest >= 0.1 or largest == 0 else '.3g'}}"

    def reasons(self) -> list[str]:
        """What the verdict rests on, and what would settle it."""
        why = []
        if self._chance_assumed:
            why.append("Nobody said what this score is without signal, so 0.5 was assumed. If it is ROC AUC or balanced accuracy for two classes, pass "
                       "chance=0.5. For accuracy (scikit-learn's default), F1, average precision and others, pass a cross-validation you trust as "
                       "`chance`, for example from `trusted_cv`.")
        if self.few_arrangements and self.verdict == "no inflation found":
            why.append("So few individuals can swap outcomes that shuffled outcomes often repeat each other or equal the real ones. A clean result says very little then, and only more individuals help.")
        if self.few_arrangements and self.verdict == "slightly above chance":
            why.append("So few individuals can swap outcomes that shuffled outcomes often repeat each other or equal the real ones. This excess, and the limit on it, say very little then.")
        if self._unchanged:
            why.append("The score did not change when the labels were shuffled. Does the pipeline use the y it is given?")
        if self.verdict != "inflated" and self._mostly_zero:
            why.append("Most scores are exactly 0. If this is F1, precision or recall, the model nearly always predicts the commoner outcome, and then a leak can stay hidden: "
                       "audit average_precision or ROC AUC instead, which use probabilities."
                       + (" If it is an error returned as a negative number, 0 is perfect, and shuffled outcomes should not reach that." if self._unchanged and self.real_score == 0 else ""))
        if self.verdict == "inflated":
            why.insert(0, "Look first for " + (
                "later or neighbouring times in the training data, and for a step that used the outcomes before the split." if self.design.get("order") else
                "a step that used the outcomes before the split, such as choosing features on all rows, and for rows of one individual in both training and test."))
        if self.flagged:
            if self._against_function and self.null_scores.min() > 0 > self.chance:
                why.insert(0, "The scores are above 0 and the baseline is below 0. If they are errors, return them as negative numbers in both.")
            if self.verdict == "inflated" and self.design.get("chance") == "number":
                asked = (f"Is `chance` right? {self._too_low_for_accuracy}It is 0.5 for ROC AUC, and 1 / classes for balanced accuracy if every fold has all classes. For accuracy, F1, "
                         "average precision and most others, pass a cross-validation you trust as `chance`.")
                why.insert(0 if self._too_low_for_accuracy else len(why), asked)
            if self._baseline_far_below:
                why.insert(0, f"The baseline scores {self._shown(self.chance)}, which is far below any score of your analysis. R2 averaged over small folds can do that, without a leak." + self._its_folds)
            if self._uneven_rows_explain_it and not self._unchanged and not self.few_arrangements:
                why.append("The individuals have very different numbers of rows. If your score counts rows, as an AUC over all rows does, one that only follows how many "
                           f"rows each one has can reach about {self._shown(self.chance + self.uneven_rows)} on shuffled outcomes with five folds, without a leak. If it counts each individual once, that cannot be the cause."
                           + ("" if self.inferred_groups else " To tell, pass trusted_cv(...) with your groups as `chance`, and also pass balanced=False if your folds do "
                              "not balance the classes, as those of GroupKFold."))
            elif self.verdict == "inflated" and self.uneven_rows > 0.01 and self.inflation <= self.uneven_rows + 0.15:
                why.append("The individuals have very different numbers of rows. With more than five folds, with folds that do not balance the classes, such as GroupKFold, or in the AUC of "
                           "one rare outcome of several, that alone can lift an AUC over rows this far."
                           + ("" if self.inferred_groups else " To rule it out, pass trusted_cv(...) with your groups as `chance`, with as many folds as your analysis, and also pass balanced=False "
                              "if your folds do not balance the classes."))
            if not self._unchanged and self.null_scores.min() <= self.real_score <= self.null_scores.max() and self.p_value > 0.2:
                why.append("The real labels score about as well as shuffled ones. A leak does that when there is little signal, and so does a "
                           "mix-up: Does the pipeline use the y it is given?")
            if self._against_function:
                why.append("A baseline with other folds or another way of averaging can cause this too." + (
                    " So can individuals with very different numbers of rows, because scikit-learn's group folds then hardly change, even with shuffle=True. "
                    "To rule both out, use a trusted_cv with another seed as your analysis."
                    if not self.design.get("order") and (self.design.get("strata") or self.design.get("groups") == "given") else
                    f" It needs the same gap, cut points and training series as your analysis. {SLOW_FORECAST}" if self.design.get("order") else "")
                           + ("" if self._baseline_far_below else self._its_folds))
            if self.inferred_groups:
                why.append("The groups are a guess. If they are batches, tissues or cell types and not individuals, this can happen without a leak. To settle it, "
                           "pass the real `groups`, the batches as `strata`, or a cross-validation you trust as `chance`.")
            if self.few_arrangements:
                why.append("So few individuals can swap outcomes that shuffled outcomes often repeat each other or equal the real ones. An excess can then come from chance or from real signal, and only more individuals help.")
                return why
            if self.design.get("units", FEW) < FEW and not self.may_show_signal:
                kind = "individuals" if not self.design.get("order") else "rows" if self.design.get("groups") == "none" else "series"
                why.append(f"There are only {self.design['units']} {kind}. {self._fixed_folds}, this can happen without a leak. Let "
                           "them change between calls and run the audit again.")
            elif not self.design.get("order") and not self.may_show_signal:
                why.append(f"{self._fixed_folds}, this can happen without a leak{self._sorted}. Shuffle them and run the audit again.")
            if self.may_show_signal:
                why.append("The shuffled labels can still carry some of the real ones, so real signal can cause this excess as well as a "
                           f"leak. To tell them apart, pass a cross-validation you trust as `chance`{self._trusted_example}. "
                           f"Whether there is signal beyond the excess: p = {self.p_value:.2g}." + (f" {SLOW}" if self.design.get("order") else ""))
            return why
        if self.above_chance and not self._unchanged:
            why.append(f"The excess of {self._shown(self.inflation, '+')} is clear, but below min_inflation = {self.min_inflation:g}, so it is ignored."
                       + ("" if self.verdict == "cannot tell" else f" It is at most about {self._shown(self.upper_bound - self.chance, '+')}.") + (" Real signal can cause it too." if self.may_show_signal else ""))
        repeating = (" So few individuals can swap outcomes that shuffled outcomes often repeat. Folds that depend only on the outcomes, as those of trusted_cv, then repeat too, and more "
                     "shuffles do not settle this. More individuals do, or new folds on every call, in the analysis and in the baseline.") if self.few_arrangements else ""
        if self.below_chance:
            why.append(f"The null scores are clearly below chance, which can hide a leak of about {self._shown(-self.inflation)}. "
                       f"Folds that never change, such as cv=5, can do this{self._sorted}." + repeating + self._its_folds)
        elif self._falls_short:
            why.append(f"The null scores lie about {self._shown(-self.inflation)} below chance, which can hide a leak of about that size."
                       + (repeating or f" By luck this happens to about 1 in {1 / self.design.get('alpha', 0.05):.0f} sound analyses. More shuffles (n_null) settle that. If it stays, look at the folds.")
                       + f" Those that never change, such as cv=5, can do this{self._sorted}"
                       + (", and so can another number of folds than in the baseline." if self._against_function else ".") + self._its_folds)
        elif self._strata_may_hide:
            why.append("Shuffling within strata can push sound scores below chance, and that would hide a leak. To rule it out, pass a cross-validation "
                       f"you trust as `chance`{self._trusted_example}.")
        if self.same_as_baseline:
            why.append("The pipeline gave exactly the same scores as the baseline. If they share their steps, they share their leaks, and those "
                       "cancel out. If you trust both, let the folds change between calls. If both come from trusted_cv, give one of them another seed, such as "
                       "seed=1. If your analysis leaves out one individual at a time, pass a trusted_cv with as many folds as there are individuals.")
        elif self._often_ahead and not self.above_chance:
            why.append(f"The pipeline scored above chance in {self.ahead} of {len(self.null_scores)} shuffles, but the scores vary too much for a "
                       "clear average. A baseline with a few extreme scores does that, as R2 can on small folds.")
        if self.inferred_groups:
            why.append("Repeats that the guess missed would hide a leak. Pass the real `groups` to find out. If the pipeline was "
                       "built on the same guess, this audit cannot see what the guess missed.")
        elif self.may_miss_repeats:
            why.append("Nothing says which rows come from the same individual, and repeats would hide a leak. Pass `groups`, or "
                       "check_groups=False if every row is a different individual (with `order`: if all rows are one series) or the strata are the individuals.")
        if self.alike_groups > 0:
            why.append(f"{self.alike_groups:.0%} of your `groups` look like another one, as if one individual had two names, and that would hide a leak. "
                       "Compare those individuals. Squares and products of a few standardised columns can look like this too. If they really are different, pass check_groups=False.")
        if self.shared_copies:
            why.append(f"{_copies_found(self.shared_copies, self.design.get('groups') == 'given', bool(self.design.get('strata')))}.")
        if self.verdict == "no inflation found":
            most = self.upper_bound - self.chance
            why.append(f"With {len(self.null_scores)} shuffles, the average inflation on this table is at most about {self._shown(max(most, 0), '+')} "
                       f"(one-sided {_level(self.design.get('alpha', 0.05))} limit)." + (" More shuffles (n_null) narrow it." if most > 0.05 and not self.few_arrangements else ""))
            if self.design.get("groups") == "given":
                why.append("This trusts your `groups`: one individual under two names would hide a leak" + {
                    True: ", and that is often missed, above all if individuals differ in only a few independent ways.", None: ".",
                    False: ", and yours could not be compared. That needs a table of numbers in memory with at least 20 usable columns, 20 to 5,000 individuals and no `order`.",
                }[self.design.get("groups_compared")])
            elif self.design.get("groups") == "none" and not self.design.get("strata") and not self.design.get("order"):
                why.append("This trusts that every row is a different individual. Several rows of one individual would hide a leak.")
            elif self.design.get("groups") == "none" and self.design.get("order"):
                why.append("This trusts that all rows are one series. Several individuals with rows at different times would hide a leak.")
            if self.design.get("copies_compared") is False:
                why.append("Exact copies could not be looked for: that needs a table of numbers or a DataFrame in memory, of up to 5,000 rows or 10 million cells. A copy in training and its twin in "
                           "test would hide a leak, so drop duplicate rows first.")
            elif self.unsure_copies:
                why.append(f"{self.unsure_copies} rows equal {'a row in another group' if self.design.get('groups') == 'given' else 'another row'}, apart from IDs, and times or whole numbers that differ in every row. "
                           "In this table that can be chance, or failed samples, so it does not change the answer. But one individual entered twice would hide a leak. Look at those rows, and drop the copies.")
            elif self.design.get("copies_compared") is None and self.design.get("groups") == "given" and not self.design.get("order"):
                why.append("Exact copies were not looked for, because of check_groups=False together with `groups`. An individual entered twice under two names would hide a leak.")
            if self._against_function:
                why.append("This also trusts your baseline: a leak that both share stays hidden." + self._its_folds)
            else:
                why.append(f"This also trusts that the score is {self._shown(self.chance)} without signal. Too high a number hides a leak.")
                if self.chance == 0.5:
                    why.append("For an AUC that scores the predictions of all folds together, as leaving out one individual at a time needs, 0.5 is too high. "
                               f"{POOLED}.")
            if self.design.get("sorted"):
                unknown = self.design.get("groups") == "none" and not self.design.get("strata")
                why.append("Neighbouring rows look alike, as in a table sorted by site" + (
                    ", or with several rows of one person. If one person has several rows, this result is worthless: pass `groups`. "
                    if unknown else ". ") + "Folds that take the rows in blocks, such as cv=5, can hide a leak too. If yours do, shuffle them and run the audit again. "
                    "But if the rows follow each other in time, pass `order` instead.")
            if self.design.get("chance") == SINGLE_ROWS and self.design.get("strata"):
                why.append("Your baseline splits single rows. If the strata are individuals, pass them to trusted_cv as `groups`.")
        if self.p_value <= max(0.05, 1 / (1 + len(self.null_scores)) + 1e-9):  # better than every shuffle, if there are too few for 0.05
            n = len(self.null_scores)
            luck = f", which happens by luck in about 1 of {n + 1} cases" if self.p_value > 0.05 + 1e-9 else ""
            why.append(f"The real labels do score better{luck}. A feature that gives the outcome away does that too, and this audit cannot see it. "
                       "So does a step that used the outcome before the audit, such as choosing features or training the model beforehand.")
            if self.design.get("order"):
                why.append(SLOW)
            if not self.design.get("strata") and not self.design.get("order"):
                why.append("So does a batch or site. If rows come from several, pass them as `strata`.")
        return why

    @property
    def _its_folds(self) -> str:
        """Which folds a trusted_cv had, unless the analysis has the same, and what to change if it averages its score over them and the analysis may not."""
        made = self.design.get("baseline")
        if not made:
            return ""
        balance = {True: " that balance the classes", False: " that do not balance the classes", None: ""}[made["balanced"]]
        return (f" The baseline has {made['folds']} folds{balance}. It needs as many as your analysis{', balanced in the same way' if balance else ''}: a mismatch can hide a small leak, "
                f"or make a sound analysis look inflated.{' KFold and GroupKFold need balanced=False.' if made['balanced'] else ''}") + (
                " The baseline averages its score over the folds. If your analysis scores the predictions of all folds together, as after cross_val_predict, "
                "pass pooled=True to trusted_cv, with the number of folds of your analysis." if self.design.get("averaged") else
                " It scores the predictions of all folds together. If your analysis averages its score over the folds, leave out pooled=True." if made["pooled"] else "")

    @property
    def _baseline_far_below(self) -> bool:
        """Whether the baseline looks like an R2 averaged over folds in which the outcomes hardly vary, and the analysis does not. A leak alone rarely makes such a gap."""
        return self.design.get("averaged") == "r2" and self.chance < -10 and self.null_scores.min() >= -1

    @property
    def _trusted_example(self) -> str:
        """What a sound comparison looks like for this design. It splits as the analysis does and lacks only the suspected leak."""
        if self.design.get("order"):
            past = (", one that trains on the past only, with the same gap as your analysis before the test period, once that gap is as long as it takes "
                    "until an outcome is known")
            whole = ", unless yours holds out whole series: then hold those out too, and train on the past only if yours does"
            return past + whole if self.design.get("groups") == "given" else past
        return (", one that splits the sites or batches as your analysis does or, if the strata are individuals, holds them out whole, once your analysis does too"
                if self.design.get("strata") else "")

    def to_dict(self) -> dict[str, Any]:
        """What a report of the audit needs, in plain Python types, for JSON. `above_chance` says that an excess is clear, and `verdict` what it means.

        `inflation_at_most` is None if the verdict is "cannot tell" or repeats may be missing from the shuffles, because then far more can be hidden.
        """
        return {
            "deadsalmon": self._made_by, "verdict": self.verdict, "reasons": self.reasons(), "above_chance": self.above_chance,
            "inflation": self.inflation, "inflation_at_most": None if self._repeats_may_hide or self.verdict == "cannot tell" else self.upper_bound - self.chance, "real_score": self.real_score,
            "null_scores": self.null_scores.tolist(), "chance": self.chance, "p_value": self.p_value,
            "lower_bound": self.lower_bound, "min_inflation": self.min_inflation, "ahead": self.ahead, "below_chance": self.below_chance,
            "same_as_baseline": self.same_as_baseline, "inferred_groups": self.inferred_groups, "may_miss_repeats": self.may_miss_repeats,
            "may_show_signal": self.may_show_signal, "few_arrangements": self.few_arrangements, "alike_groups": self.alike_groups,
            "shared_copies": self.shared_copies, "unsure_copies": self.unsure_copies, "uneven_rows": self.uneven_rows, "design": dict(self.design)}

    @property
    def _made_by(self) -> str:
        """The version that ran the audit, which need not be the one that reads a saved result. Results from before 0.6.0 do not say."""
        return str(self.design.get("versions", {}).get("deadsalmon", "unknown version"))

    def methods(self) -> str:
        """Two or three sentences for a paper. Name your score and your individuals in place of the general words."""
        d = self.design
        moved = (f"rotated along time within each of {d['units']} series" if d["order"] and d["groups"] != "none" else
                 "rotated along time" if d["order"] else
                 f"shuffled between {d['units']} {'guessed ' if d['groups'] == 'guessed' else ''}groups of rows" if d["groups"] != "none" else
                 "shuffled between rows")
        moved += " within strata" if d["strata"] else ""
        seed = f", seed {d['seed']}" if isinstance(d["seed"], int) else ""
        source = ("the average of a comparison cross-validation on the same outcomes" if self._against_function else
                  "a level that was assumed and not checked" if self._chance_assumed else "a fixed value")
        reasons = " (print(result) gives the reasons)" if self.verdict == "cannot tell" else ""
        slow = ", which is somewhat too small if the outcome changes slowly, or if a single series has fewer than about 60 rows" if d["order"] else ""
        margin = f" An average excess below {self.min_inflation:g} was not counted." if self.min_inflation else ""
        return (
            f"To check for leakage, the whole analysis was rerun {d['n_null']} times with outcomes {moved} "
            f"(deadsalmon {self._made_by}{seed}). The mean score on these outcomes was {self._shown(self.null_scores.mean())}, where {self._shown(self.chance)} was "
            f"expected without signal, {source} (one-sided {_level(d['alpha'])} confidence bounds {self._shown(self.lower_bound)} and {self._shown(self.upper_bound)}).{margin} The score on "
            f"the real outcomes was {self._shown(self.real_score)} (permutation p = {self.p_value:.2g}{slow}). Verdict: {self.verdict}{reasons}. This check holds for this table. It does not cover a feature that gives the outcome "
            "away, or a step that used the outcome before the audit.")

    def plot(self, ax: Any = None) -> Any:
        """Draw the null scores, the chance level and the real score. Needs matplotlib. Returns the axes."""
        if ax is None:
            from matplotlib import pyplot

            ax = pyplot.subplots(figsize=(6, 2.6), layout="constrained")[1]
        ax.hist(self.null_scores, bins=min(20, len(self.null_scores)), color="0.75", label="shuffled labels")
        ax.axvline(self.chance, color="black", linestyle="--", label="chance")
        ax.axvline(self.real_score, color="tab:red", label="labels as given")
        ax.set(xlabel="score", ylabel="shuffles", title=self.verdict.capitalize())
        ax.legend(frameon=False, fontsize="small")
        return ax

    def __str__(self) -> str:
        return "\n".join([
            f"{self.verdict}: {self._shown(self.null_scores.mean())} on average over {len(self.null_scores)} shuffles, "
            f"where chance is {self._shown(self.chance)}. Real labels: {self._shown(self.real_score)} (p = {self.p_value:.2g}).", *self.reasons()])


def audit(pipeline: Scorer, X: Any, y: ArrayLike, *, groups: ArrayLike | Literal["inferred"] | None = None, strata: ArrayLike | None = None,
          order: ArrayLike | None = None, n_null: int = 20, chance: float | Scorer | None = None, alpha: float = 0.05,
          seed: int | np.random.Generator | None = 0,
          mapper: Callable[..., Iterable[Any]] = map, check_groups: bool = True, min_inflation: float = 0.0,
          checkpoint: str | Path | None = None) -> AuditResult:
    """Score `pipeline(X, y)` on the real labels, then on `n_null` shuffled versions, where a sound pipeline scores at chance.

    Parameters
    ----------
    pipeline
        A function of (X, y) that returns one number, where higher means better. It must do everything that touched the labels:
        choosing features, tuning, choosing a model and cross-validation. A step left out cannot be checked. Each call gets its own
        copy of X and y, and y is a numpy array. What cannot be copied, such as an open file, is shared, and a warning says so.
    X
        The features, in any form that your pipeline takes: an array, a DataFrame, a sparse table, a torch tensor, an AnnData object, a
        list of molecules, or a dict of them.
    y
        The outcome, one per row. It can have several columns, and then each row moves as a whole.
    groups
        Which rows belong to one individual, one value per row. They keep one shared label. Without it, rows are shuffled one by
        one, which hides leaks between repeats, so a pipeline is never cleared. "inferred" uses the guess of `find_groups`, which can
        expose a leak but not rule one out. If the pipeline was built on that guess too, the audit is blind to what the guess missed.
    strata
        A batch or site, one value per row. Labels only move within it. Scores above chance then come from a leak or from
        the batch predicting the outcome. For an outcome that changes within an individual, such as before and after treatment, pass the
        individual here, with `check_groups=False`. That shows overlap only if individuals differ in how often they have the outcome.
    order
        Time or position, as numbers, dates or text like 2024-01-31. Labels are rotated along it, which keeps episodes whole
        and shows leaks between neighbouring times. All rows are one series that behaves the same way throughout. Pass `groups` too
        if there are several.
    n_null
        The number of shuffles. Use at least 5, and at least 19 if you want `p_value` to reach 0.05.
    chance
        The score expected without signal: a number, or a function of (X, y) that scores a cross-validation you trust on the
        same shuffled labels, such as `trusted_cv(model, scoring="f1", groups=groups)`. Pass 0.5 for a ROC AUC that is averaged over folds, and for
        balanced accuracy with two classes if every fold has both, unless individuals have very different numbers of rows and one outcome is rare. An AUC that scores the predictions of all folds together needs `trusted_cv(..., pooled=True, folds=N)`, with as many folds as your analysis. Without it, 0.5 is assumed for two classes, and the verdict stays "cannot tell". The function needs the same model, score, number of folds and way of averaging as the
        pipeline, and its own leaks go unseen, because they cancel out. A model that ignores the features is a wrong baseline.
    alpha
        How often a sound pipeline may be flagged by chance.
    seed
        Picks the shuffles. Do not make folds in the pipeline from the same number with numpy, because the first shuffle can
        then line up with them.
    mapper
        Runs the shuffles. Pass an executor's `map` to run them in parallel. With processes, the pipeline must be defined
        at the top level of a file. With threads, make or clone the model inside the pipeline: threads that fit one shared object can make a leak look smaller.
    check_groups
        False says that you are sure: every row is a different individual, or with `groups` every group is, or all rows are one series (with
        `order`), or `strata` names the individuals. Otherwise a warning says when many rows, or groups, look like repeats of each other. Weaker
        likeness goes unnoticed. Exact copies of a row are looked for even with False, unless you also pass `groups` or `order`. That needs a table in memory of up to 5,000
        rows or 10 million cells, in which different rows would hardly agree by chance.
    min_inflation
        The smallest average excess over chance that counts. A pipeline whose folds never change can sit a little above chance on
        one table without any leak, and enough shuffles will flag that. Use about 0.02 with 100 shuffles or more, or let the folds change.
    checkpoint
        A file that keeps every finished score. If a long audit stops, the same call goes on where it ended. With a larger `n_null` and the same `seed`, only the new shuffles run. Use a new file after any change
        to the pipeline or the baseline, because a change in them goes unnoticed. So does a change in files that `X` only names or loads later.

    Returns
    -------
    AuditResult
        `print` it to read what was found. `verdict`, `inflation`, `p_value` and `to_dict()` give the parts.

    Examples
    --------
    >>> import numpy as np
    >>> X, y = np.random.default_rng(0).normal(size=(60, 30)), np.repeat([0, 1], 30)
    >>> best = lambda X, y: abs(np.corrcoef(X.T, y)[-1, :-1]).max()  # picks the best of 30 noise features
    >>> audit(best, X, y, chance=0.0, check_groups=False).verdict
    'inflated'
    """
    _check_same_order({"X": X, "y": y, "groups": groups, "strata": strata, "order": order, "the groups of trusted_cv": _groups_of(chance)})
    y, groups, strata, order = _checked_labels(y), _as_numpy(groups), _as_numpy(strata), _as_numpy(order)
    _check_settings(pipeline, X, y, groups, order, n_null, alpha, chance, min_inflation)
    # Before any slow pipeline run.
    _check_rows(len(y), groups=None if isinstance(groups, str) else groups, strata=strata, order=order)
    single_rows = _splits_single_rows(chance, groups, order, len(y))
    if groups is None and order is None and not check_groups:
        _refuse_groups_of_baseline_alone(chance, y, strata)
    n_null, alpha, min_inflation = int(n_null), float(alpha), float(min_inflation)  # numpy's own numbers cannot be saved as JSON
    may_miss_repeats = check_groups and groups is None
    inferred = isinstance(groups, str)
    if inferred:
        groups, may_miss_repeats = _infer_units(X, y, strata), True
    elif may_miss_repeats and order is None:  # neighbouring times look like repeats, so a series is not searched
        _warn_if_repeated(X)

    rng = np.random.default_rng(seed)
    shuffles = [_shuffle(y, rng, groups, strata, order) for _ in range(n_null)]
    _check_labels_can_move(y, groups, strata, order)
    compare = check_groups and groups is not None and not inferred
    alike_groups = _alike_groups(X, groups, strata) if compare and order is None else None
    individuals = None if order is not None else groups if compare else _said_to_differ(chance, strata, len(y)) if groups is None and not check_groups else None
    looked = None if individuals is None else _shared_copies(X, individuals, groups is not None, strata)
    shared_copies, unsure_copies = looked or (0, 0)
    few_arrangements = order is None and _few_arrangements(y, groups, strata, against_function=callable(chance))
    # A baseline function meets the same shuffled labels, so any signal they carry cancels out.
    may_show_signal = not callable(chance) and (
        order is not None or few_arrangements or _shares_differ(y, strata, groups) or (inferred and _still_alike(y, shuffles)))
    kind = SINGLE_ROWS if single_rows else "function" if callable(chance) else "assumed" if chance is None else "number"
    if chance is None:
        if y.ndim > 1 or len(np.unique(y)) != 2:
            raise ValueError(
                "chance has no default unless the outcome has exactly two values. For R2, errors and most other scores, pass a function "
                "that scores a cross-validation you trust, for example from trusted_cv. Balanced accuracy has 1 / classes, and a "
                "one-against-the-rest AUC 0.5")
        chance = 0.5
    in_blocks = None if order is not None else _in_blocks(X, groups)
    _check_baseline_folds(chance, shuffles)

    kept = {} if checkpoint is None else _kept_scores(Path(checkpoint), X, y, shuffles, getattr(pipeline, "_deadsalmon_version", ""))
    real_score = kept["pipeline", 0] if ("pipeline", 0) in kept else _score(pipeline, X, y, "pipeline", warn=True)
    if ("pipeline", 0) in kept:
        with _own_copy(X, warn=True):  # for its warnings
            pass
    if not np.isfinite(real_score):
        several = y.ndim == 1 and 2 < len(np.unique(y)) <= 10
        raise ValueError("the pipeline gave a non-finite score on the real labels. " + (
            f"y has {len(np.unique(y))} different outcomes: if the score is roc_auc, which needs two, use \"roc_auc_ovr\" with chance=0.5, or balanced accuracy with 1 / classes. " if several else "")
                         + "Missing values or text in X can cause this, and so can a fold with one class, as when one person is left out at a time: "
                         "then score the predictions of all folds together, and pass trusted_cv(..., pooled=True, folds=N) as `chance`" + (
            ". y holds text, and some scores need 0 and 1: pass (y == 'case').astype(int), with your own word" if y.dtype.kind in "OSUT" and not several else ""))
    _check_sign(chance, real_score)
    if checkpoint is not None and ("pipeline", 0) not in kept:
        _keep_score(checkpoint, "pipeline", 0, real_score, y)

    def scores(who: str, function: Scorer, numbers: Iterable[int]) -> None:
        """Fill in the scores that are not known yet."""
        tasks = [(i, shuffles[i - 1]) for i in numbers if (who, i) not in kept]
        found = list(mapper(partial(_shuffled_score, function, X, who, n_null, checkpoint), tasks)) if tasks else []
        if len(found) != len(tasks):
            raise ValueError(f"mapper returned {len(found)} scores for {len(tasks)} shuffles")
        if wrong := [score for score in found if not isinstance(score, SupportsFloat)]:
            raise TypeError(f"mapper must return the scores, not {type(wrong[0]).__name__} objects. Pass an executor's `map`, or wait for the results first")
        kept.update({(who, getattr(score, "shuffle", i)): float(score) for (i, _), score in zip(tasks, found)})

    if callable(chance):
        scores("baseline", chance, [1])  # so that a mistake in it shows before the long part
    scores("pipeline", pipeline, range(1, n_null + 1))
    if callable(chance):
        scores("baseline", chance, range(2, n_null + 1))
    null_scores = np.array([kept["pipeline", i] for i in range(1, n_null + 1)])
    baseline = np.array([kept["baseline", i] for i in range(1, n_null + 1)]) if callable(chance) else np.full(n_null, float(chance))
    units = len(y) if groups is None else len(np.unique(groups))
    uneven_rows = 0.0 if groups is None or order is not None or callable(chance) or float(chance) != 0.5 else _uneven_rows(y, groups)
    design = {"rows": len(y), "units": units, "groups": "guessed" if inferred else "none" if groups is None else "given",
              "groups_compared": alike_groups is not None if compare else None,
              "copies_compared": None if individuals is None else looked is not None, "strata": strata is not None, "order": order is not None,
              "chance": kind, "baseline": None if _folds_of(pipeline, len(y)) == _folds_of(chance, len(y)) else _folds_of(chance, len(y)), "n_null": n_null, "alpha": alpha, "seed": int(seed) if isinstance(seed, (int, np.integer)) else str(seed),
              "commonest": _commonest(y), "sorted": in_blocks, "averaged": None if _averages_over_folds(pipeline) else _averages_over_folds(chance), "versions": _versions()}
    return _judge(real_score, null_scores, baseline, alpha, against_function=callable(chance), one_out=_leaves_one_out(chance, len(y), None if compare else strata),
                  inferred_groups=inferred, min_inflation=min_inflation, may_miss_repeats=may_miss_repeats, may_show_signal=may_show_signal, few_arrangements=few_arrangements, alike_groups=alike_groups or 0.0, shared_copies=shared_copies, unsure_copies=unsure_copies, uneven_rows=uneven_rows, design=design)


def _checked_labels(y: Any) -> np.ndarray:
    if isinstance(y, str):
        raise ValueError(f"y is the text {y!r}: pass the column itself, such as table[{y!r}]")
    labels = np.asarray(_as_numpy(y))
    if not labels.size or not labels.ndim:
        raise ValueError(f"y must hold one value per row, not {'nothing' if labels.size == 0 or y is None else repr(y)}")
    if labels.ndim == 2 and labels.shape[1] == 1:
        raise ValueError(f"y has shape {labels.shape}. Pass one column, such as table['outcome'], or y.ravel()")
    _refuse_missing(labels)
    return labels


def _refuse_missing(labels: np.ndarray) -> None:
    if unlabelled := int(np.sum(_missing(labels.ravel()))):
        raise ValueError(f"{unlabelled} rows have no label. Drop them from X, y and groups first")


def _check_settings(pipeline: Any, X: Any, y: np.ndarray, groups: Any, order: Any, n_null: Any, alpha: float, chance: Any,
                    min_inflation: float) -> None:
    """Refuse what cannot work, before any slow run."""
    if not callable(pipeline):
        advice = ("Wrap it: lambda X, y: cross_val_score(model, X, y, scoring=\"roc_auc\").mean()" if hasattr(pipeline, "fit") else
                  "To audit a function, pass the function itself: audit(my_analysis, X, y), not audit(my_analysis(X, y), ...)")
        raise TypeError(f"pipeline must be a function of (X, y) that returns one number, not {type(pipeline).__name__}. {advice}")
    if not hasattr(n_null, "__float__") or np.ndim(n_null) or int(n_null) != n_null or n_null < 2:
        raise ValueError("n_null must be a whole number, at least 2")
    if not isinstance(alpha, SupportsFloat) or not 1e-6 <= float(alpha) <= 0.5:  # beyond these, the limits cross or are infinite
        raise ValueError("alpha must be between 0.000001 and 0.5, such as 0.05")
    if not isinstance(min_inflation, SupportsFloat):
        raise TypeError(f"min_inflation must be a number, not {type(min_inflation).__name__}")
    if not min_inflation >= 0:
        raise ValueError("min_inflation cannot be negative")
    # The same method of the same object is a new object each time that it is looked up.
    one, other = ((each.__self__, each.__func__) if isinstance(each, MethodType) else (each, None) for each in (chance, pipeline))
    if callable(chance) and one[0] is other[0] and one[1] is other[1]:
        raise ValueError("chance is the pipeline itself, so its leaks would cancel out. Pass a cross-validation you trust. If the pipeline is one, "
                         "made by trusted_cv, make a second one with another seed")
    if isinstance(chance, str):
        raise ValueError(f"chance={chance!r}: pass a number, or a function that scores a baseline model on (X, y)")
    if chance is not None and not callable(chance):
        if np.ndim(chance) or not isinstance(chance, SupportsFloat):
            raise TypeError(f"chance must be a number or a function of (X, y), not {type(chance).__name__}. For a model, pass trusted_cv(model, scoring=...)")
        if not np.isfinite(float(chance)):
            raise ValueError("chance must be a finite number, or a function")
    if isinstance(groups, str) and groups != "inferred":
        raise ValueError(f'groups must be one value per row, or "inferred". For a column, pass the column itself, such as table[{groups!r}]')
    if isinstance(groups, str) and order is not None:
        raise ValueError('order needs to know the real series, so it cannot be combined with groups="inferred"')
    if y.ndim == 2 and len(getattr(X, "shape", "ab")) == 1 and getattr(getattr(X, "dtype", None), "kind", "") in ("b", "i", "u", "f"):
        raise ValueError(f"X has one column and y has {y.shape[1]}. Are X and y swapped?")
    _check_length(X, len(y))


def _check_length(X: Any, n: int) -> None:
    """Refuse a table with another number of rows than there are labels. Lists can hold anything that the pipeline unpacks, so only plain rows are counted."""
    rows = int(X.shape[0]) if hasattr(X, "shape") and len(X.shape) else n
    if isinstance(X, list) and X and all(isinstance(row, (list, tuple)) and len(row) == len(X[0]) != n and not hasattr(row[0] if row else 0, "__len__") for row in X):
        rows = len(X)
    if rows != n:
        raise ValueError(f"X has {rows} rows, but y has {n} labels. If the columns of X are the samples, transpose it first")


def _groups_of(chance: Any) -> Any:
    from .baseline import TrustedCV

    return chance.groups if isinstance(chance, TrustedCV) else None


def _splits_single_rows(chance: Any, groups: Any, order: Any, rows: int) -> bool:
    """Whether the baseline is a trusted_cv without groups. Refuse one that takes apart what the audit keeps together, because it would share the leak."""
    from .baseline import TrustedCV

    if not isinstance(chance, TrustedCV):
        return False
    _check_rows(rows, groups=chance.groups)
    given = groups is not None and not isinstance(groups, str) and len(np.unique(np.asarray(groups))) < rows  # some have several rows
    if chance.groups is None and given:
        raise ValueError("the baseline splits single rows, so it would share the leak that this audit looks for. Pass trusted_cv(..., groups=groups)")
    if chance.groups is None and order is not None:
        raise ValueError("trusted_cv deals single rows into random folds, so it learns from neighbouring times and would share the leak that this audit "
                         "looks for. Pass a function that trains on the past only: see \"Time series\" in docs/GUIDE.md")
    if given and len(np.unique(_combinations([groups, chance.groups]))) > len(np.unique(np.asarray(groups))):
        raise ValueError("the baseline splits some of your `groups`, so it could share the leak that this audit looks for. Pass the same groups to trusted_cv")
    return chance.groups is None


def _refuse_groups_of_baseline_alone(chance: Any, y: np.ndarray, strata: Any) -> None:
    """Refuse a trusted_cv that knows of repeats if the audit was told that every row is a different individual (experiments/groups_in_baseline_alone.py).

    A few relatives can share an outcome by chance, so this asks for repeats in a third of the groups, and for one outcome in each. With individuals as `strata`,
    outcomes change within them, and each stratum lies in one group of the baseline. With `order` nothing is refused: the groups can be weeks of one series.
    """
    names = _groups_of(chance)
    if names is None:
        return
    rows = np.unique(_combinations([names]), return_counts=True)[1]
    one_outcome = len(np.unique(_combinations([names, *y.reshape(len(y), -1).T]))) == len(rows)
    parts, blocks = (0, -1) if strata is None else (len(np.unique(_combinations([names, strata]))), len(np.unique(np.asarray(strata))))
    if one_outcome and np.mean(rows > 1) >= 1 / 3 and parts != blocks:
        raise ValueError("trusted_cv has groups in which several rows share one outcome, but audit has none. If these rows belong to one individual, a leak between them would stay "
                         "hidden. Pass the same `groups` to audit, without check_groups=False. That is also right for families or sites"
                         + (". Your strata cut through these groups, so leave `strata` out then" if parts > len(rows) else ""))


def _leaves_one_out(chance: Any, rows: int, strata: Any) -> bool:
    """Whether the baseline is a trusted_cv with one individual per fold. Those folds cannot differ from the ones of a sound analysis that does the same.

    `strata` can be individuals too. A baseline that takes them apart would share the leak of an analysis that does, so equal scores then clear nothing.
    """
    from .baseline import TrustedCV

    if not isinstance(chance, TrustedCV):
        return False
    unit = np.arange(rows) if chance.groups is None else np.asarray(chance.groups)
    whole = strata is None or len(np.unique(_combinations([strata, unit]))) == len(np.unique(np.asarray(strata)))
    return whole and chance.folds == len(np.unique(unit))


def _folds_of(function: Any, rows: int) -> dict[str, Any] | None:
    """How a trusted_cv makes its folds, or None for anything else. Folds of one individual, or of numbers to predict, have no classes to balance."""
    from .baseline import TrustedCV

    if not isinstance(function, TrustedCV):
        return None
    units = rows if function.groups is None else len(np.unique(_combinations([function.groups])))
    balanced = bool(function.balanced) if function._classifies() and function.folds < units else None
    return {"folds": int(function.folds), "balanced": balanced, "pooled": bool(function.pooled)}


def _averages_over_folds(function: Any) -> str | None:
    """What a trusted_cv averages over its folds: "r2" for that and similar scores, or "other". None for anything else, and if it scores all predictions together."""
    from .baseline import NEEDS_CHANGE, TrustedCV

    if not isinstance(function, TrustedCV) or function.pooled:
        return None
    return "r2" if function._needs()[1] is NEEDS_CHANGE else "other"


def _check_baseline_folds(chance: Any, shuffles: list[np.ndarray]) -> None:
    from .baseline import TrustedCV

    if isinstance(chance, TrustedCV):
        chance._check_shuffles(shuffles)


def _check_sign(chance: Any, real_score: float) -> None:
    """Refuse an error that is positive in the pipeline and negative in the baseline, as scikit-learn's own names for errors make it."""
    from .baseline import TrustedCV

    name = chance.scoring if isinstance(chance, TrustedCV) else None
    if isinstance(name, str) and re.match("neg_.*(error|loss|deviance|brier)", name) and real_score > 0:
        raise ValueError(f'the baseline scores with "{name}", which is negative, but the pipeline returned {real_score:.3g}. Return its error as a negative number')


def _in_blocks(X: Any, groups: Any) -> bool | None:
    try:
        return neighbours_alike(X, groups)
    except Exception:  # not a table of numbers, or of a kind that cannot be compared. This is only a hint, so it must not stop the audit
        return None


def _commonest(y: np.ndarray) -> float | None:
    """The share of rows with the commonest outcome: the accuracy of a model that always answers that."""
    count = np.bincount(_combinations(y.reshape(len(y), -1).T))
    return float(count.max() / len(y)) if len(count) <= 10 else None


def _judge(real_score: float, null_scores: np.ndarray, baseline: np.ndarray, alpha: float, against_function: bool, one_out: bool = False, **known: Any) -> AuditResult:
    """Compare the null scores with chance: a one-sided t interval for the mean difference."""
    n_null = len(null_scores)
    gain, rounding = null_scores - baseline, _rounding(null_scores, baseline)
    standard_error = gain.std(ddof=1) / np.sqrt(n_null)
    level = float(baseline.mean())
    lower_bound = level + gain.mean() - stats.t.ppf(1 - alpha, n_null - 1) * standard_error
    below_chance = bool(gain.mean() + stats.t.ppf(0.999, n_null - 1) * standard_error < -rounding)
    if below_chance:
        cause = (
            "This happens when lower scores are better (return errors as negative numbers) or when the pipeline overfits more "
            "than the baseline. So does another number of folds than in the baseline, or folds that do not balance the classes as it does" + ("" if not known["design"]["strata"] or known["design"]["order"] else
                               ". So does an analysis that splits the rows differently from the baseline: shuffle the folds if the table is sorted by site, "
                               "and keep each person in one fold") if against_function else
            f"Scoring the predictions of all folds together does this to an AUC: {POOLED[0].lower()}{POOLED[1:]}. If the score is not an AUC, "
            "pass a baseline function as `chance`" + ("" if not known["design"]["strata"] else
                             ". Shuffling within small strata does it too: pass trusted_cv(...) with your groups as `chance`, once your analysis keeps each group in one fold too"))
        warnings.warn(
            f"null scores average {null_scores.mean():.3g}, clearly below chance ({level:.3g}), and that can hide a leak of "
            f"similar size. {cause}.", stacklevel=3)
    return AuditResult(
        real_score, null_scores, level, float(lower_bound), below_chance=below_chance,
        same_as_baseline=against_function and not one_out and bool(np.all(np.abs(gain) <= rounding)), ahead=int(np.sum(gain > rounding)), **known)


@contextmanager
def _own_copy(X: Any, warn: bool = False) -> Iterator[Any]:
    """A copy for one run. Afterwards its handles on files are closed, or they would keep your file locked."""
    opened: list[Any] = []
    try:
        yield _copy(X, warn, opened)
    finally:
        for file in opened:
            with suppress(Exception):  # closed or moved by the function
                file.close()


def _copy(X: Any, warn: bool = False, opened: list[Any] | None = None) -> Any:
    """A deep copy in which sparse tables, DataFrames and AnnData objects, also those inside lists and dicts, are copied by their own `copy`.

    A subset of an AnnData object, or of the table in one, needs that: `deepcopy` gives the whole table that it was taken from. What cannot be copied, such as an open
    file, is passed on as it is. Everything around it is still copied, and with `warn` a warning names it. `opened` gets the handles on files that the copy opened.
    """
    copied: dict[int, Any] = {}
    waiting, seen, others, writable = [X], set(), [], False
    shared: dict[str, None] = {}
    while waiting:
        part = waiting.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        if _copies_itself(part):
            on_disk = getattr(part, "isbacked", False)
            try:
                copied[id(part)], whole = _copy_beside_file(part, opened) if on_disk else (part.copy(), True)
            except Exception:
                copied[id(part)], whole = part, False
            if not whole:
                shared[type(part).__name__] = None
            if on_disk and getattr(getattr(part, "file", None), "_filemode", None) != "r":
                writable = True
        elif isinstance(part, dict):
            waiting.extend(part.values())
        elif isinstance(part, (list, tuple)):
            waiting.extend(part)
        else:
            others.append(part)
            writable = writable or _writes_to_a_store(part)
    if writable and warn:
        warnings.warn("The table in X stays in a file that is open for writing, so what your function writes into that table goes into your file. Open it with "
                      "'r' (backed='r' for an AnnData object), or load it into memory first", stacklevel=2)
    try:
        result = deepcopy(X, dict(copied))  # which takes the parts that are already copied from here
    except Exception:
        alive = []
        for part in others:
            trial = dict(copied)
            try:
                deepcopy(part, trial)
                alive.append(trial.pop(id(trial), None))  # deepcopy keeps what it met there, so that no other object gets the same id
                copied = trial  # what several parts hold is copied once
            except Exception:
                copied[id(part)] = part
                if not _only_read(part):
                    shared[type(part).__name__] = None
        try:
            result = deepcopy(X, copied)
        except Exception:
            result, shared = X, {} if _only_read(X) else {type(X).__name__: None}
    if shared and warn:
        warnings.warn(f"X holds something that cannot be copied ({', '.join(shared)}), so every run gets the same one. If your function changes it, that changes yours, "
                      "and later runs see it. If it does, pass row numbers, np.arange(len(y)), and let the function load those rows", stacklevel=2)
    return result


def _copies_itself(part: Any) -> bool:
    try:
        return bool(sparse.issparse(part) or hasattr(part, "iloc") or (hasattr(part, "obs_names") and hasattr(part, "copy")))
    except Exception:  # an object that cannot even be asked
        return False


def _copy_beside_file(cells: Any, opened: list[Any] | None) -> tuple[Any, bool]:
    """An AnnData object whose table stays in its file cannot be copied whole. What it holds in memory can, and only what lies in the file is shared.

    It also says whether that worked for every part.
    """
    if getattr(cells, "is_view", False):  # a part, as in cells[good]: anndata refuses only some changes to it, so take the same part of a copy
        from pandas import DataFrame

        source, whole = _copy_beside_file(cells._adata_ref, opened)
        mine = source[cells._oidx, cells._vidx]
        # It still refuses X.obs["disease"] = y, and should: a part of this part would hold the old outcomes again.
        mine._obs, mine._var = (type(table)(DataFrame(table).copy(), view_args=(mine, name)) for name, table in (("obs", cells.obs), ("var", cells.var)))
        mine._uns = deepcopy(dict(cells.uns))
        return mine, whole
    mine, whole = copy(cells), True
    mine.obs, mine.var = cells.obs.copy(), cells.var.copy()
    for name in ("uns", "obsm", "varm", "obsp", "varp", "layers"):
        try:
            parts = {key: value for key, value in dict(getattr(cells, name)).items() if key is not None}  # None is the table itself, which anndata finds in the file
            setattr(mine, name, {key: value if _lies_in_a_file(value) else deepcopy(value) for key, value in parts.items()})
            whole = whole and all(_only_read(value) for value in parts.values() if _lies_in_a_file(value))
        except Exception:
            whole = False
    try:  # with one handle for all, a function that writes the object to another file would point yours there too
        mine.file = type(cells.file)(mine, cells.file.filename, cells.file._filemode)
        if opened is not None:
            opened.append(mine.file)
    except Exception:
        whole = False
    if getattr(cells, "raw", None) is not None:
        try:
            mine._raw = type(cells.raw)(mine, None, cells.raw.var.copy(), {key: deepcopy(value) for key, value in dict(cells.raw.varm).items()})
        except Exception:
            whole = False
    return mine, whole


def _lies_in_a_file(value: Any) -> bool:
    """Whether this is a table of h5py, or anndata's sparse table in a group of h5py or zarr."""
    library = type(value).__module__.partition(".")[0]
    return library in ("h5py", "zarr") or (library == "anndata" and type(value).__name__.endswith("Dataset"))


def _only_read(part: Any) -> bool:
    """Whether this is a table or group of h5py or zarr, or anndata's sparse table in one, that nobody can change through it."""
    try:
        part = getattr(part, "group", part)
        library = type(part).__module__.partition(".")[0]
        return bool(library == "h5py" and part.file.mode == "r" or library == "zarr" and part.read_only)
    except Exception:  # a file that is closed
        return False


def _writes_to_a_store(part: Any) -> bool:
    """Whether this is a table or group of zarr that is open for writing. A copy of it is only another handle on the same files."""
    try:
        return (type(part).__module__.partition(".")[0] == "zarr" and not part.read_only
                and "Memory" not in type(part.store).__name__ and type(part.store).__name__ not in ("dict", "KVStore"))
    except Exception:  # something else of zarr
        return False


def _score(function: Callable[[Any, np.ndarray], Any], X: Any, y: np.ndarray, who: str, warn: bool = False) -> float:
    """One call on fresh copies, so a pipeline that edits its data cannot affect the next call."""
    with _own_copy(X, warn) as mine:
        score = function(mine, y.copy("K"))
    if score is None or isinstance(score, (str, bytes, dict)):
        raise TypeError(f"the {who} must return one number, but returned {'None' if score is None else type(score).__name__}")
    if np.prod(np.shape(score)) != 1:
        raise ValueError(f"the {who} must return one number, but returned {np.shape(score)}. Is a .mean() missing?")
    return float(score if np.shape(score) == () else np.ravel(score)[0])


class _Score(float):
    """A score that knows its shuffle, because a mapper may return the scores in any order. The pipeline and its baseline are compared shuffle by shuffle."""

    shuffle: int


def _shuffled_score(function: Scorer, X: Any, who: str, n_null: int, checkpoint: str | Path | None, task: tuple[int, np.ndarray]) -> _Score:
    """The score of the pipeline or the baseline on one shuffle. One that is not a number stops the audit at once, not after hours of other runs."""
    number, y = task
    try:
        score = _score(function, X, y, who)
    except Exception as error:  # what add_note does, which Python 3.10 lacks. Newer ones print it
        vars(error).setdefault("__notes__", []).append(f"deadsalmon: this happened in the {who}, on shuffle {number} of {n_null}")
        raise
    if not np.isfinite(score):
        raise ValueError(
            f"the {who} gave a non-finite score on shuffle {number} of {n_null}. A shuffle can leave a "
            "fold with only one class when groups differ in size: use StratifiedGroupKFold (without shuffle=True before "
            "scikit-learn 1.8), fewer folds, or a score that copes with that. If one outcome is rare, use trusted_cv as your analysis, "
            "and as `chance` with another seed, and leave out balanced=False in both")
    if checkpoint is not None:
        _keep_score(checkpoint, who, number, score, y)
    numbered = _Score(score)
    numbered.shuffle = number
    return numbered


def _keep_score(file: str | Path, who: str, number: int, score: float, labels: np.ndarray) -> None:
    """Add one line. Several processes can do this at once, because each line is short and written in one go."""
    with open(file, "a", encoding="utf-8") as lines:
        lines.write(json.dumps({"who": who, "shuffle": number, "score": score, "labels": _checksum(labels)}) + "\n")


def _kept_scores(file: Path, X: Any, y: np.ndarray, shuffles: list[np.ndarray], version: str) -> dict[tuple[str, int], float]:
    """The finished scores in the file, by who gave them and for which shuffle, 0 for the real labels. Starts a new file if there is none."""
    audited = _fingerprint(X, y, shuffles[0]) + version
    text = file.read_text(encoding="utf-8", errors="replace") if file.exists() else ""
    if not text:
        file.write_text(json.dumps({"audited": audited}) + "\n", encoding="utf-8")
        return {}
    first, *lines = text.splitlines()
    other = f"{file} belongs to another audit, with other data, groups, seed or script, or is not a file of kept scores. Name a new file as checkpoint"
    if first != json.dumps({"audited": audited}):
        raise ValueError(other)
    if not text.endswith("\n"):  # the last audit was stopped while it wrote
        with open(file, "a", encoding="utf-8") as rest:
            rest.write("\n")
    kept = {}
    expected = [_checksum(labels) for labels in (y, *shuffles)]
    for line in lines:
        try:
            each = json.loads(line)
            who, number, score, labels = str(each["who"]), int(each["shuffle"]), float(each["score"]), each["labels"]
        except (KeyError, TypeError, ValueError):  # a broken line: that score is worked out again
            continue
        if number < len(expected):
            if labels != expected[number]:  # the first shuffle can agree by chance
                raise ValueError(other)
            kept[who, number] = score
    return kept


def _checksum(labels: np.ndarray) -> str:
    found = sha256()
    _add_to(found, labels)
    return found.hexdigest()[:16]


def _fingerprint(X: Any, y: np.ndarray, shuffled: np.ndarray) -> str:
    """Differs between audits of different data, and between different shuffles."""
    found = sha256()
    _add_to(found, y)
    _add_to(found, shuffled)
    if not _add_to(found, X):
        warnings.warn("checkpoint keeps the scores, but X holds something that cannot be compared, so changes in X will go unnoticed. "
                      "Name a new file after any change", stacklevel=4)
    return found.hexdigest()


class _Stable(pickle.Pickler):
    """Writes sets and torch tensors inside an object by their checksum, because pickle writes them differently in every process."""

    def persistent_id(self, part: Any) -> str | None:
        if not isinstance(part, (set, frozenset)) and not (hasattr(type(part), "detach") and hasattr(type(part), "numpy")):
            return None
        found = sha256()
        if not _add_to(found, part):
            raise TypeError("this cannot be compared")
        return found.hexdigest()


def _pickled(part: Any) -> bytes:
    file = BytesIO()
    _Stable(file).dump(part)
    return file.getvalue()


def _values_and_kind(column: Any) -> list[Any]:
    """The values of a pandas column or index, and what pandas takes them for: a category column can be treated differently, also by its order."""
    kind = column.dtype
    levels = [kind.categories.to_numpy(), bool(kind.ordered)] if hasattr(kind, "categories") else []
    return [str(kind), levels, column.to_numpy()]


def _add_to(found: Any, part: Any) -> bool:
    """Add every name and value in X to a checksum, however they are stored. False if something in it could not be read."""
    try:
        part = _as_numpy(part)
        rows = part.tocsr() if sparse.issparse(part) else None
    except Exception:  # torch's sparse tensors, and sparse arrays with three dimensions
        return False
    found.update(f"<{type(part).__name__}".encode())
    if rows is not None:
        part = [rows.shape, rows.indptr, rows.indices, rows.data]
    elif hasattr(part, "iloc"):  # a pandas table or column
        columns = [part] if part.ndim == 1 else [part.iloc[:, i] for i in range(part.shape[1])]
        part = [_values_and_kind(part.index), *((column.name, _values_and_kind(column)) for column in columns)]
    elif hasattr(part, "obs_names"):  # an AnnData object, or several in one
        part = {name: getattr(part, name, None) for name in ("X", "obs", "var", "layers", "obsm", "varm", "obsp", "varp", "uns", "mod")} | {
            "raw": getattr(getattr(part, "raw", None), "X", None)}
    elif isinstance(part, np.ndarray) and part.dtype.hasobject:
        part = [part.shape, part.ravel().tolist()]
    if isinstance(part, np.ndarray):
        found.update(f"{part.dtype}{part.shape}".encode())
        found.update(np.ascontiguousarray(part).tobytes())
        return True
    if isinstance(part, Mapping):
        part = list(part.items())
    if isinstance(part, (set, frozenset)):  # text in a set has another order in every process
        members = [(sha256(), each) for each in part]
        readable = all([_add_to(checksum, each) for checksum, each in members])
        found.update("".join(sorted(checksum.hexdigest() for checksum, _ in members)).encode())
        return readable
    if isinstance(part, (list, tuple)):
        found.update(f"{len(part)}".encode())
        return all([_add_to(found, each) for each in part])  # not all(each for ...), which would stop at the first
    try:
        found.update(repr(part).encode() if isinstance(part, (str, bytes, int, float, np.generic, type(None))) else _pickled(part))
    except Exception:
        return False
    return True


def _level(alpha: float) -> str:
    """The confidence that belongs to `alpha`, such as 95% or 99.5%, never rounded up to 100%."""
    return f"{100 * (1 - alpha):.6g}%"


def _combinations(columns: Iterable[Any]) -> np.ndarray:
    """A number per row, shared by the rows that agree in every column. Older numpy cannot compare whole rows of text."""
    codes = np.stack([np.unique(np.asarray(column), return_inverse=True)[1] for column in columns])
    return np.unique(codes, axis=1, return_inverse=True)[1].ravel()


def _infer_units(X: Any, y: np.ndarray, strata: Any = None) -> np.ndarray:
    """Guessed groups that can be shuffled: a guess that mixes labels or strata is split."""
    try:
        found = find_groups(X)
    except (IndexError, TypeError, ValueError) as error:
        raise ValueError(f'groups="inferred" needs numeric columns, or a DataFrame ({error})') from None
    if not found.suspicious:
        reason = "found no repeats" if found.checked else "could not check this table and assumed no repeats"
        warnings.warn(f"deadsalmon {reason}, so rows are shuffled one by one", stacklevel=3)
    outcome = _combinations(y.reshape(len(y), -1).T)
    keys = [found.groups, outcome] if strata is None else [found.groups, outcome, strata]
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


def _repeats_left_alone(guessed: np.ndarray, units: np.ndarray) -> float:
    """Share of rows that were guessed to have repeats but no longer move with any other row."""
    def size(names: np.ndarray) -> np.ndarray:
        _, unit, count = np.unique(names, return_inverse=True, return_counts=True)
        return count[unit.ravel()]

    return float(np.mean((size(guessed) > 1) & (size(units) == 1)))


def _warn_if_repeated(X: Any) -> None:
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
    elif found.copies:
        warnings.warn(
            f"{found.copies} rows are exact copies of another row, IDs aside. If a copy is in training and its twin in test, that is a leak that this audit "
            "cannot see. Drop the copies, or give them one value in `groups`", stacklevel=3)


def _said_to_differ(chance: Any, strata: Any, rows: int) -> np.ndarray:
    """Who is who if check_groups=False says that every row, or every value of `strata`, is another individual. With `strata`, the baseline can know which of the two."""
    from .baseline import TrustedCV

    return np.arange(rows) if strata is None or not isinstance(chance, TrustedCV) or chance.groups is None else np.asarray(chance.groups)


def _shared_copies(X: Any, groups: Any, given: bool, strata: Any) -> tuple[int, int] | None:
    """How many rows are exact copies of a row in another group, and how many more equal one but may do so by chance, or None if they could not be compared. One individual under two names has such rows if a record was entered twice."""
    try:
        found = copies_between(X, groups, None if given else strata)
    except Exception:  # not a table, or one that cannot be read. This must not stop the audit
        return None
    if found and found[0]:
        warnings.warn(_copies_found(found[0], given, strata is not None), stacklevel=3)
    return found


def _copies_found(copies: int, given: bool, strata: bool) -> str:
    """What copies mean, and the way out if they are different individuals. `given` and `strata` say whether the user passed `groups` and `strata`."""
    return (f"{copies} rows are exact copies of {'a row in another group' if given else 'another row'}, IDs aside. If a copy is in training and its twin in test, that is a leak that this "
            "audit cannot see. Drop the copies, or give them one value in `groups`. Several failed or blank samples that were filled in column by column are also equal: drop those. "
            + ("If the strata are the individuals, pass trusted_cv(..., groups=strata) as `chance`, and give copies one value in `strata`. " if strata and not given else "") + "If they really are different individuals, "
            + ("pass check_groups=False" if given else "pass groups=np.arange(len(y)) together with check_groups=False"))


def _uneven_rows(y: np.ndarray, groups: Any) -> float:
    """How far an AUC over rows gets above 0.5 on shuffled outcomes if it only ranks the individuals by their number of rows.

    Outcomes move between individuals, but the AUC counts rows. If few individuals have the rarer outcome, how much each of them counts depends on how many rows
    the others among them have, and then ranking by the number of rows is not neutral any more. A feature that follows this number does that without a leak.
    Takes the average over five folds that balance the individuals, as far as there are enough of them. With several outcomes or columns, it is their average, as in the usual
    AUC over all of them (experiments/uneven_rows.py).
    """
    _, first, rows = np.unique(np.asarray(groups), return_index=True, return_counts=True)
    if rows.min() == rows.max():
        return 0.0
    people = (np.bincount(_combinations([column])) for column in y[first].reshape(len(first), -1).T)  # with each value of a column
    each = [np.mean([_ranked_by_rows(rows, int(cases)) for cases in (count if len(count) > 2 else count[:1])]) for count in people if 1 < len(count) <= 10]
    return float(np.mean(each)) if each else 0.0


def _ranked_by_rows(rows: np.ndarray, cases: int) -> float:
    """The distance from 0.5 of that average AUC, if `cases` of the individuals are drawn at random."""
    rows, people, folds = np.sort(rows)[::-1], len(rows), min(5, cases, len(rows) - cases)
    draws = min(1000, max(2, 1_000_000 // people))
    size = np.unique(rows, return_inverse=True)[1].ravel()
    drawn = np.random.default_rng(0).permuted(np.tile(np.arange(people), (draws, 1)), axis=1)
    place = np.arange(people)  # the first ones are the cases
    for part in (drawn[:, :cases], drawn[:, cases:]):  # folds of whole people spread the rows evenly: deal out the largest first, cases from one end and others from the other
        part.sort(axis=1)
    fold = np.where(place < cases, place, folds - 1 - (place - cases)) % folds
    cell = (np.arange(draws)[:, None] * folds + fold) * (size.max() + 1) + size[drawn]
    shape = (draws * folds, size.max() + 1)
    case, other = (np.bincount(cell[:, part].ravel(), rows[drawn[:, part]].ravel(), shape[0] * shape[1]).reshape(shape) for part in (place < cases, place >= cases))
    larger = other.sum(axis=1, keepdims=True) - other.cumsum(axis=1)
    auc = (case * (larger + other / 2)).sum(axis=1) / (case.sum(axis=1) * other.sum(axis=1))
    return float(abs(auc.mean() - 0.5))


def _alike_groups(X: Any, groups: Any, strata: Any) -> float | None:
    """The share of groups that look like another group, 0 when too few do to suspect one individual under two names, or None if it cannot be judged.

    Looks for repeats among the averages of the groups. Only a clear likeness is noticed (experiments/split_ids.py).
    """
    try:
        values = _numbers(X)
        names, unit = np.unique(np.asarray(groups), return_inverse=True)
        if len(values) != len(unit) or not values.size:
            return None
        if strata is not None:  # a site makes its individuals alike
            values = _averages(values, _combinations([strata]), subtract=True)
        averages = _averages(values, unit.ravel())
        found = find_groups(averages)
    except (IndexError, TypeError, ValueError):  # not a table of numbers
        return None
    if not found.suspicious:
        return 0.0 if found.checked else None
    averages = averages[:, averages.std(axis=0) > 1e-9 * np.abs(averages).max(axis=0)]  # a visit number has the same average for everyone
    alike = np.corrcoef((averages - averages.mean(axis=0)) / averages.std(axis=0))
    np.fill_diagonal(alike, -1)
    first, second = names[sorted(np.unravel_index(np.argmax(alike), alike.shape))]
    warnings.warn(
        f"{found.linked:.0%} of the groups look like another group, for example {first} and {second}. Are they the same individual under two names? "
        "That would hide a leak. Groups from one tissue or batch can look alike too. Squares and products of a few standardised columns do as well. If all are different individuals, pass check_groups=False", stacklevel=3)
    return found.linked


def _averages(values: np.ndarray, unit: np.ndarray, subtract: bool = False) -> np.ndarray:
    """The average row of each unit, or every row minus the average of its unit."""
    total = np.zeros((unit.max() + 1, values.shape[1]))
    np.add.at(total, unit, values)
    average = total / np.bincount(unit)[:, None]
    return values - average[unit] if subtract else average


def _few_arrangements(y: np.ndarray, groups: Any, strata: Any, against_function: bool) -> bool:
    """Whether there are so few ways to hand out the labels that shuffles often repeat each other.

    A baseline that picks its folds from the labels then repeats its scores, and that needs a slightly stricter limit
    (experiments/few_individuals_baseline.py).
    """
    ways = _arrangements(y, groups, strata)
    if ways > FEW_ARRANGEMENTS + 0.5 or (ways > FEW_ARRANGEMENTS - 0.5 and not against_function):
        return False
    warnings.warn(
        f"there are only {ways:.0f} ways to hand out these outcomes, because so few {'rows' if groups is None else 'groups'} can swap them. Shuffled "
        "outcomes then often repeat each other or equal the real ones, so an excess proves nothing", stacklevel=3)
    return True


def _still_alike(y: np.ndarray, shuffles: list[np.ndarray]) -> bool:
    """Whether shuffled labels often line up with the real ones, which carries real signal into the null."""
    alike = 0.0
    for i, column in enumerate(y.reshape(len(y), -1).T):
        values, codes = np.unique(column, return_inverse=True)
        if len(values) > 1:
            columns = (labels.reshape(len(y), -1)[:, i] for labels in shuffles)
            alike = max(alike, np.mean([abs(np.corrcoef(codes, np.searchsorted(values, labels))[0, 1]) for labels in columns]))
    if alike <= 0.3:
        return False
    warnings.warn(
        f"shuffled outcomes still resemble the real ones (average correlation {alike:.2f}), because the guess found only a few "
        "groups. They may be the outcomes themselves. Genuine signal can then look like inflation", stacklevel=3)
    return True


def _arrangements(y: np.ndarray, groups: Any, strata: Any) -> float:
    """In how many different ways the labels can be handed out to the units, within each stratum."""
    first = np.arange(len(y)) if groups is None else np.unique(groups, return_index=True)[1]
    outcome = _combinations(y[first].reshape(len(first), -1).T)
    stratum = np.zeros(len(first), dtype=int) if strata is None else _combinations([np.asarray(strata)[first]])
    log = sum(gammaln(np.sum(stratum == name) + 1) - gammaln(np.bincount(outcome[stratum == name]) + 1).sum() for name in np.unique(stratum))
    return float(np.exp(min(log, 50.0)))


def _rounding(*scores: ArrayLike) -> float:
    """Scores that differ by less are the same score, computed in another order. The limit follows the size of the scores."""
    return 1e-9 * max(float(np.max(np.abs(np.asarray(each)))) for each in scores)


def _shares_differ(y: np.ndarray, strata: Any, groups: Any) -> bool:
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


def _check_labels_can_move(y: np.ndarray, groups: Any, strata: Any, order: Any) -> None:
    """A stratum, or with `order` a series, whose labels are all the same comes out unchanged."""
    if order is None:
        within, one, several, moving = strata, "stratum", "strata", "Shuffling"
    else:
        within, one, several, moving = groups, "series", "series", "Rotating"
    within = np.zeros(len(y), dtype=int) if within is None else np.asarray(within)
    stuck, y = np.zeros(len(y), dtype=bool), _combinations(y.reshape(len(y), -1).T)
    for name in np.unique(within):
        rows = within == name
        stuck[rows] = len(np.unique(y[rows])) == 1
    if stuck.all():
        raise ValueError(f"no label can move: every row in each {one} has the same label")
    if stuck.any():
        warnings.warn(
            f"{stuck.mean():.0%} of rows are in {several} where every label is the same. {moving} leaves them "
            f"unchanged, so scores above chance may come from the {several}.", stacklevel=3)


def _versions() -> dict[str, str]:
    """What ran the audit, for a saved result."""
    found = {"deadsalmon": _version(), "numpy": np.__version__}
    for name in ("scipy", "pandas", "scikit-learn"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def _version() -> str:
    from . import __version__

    return __version__
