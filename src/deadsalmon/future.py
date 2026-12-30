"""Does a forecast use labels from the future? It gives evidence for a leak, and never clears a forecast."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from .core import (
    _check_length,
    _check_rows,
    _check_same_order,
    _checked_labels,
    _own_copy,
)
from .groups import _as_numpy


@dataclass(frozen=True, eq=False)
class FutureCheck:
    """What `check_future` found. `print(result)` says it in words."""

    moved: float | None
    """The largest share of earlier predictions that changed, every time, when only labels of later rows did. None if this could not be tried:
    the forecast gives other predictions on the same labels, or no prediction has two later rows with different labels to shuffle."""
    correlations: np.ndarray
    """For each shuffle, how well the predictions follow the labels of the rows that come next: on average 0 or less for a forecast that only
    knows the past, and about 1 for one that knows the labels of every step. Empty if `moved` decided."""
    lower_bound: float
    """One-sided lower confidence bound on their mean. Without later labels it lies below 0 with a probability of about 1 - alpha."""
    series: int = 1
    """How many series there were."""

    @property
    def uses_future(self) -> bool:
        """The predictions depend on labels of later rows. False does not clear the forecast."""
        return bool(self.moved) or self.lower_bound > 0

    def __str__(self) -> str:
        if self.moved:
            share = "less than 1%" if self.moved < 0.01 else f"{self.moved:.0%}"
            return (f"uses the future: {share} of earlier predictions changed when only the labels of later rows did. "
                    "Train only on rows before the ones you predict.")
        found = f"correlation {self.correlations.mean():+.3f} over {len(self.correlations)} shuffles"
        if self.uses_future:
            other = " With so few series, a forecast that holds out whole series can also cause this without a leak." if 1 < self.series <= 10 else ""
            return f"uses the future: predictions follow the labels of later rows ({found}). Train only on rows before the ones you predict.{other}"
        weaker = (" A stronger check, which changes only later labels, was not possible. It needs a forecast that gives the same predictions on the same "
                  "labels, and predictions with at least two later rows whose labels differ. Fix its random numbers if it has any.") if self.moved is None else ""
        return (f"cannot tell: no use of later rows was seen ({found}). That does not clear the forecast.{weaker} If an outcome covers several steps, its "
                "last part is not known yet when the next row is predicted, and only audit(..., order=...) can show that leak.")


def check_future(forecast: Callable[[Any, np.ndarray], ArrayLike], X: Any, y: ArrayLike, *, order: ArrayLike, groups: ArrayLike | None = None,
                 n_null: int = 20, steps: int = 5, alpha: float = 0.05, seed: int = 0) -> FutureCheck:
    """Find out whether a forecast learns from labels of later rows, as it does when folds are shuffled in time.

    First, the labels after a certain time are shuffled among themselves, and nothing else. No earlier prediction may move. That needs a
    forecast that gives the same predictions on the same labels, so fix its random numbers. Do not reach that with a cache of earlier answers:
    it hides random numbers that are not fixed. If nothing moved, or this could not be tried, labels are shuffled row by row, so that no label
    says anything about its neighbours. A forecast that only knows the past then cannot follow the labels that come next.
    Slowly changing features do not cause false alarms here, as they do in `audit` with `order`.

    Parameters
    ----------
    forecast
        A function of (X, y) that returns one prediction per row, and nan for rows that it does not predict. Higher must mean a higher outcome,
        so for two classes return a probability or a score.
    X
        The features, as your forecast takes them.
    y
        The outcome, one number or one of two classes per row.
    order
        Time or position, one value per row.
    groups
        Which series each row belongs to, if there are several.
    n_null
        The number of shuffles.
    steps
        How many of the following rows to look at. Series that are shorter count with the steps they have.
    alpha
        About how often a forecast that only knows the past may be accused by chance. With few shuffles or predictions it can be twice as often,
        and with 10 series or fewer even more often for one that holds out whole series.
    seed
        Picks the shuffles.

    Returns
    -------
    FutureCheck
        `print` it, or use `uses_future`. It can only show a leak: False never clears a forecast.
    """
    if not callable(forecast):
        raise TypeError(f"forecast must be a function of (X, y) that returns one prediction per row, not {type(forecast).__name__}")
    _check_same_order({"X": X, "y": y, "groups": groups, "order": order})
    y, order, groups = _checked_labels(y), _as_numpy(order), _as_numpy(groups)
    _check_length(X, len(y))
    if y.ndim != 1:
        raise ValueError("check_future needs one outcome per row")
    _check_rows(len(y), order=order, groups=groups)
    if n_null != int(n_null) or n_null < 2 or steps != int(steps) or steps < 1:
        raise ValueError("n_null must be a whole number, at least 2, and steps one of at least 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, such as 0.05")
    n_null, steps = int(n_null), int(steps)
    kinds, codes = np.unique(y, return_inverse=True)
    if len(kinds) > 2 and isinstance(kinds[0], (str, bytes)):
        raise ValueError(f"y holds text with {len(kinds)} different values, and their order is not known. Pass numbers in the right order, or one class against the rest")
    codes = codes.astype(float)
    series = np.zeros(len(y), dtype=int) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
    when = np.unique(np.asarray(order), return_inverse=True)[1].ravel()
    rows = np.lexsort((when, series))
    pairs = []
    for step in range(1, steps + 1):
        now, later = rows[:-step], rows[step:]
        same = (series[now] == series[later]) & (when[now] < when[later])
        pairs.append((now[same], later[same]))

    def predict(labels: np.ndarray, warn: bool = False) -> np.ndarray:
        try:
            with _own_copy(X, warn) as mine:
                answer = forecast(mine, labels.copy())
        except (IndexError, ValueError) as error:  # what models say when they meet one class
            raise ValueError(f"the forecast failed on shuffled labels: {error}. If a training period can hold only one class, return nan for the "
                             "rows it would predict") from error
        try:
            predicted = np.asarray(answer, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"forecast must return numbers: for two classes a probability or a score, not the class names ({error})") from None
        if predicted.shape != (len(y),):
            raise ValueError(f"forecast must return one prediction per row: expected {len(y)} values, got shape {predicted.shape}")
        return predicted

    rng = np.random.default_rng(seed)
    moved = _moved_by_later_labels(predict, y[rng.permutation(len(y))], series, when, rng)
    if moved:
        return FutureCheck(moved, np.empty(0), float("nan"), int(series.max()) + 1)
    predictions, surprises = np.empty((n_null, len(y))), np.empty((n_null, len(y), steps))
    for i in range(n_null):
        shuffled = rng.permutation(len(y))
        predictions[i] = predict(y[shuffled])
        surprises[i] = _surprises(codes[shuffled], pairs, when)
    found = _follow(predictions, surprises) / (codes.std() or 1)
    margin = stats.t.ppf(1 - alpha, n_null - 1) * found.std(ddof=1) / np.sqrt(n_null)
    return FutureCheck(moved, found, float(found.mean() - margin), int(series.max()) + 1)


def _moved_by_later_labels(predict: Callable[..., np.ndarray], labels: np.ndarray, series: np.ndarray, when: np.ndarray,
                           rng: np.random.Generator) -> float | None:
    """The largest share of predictions up to a cut that change when the labels after it are shuffled among themselves.

    None if the same labels do not give the same predictions, or if no cut leaves different labels to shuffle. Up to four cuts are made in each of
    five series, the last one as late as possible, those with the most predictions first, one series at a time, because the labels of another series are not later ones. Labels only trade
    places: a new one would change how many cases a series has, and folds that balance the outcomes would then change without any leak. A single
    series has no such folds, so its later labels are drawn anew. That also shows a leak through the average or spread of all its labels.
    A forecast with random numbers can give the same answer twice by luck, as a decision tree without `random_state` does. So the largest
    change counts only if both sets of labels give their own answer four more times.
    """
    before = predict(labels, warn=True)
    if _differ(before, predict(labels)).any():
        return None
    most, after, moving = 0.0, before, labels
    tried: set[int] = set()
    fresh, late = np.random.default_rng(0), np.random.default_rng(1)  # their own, so that the shuffles after this stay the same
    for name in np.argsort(-np.bincount(series[np.isfinite(before)], minlength=1), kind="stable"):
        if len(tried) == 5:
            break
        rows = np.flatnonzero(series == name)
        predicted = rows[np.isfinite(before[rows])]
        times = np.unique(when[predicted])
        last = (int(np.searchsorted(times, np.sort(when[rows])[-2])) if len(rows) > 1 else 0) - 1  # the last one with two later rows
        if last < 0:
            continue
        cuts = np.unique(times[np.minimum([len(times) // 3, 2 * len(times) // 3], last)])
        while last > 0 and len(np.unique(labels[rows[when[rows] > times[last]]])) == 1:
            last -= 1  # the latest cut with something to shuffle after it
        extra = np.setdiff1d(times[[(2 * len(times) // 3 + last) // 2, last]], cuts)
        for cut in [*cuts, *extra[extra > cuts[-1]]]:
            later, changed = rows[when[rows] > cut], labels.copy()
            if len(np.unique(labels[later])) == 1:
                continue
            shuffler, drawer = (rng, fresh) if cut in cuts else (late, late)
            while (changed == labels).all():
                changed[later] = labels[shuffler.permutation(later)]
                if series.max() == 0:
                    changed[later] = labels[drawer.integers(len(labels), size=len(later))]
            tried.add(int(name))
            found = predict(changed)
            share = float(_differ(before, found)[predicted[when[predicted] <= cut]].mean())
            if share > most:
                most, after, moving = share, found, changed
    if most and any(_differ(before, predict(labels)).any() or _differ(after, predict(moving)).any() for _ in range(4)):
        return None
    return most if tried else None


def _differ(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Which predictions are clearly different. A row that only one of them predicts says nothing."""
    size = max(float(np.max(np.abs(each[np.isfinite(each)]), initial=0)) for each in (first, second))
    return np.asarray(np.isfinite(first) & np.isfinite(second) & (np.abs(first - second) > 1e-9 * size))


def _surprises(labels: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]], when: np.ndarray) -> np.ndarray:
    """For each row and step, how far the label that comes then lies above the average of all later ones. nan if none comes, or no other later one.

    A shuffle deals out a fixed set of labels: after many high ones, fewer are left. So a sound rule that bets on reversal would follow the
    labels themselves. But whatever a forecast knows about the past, the next label is on average the mean of those still to come. The later
    rows of all series count here: a leak through the average of a whole series would not show against the later rows of that series alone.
    """
    rows = np.argsort(when, kind="stable")
    total = np.r_[0, np.cumsum(labels[rows])]
    first = np.searchsorted(when[rows], when, side="right")
    left = len(labels) - first
    to_come = (total[-1] - total[first]) / np.maximum(left, 1)
    found = np.full((len(labels), len(pairs)), np.nan)
    for step, (now, later) in enumerate(pairs):
        found[now, step] = np.where(left[now] > 1, labels[later] - to_come[now], np.nan)
    return found


def _follow(predictions: np.ndarray, surprises: np.ndarray) -> np.ndarray:
    """For each shuffle, how well the predictions follow the surprises after them, averaged over the steps with 10 predictions or more.

    A prediction counts as its rank among those of the other shuffles, and the number of predictions is theirs too. In its own shuffle both
    can depend on later rows.
    """
    counts = (np.isfinite(predictions)[:, :, None] & np.isfinite(surprises)).sum(axis=1)
    usual = (counts.sum(axis=0) - counts) / (len(counts) - 1)
    if not (usual >= 10).any(axis=1).all():
        raise ValueError(f"fewer than 10 predictions can be compared with later rows, at most {surprises.shape[2]} rows on. If there are several "
                         "series, pass groups")
    found, ranks = np.empty(len(predictions)), np.full(predictions.shape, np.nan)
    for i, predicted in enumerate(predictions):
        others, known = np.delete(predictions, i, axis=0), np.isfinite(predicted)
        others = np.sort(others[np.isfinite(others)])
        ranks[i, known] = (np.searchsorted(others, predicted[known]) + np.searchsorted(others, predicted[known], side="right")) / len(others) - 1
        enough = usual[i] >= 10
        found[i] = (np.nansum(ranks[i, :, None] * surprises[i], axis=0)[enough] / usual[i][enough]).mean()
    return found / (np.nanstd(ranks) or 1)
