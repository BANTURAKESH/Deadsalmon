"""A sound cross-validation to compare a pipeline with, made from a scikit-learn model."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, SupportsFloat

import numpy as np
from numpy.typing import ArrayLike

from .core import _check_rows, _check_same_order, _combinations, _refuse_missing
from .groups import _as_numpy

NEEDS_CHANGE = {"r2_score", "explained_variance_score", "d2_absolute_error_score", "d2_pinball_score", "d2_tweedie_score"}
"""Scores that compare with how much the outcomes vary. In a fold where they do not, R2 is 0, or about -1e30 if their mean is rounded."""

NEEDS_CLASSES = {"f1_score", "fbeta_score", "precision_score", "recall_score", "jaccard_score", "average_precision_score", "balanced_accuracy_score",
                 "matthews_corrcoef", "cohen_kappa_score"}
"""Scores that say little about a fold with one class: F1 is 0 without a case, however good the model is, and balanced accuracy is only accuracy."""


@dataclass(frozen=True, eq=False)
class TrustedCV:
    """What `trusted_cv` returns. Call it with (X, y) to get the mean score over the folds."""

    model: Any
    scoring: str | Callable[..., float]
    groups: ArrayLike | None
    folds: int
    seed: int
    pooled: bool = False
    features: Callable[[Any], Any] | None = None
    balanced: bool = True

    def __call__(self, X: Any, y: ArrayLike) -> float:
        _check_same_order({"X": X, "y": y, "the groups of trusted_cv": self.groups})
        labels = np.asarray(y)
        _refuse_missing(labels)
        splits = self._splits(labels)
        if self.features is not None:
            return self._score(self.features(X), y, splits)
        try:
            return self._score(X, y, splits)
        except Exception as error:
            if isinstance(X, dict) or (hasattr(X, "obs_names") and not hasattr(X, "iloc")):  # which some models can open themselves
                raise TypeError(f"trusted_cv could not score the model on {type(X).__name__} ({error}). If the model needs one table, say how to get it from X, "
                                "such as trusted_cv(..., features=lambda cells: cells.X)") from error
            raise

    def _splits(self, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """The rows for training and testing in each fold. Refuses folds that the score cannot be averaged over."""
        splits = self._deal(y)
        empty, rounded = self._empty_folds(y, splits)
        if rounded or empty > 0.9 * len(splits):
            raise ValueError(self._why_not(f"in {empty} of the {len(splits)} folds of the baseline"))
        return splits

    def _classifies(self) -> bool:
        from sklearn.base import is_classifier

        return bool(is_classifier(self.model))

    def _deal(self, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        fold = self._folds(y, self._classifies())
        return [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(self.folds)]

    def _check_shuffles(self, shuffles: list[np.ndarray]) -> None:
        """Refuse a baseline that cannot score its folds before an audit runs anything. The folds follow from the labels alone.

        An analysis that averages R2, F1 or a similar score over its folds meets a few with one outcome too, so those are let through. If they are more than half, on average over the
        shuffles, a baseline without pooled=True can hide leaks in an analysis that scores all predictions together. One shuffle does not decide that, or luck would.
        """
        if self.pooled or not self._needs()[0]:
            return
        empty = []
        for number, labels in enumerate(shuffles, 1):
            try:
                empty.append(self._empty_folds(labels, self._splits(labels))[0])
            except ValueError as error:
                raise ValueError(f"on shuffle {number} of {len(shuffles)}, {error}") from None
        if np.mean(empty) > self.folds / 2:
            raise ValueError(self._why_not(f"in {np.mean(empty) / self.folds:.0%} of the folds of the baseline, on average over the shuffles,"))

    def _score(self, X: Any, y: ArrayLike, splits: list[tuple[np.ndarray, np.ndarray]]) -> float:
        from sklearn.model_selection import cross_val_score

        if self.pooled:
            return _pooled_score(self.model, self.scoring, X, np.asarray(y), splits)
        one_class = ("a fold of the baseline has only one class, so it has no score. Use fewer folds, or pooled=True if your analysis scores "
                     "the predictions of all folds together" + (". With balanced=False this is common if an outcome is rare: use a trusted_cv with another seed as your "
                                                                "analysis too, and leave out balanced=False in both" if not self.balanced else ""))
        try:
            scores = cross_val_score(self.model, X, y, cv=splits, scoring=self.scoring, error_score="raise")
        except ValueError as error:
            if "only one class" in str(error).lower():
                raise ValueError(one_class) from error
            raise
        if not np.isfinite(scores).all() and any(len(np.unique(np.asarray(y)[test], axis=0)) == 1 for _, test in splits):
            raise ValueError(one_class)
        return float(np.mean(scores))

    def _needs(self) -> tuple[str, set[str]]:
        """The name of the score, and which of the two sets above it belongs to. Both are empty for a score that every fold has, or that we do not know."""
        from sklearn.metrics import get_scorer

        scorer: Any = get_scorer(self.scoring) if isinstance(self.scoring, str) else self.scoring
        name, average = getattr(getattr(scorer, "_score_func", None), "__name__", ""), getattr(scorer, "_kwargs", {}).get("average")
        if average in ("micro", "samples") or (name, average) == ("recall_score", "weighted"):  # accuracy, or one score per row
            return "", set()
        return next(((name, kind) for kind in (NEEDS_CHANGE, NEEDS_CLASSES) if name in kind), ("", set()))

    def _empty_folds(self, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, bool]:
        """How many folds hold only one outcome, if the score needs more, as when one individual is left out at a time. And whether rounding decides R2 in one of them."""
        name, kind = self._needs()
        if self.pooled or not name:
            return 0, False
        columns = y.reshape(len(y), -1)
        folds = [columns[test] for _, test in splits]
        same = [(fold == fold[:1]).all(axis=0) for fold in folds]
        if kind is NEEDS_CLASSES:
            return sum(bool(each.all()) for each in same), False
        rounded = any(each.any() and (len(fold) == 1 or (np.average(fold, axis=0) != fold[0])[each].any()) for fold, each in zip(folds, same))
        return sum(bool(each.any()) for each in same), rounded

    def _why_not(self, where: str) -> str:
        return (f"{where} the outcomes are all the same, and the average of {self._needs()[0]} over such folds says little. Score the predictions of all folds together in your analysis, "
                "and pass pooled=True to trusted_cv. Or use fewer folds in both, or another score, such as accuracy or the mean absolute error")

    def _folds(self, y: np.ndarray, balance: bool) -> np.ndarray:
        """Deal the groups out in random order, evenly by class: scikit-learn's own group folds hardly change when groups differ in size.

        A group can hold several classes, such as visits before and after a disease, so all its rows count.
        """
        _check_rows(len(y), groups=self.groups)
        labels = _combinations(y.reshape(len(y), -1).T).astype(np.int64)
        # The labels pick the folds, so every shuffle gets new ones, and the same ones in any process and any order.
        rng = np.random.default_rng([self.seed, zlib.crc32(labels.tobytes())])
        names = np.arange(len(y)) if self.groups is None else np.asarray(self.groups)
        _, first, unit = np.unique(names, return_index=True, return_inverse=True)
        if len(first) < self.folds:
            raise ValueError(f"trusted_cv cannot make {self.folds} folds from {len(first)} groups")
        kind = labels if balance and self.balanced else np.zeros(len(y), dtype=int)
        counts = np.zeros((len(first), kind.max() + 1))
        np.add.at(counts, (unit.ravel(), kind), 1)
        fold = np.empty(len(first), dtype=int)
        filled = np.zeros((self.folds, counts.shape[1]))
        for group in rng.permutation(len(first)):  # each goes to the fold with the smallest share of its classes so far, or the fewest rows in all
            share = (filled * counts[group] / counts.sum(axis=0) ** 2).sum(axis=1)
            fewest = np.lexsort((rng.random(self.folds), filled.sum(axis=1), share))[0]
            fold[group] = fewest
            filled[fewest] += counts[group]
        return np.asarray(fold[unit.ravel()])


def _pooled_score(model: Any, scoring: str | Callable[..., float], X: Any, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """One score for the predictions of all folds together. Each row is predicted by a model that did not see it."""
    from sklearn.base import (
        BaseEstimator,
        ClassifierMixin,
        RegressorMixin,
        is_classifier,
    )
    from sklearn.metrics import get_scorer
    from sklearn.model_selection import cross_val_predict

    # A scorer asks a fitted model for predictions, so give it one that answers with those that were held out.
    kind = ClassifierMixin if is_classifier(model) else RegressorMixin
    held_out = type("HeldOut", (kind, BaseEstimator), {"classes_": np.unique(y)})()
    for name in ("predict", "predict_proba", "decision_function"):
        if hasattr(model, name):
            def answer(table: Any, method: str = name) -> Any:
                return cross_val_predict(model, table, y, cv=splits, method=method)
            answer.__name__ = name  # scikit-learn looks at it
            setattr(held_out, name, answer)
    scorer: Any = get_scorer(scoring) if isinstance(scoring, str) else scoring
    return float(scorer(held_out, X, y))


def trusted_cv(model: Any, *, scoring: str | Callable[..., float], groups: ArrayLike | None = None, folds: int = 5,
               seed: int = 0, pooled: bool = False, features: Callable[[Any], Any] | None = None, balanced: bool = True) -> TrustedCV:
    """A sound cross-validation of a scikit-learn model, to pass to `audit` as `chance`. Needs scikit-learn.

        audit(my_analysis, X, y, groups=patient, chance=trusted_cv(model, scoring="f1", groups=patient))

    It keeps each group in one fold, balances the classes over the folds if the model is a classifier, and makes new folds for
    every new arrangement of the outcomes. It is only a fair comparison with **the same model, score, number of folds and balancing of classes** as
    your analysis. Do not use it for one series in time: its folds are random, so it learns from later rows.

    Parameters
    ----------
    model
        A scikit-learn model or pipeline. Every step that uses the outcome, such as choosing features, must be inside it.
    scoring
        The score, by scikit-learn's name for it or as a scorer. Higher must mean better, as in "neg_root_mean_squared_error".
    groups
        One value per row: which rows belong to one individual. The same as you pass to `audit`, or the individuals that you pass there as `strata`.
    folds
        The number of folds. More folds alone raise some scores, so use as many as your analysis does.
    seed
        Picks the folds. Two baselines with different seeds have different folds.
    pooled
        True if your analysis puts the predictions of all folds together and scores them once, as leaving out one individual at a time
        needs for ROC AUC, R2, F1 and average precision. RMSE and the median absolute error of all predictions together need it too. Such an AUC is below 0.5 without signal, so a fixed `chance` of 0.5 would hide a leak. How far below depends on the folds,
        so `folds` and `balanced` have to match your analysis: `folds` is the number of individuals if you leave out one at a time.
    features
        A function that takes the table for the model out of X, if X is a dict or an AnnData object, such as `lambda cells: cells.X`.
    balanced
        False if your folds do not balance the classes, as those of KFold and GroupKFold do not, and only then. For regression they never are.
    """
    if not hasattr(model, "fit"):
        raise TypeError(f"model must be a scikit-learn model or pipeline, not {type(model).__name__}. Write your own function for anything else")
    if not isinstance(folds, SupportsFloat) or folds != int(folds) or folds < 2:
        raise ValueError("folds must be a whole number, at least 2")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a whole number, 0 or more, not {seed!r}. The folds change with the outcomes, also with a fixed seed")
    try:
        import sklearn.metrics
    except ImportError as error:
        raise ImportError("trusted_cv needs scikit-learn: pip install scikit-learn") from error
    if scoring is not None and not callable(scoring) and scoring not in sklearn.metrics.get_scorer_names():
        raise ValueError(f"scoring must be a scorer or scikit-learn's name for a score, such as \"roc_auc\", not {scoring!r}")
    return TrustedCV(model, scoring, _as_numpy(groups), int(folds), seed, pooled, features, balanced)
