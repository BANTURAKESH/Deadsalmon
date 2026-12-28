"""A sound cross-validation to compare a pipeline with, made from a scikit-learn model."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .core import _check_rows, _combinations
from .groups import _as_numpy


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
        if self.features is not None:
            return self._score(self.features(X), y)
        try:
            return self._score(X, y)
        except Exception as error:
            if isinstance(X, dict) or (hasattr(X, "obs_names") and not hasattr(X, "iloc")):  # which some models can open themselves
                raise TypeError(f"trusted_cv could not score the model on {type(X).__name__} ({error}). If the model needs one table, say how to get it from X, "
                                "such as trusted_cv(..., features=lambda cells: cells.X)") from error
            raise

    def _score(self, X: Any, y: ArrayLike) -> float:
        from sklearn.base import is_classifier
        from sklearn.model_selection import cross_val_score

        fold = self._folds(np.asarray(y), is_classifier(self.model))
        splits = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(self.folds)]
        if self.pooled:
            return _pooled_score(self.model, self.scoring, X, np.asarray(y), splits)
        one_class = ("a fold of the baseline has only one class, so it has no score. Use fewer folds, or pooled=True if your analysis scores "
                     "the predictions of all folds together")
        try:
            scores = cross_val_score(self.model, X, y, cv=splits, scoring=self.scoring, error_score="raise")
        except ValueError as error:
            if "only one class" in str(error).lower():
                raise ValueError(one_class) from error
            raise
        if not np.isfinite(scores).all() and any(len(np.unique(np.asarray(y)[test], axis=0)) == 1 for _, test in splits):
            raise ValueError(one_class)
        return float(np.mean(scores))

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
        needs for ROC AUC. Such an AUC is below 0.5 without signal, so a fixed `chance` of 0.5 would hide a leak. How far below depends on the folds,
        so `folds` and `balanced` have to match your analysis: `folds` is the number of individuals if you leave out one at a time.
    features
        A function that takes the table for the model out of X, if X is a dict or an AnnData object, such as `lambda cells: cells.X`.
    balanced
        False if your folds do not balance the classes, as those of KFold and GroupKFold do not, and only then. For regression they never are.
    """
    if not hasattr(model, "fit"):
        raise TypeError(f"model must be a scikit-learn model or pipeline, not {type(model).__name__}. Write your own function for anything else")
    if folds != int(folds) or folds < 2:
        raise ValueError("folds must be a whole number, at least 2")
    try:
        import sklearn.base  # noqa: F401
    except ImportError as error:
        raise ImportError("trusted_cv needs scikit-learn: pip install scikit-learn") from error
    return TrustedCV(model, scoring, _as_numpy(groups), int(folds), seed, pooled, features, balanced)
