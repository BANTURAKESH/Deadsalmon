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

    def __call__(self, X: Any, y: ArrayLike) -> float:
        from sklearn.base import is_classifier
        from sklearn.model_selection import cross_val_score

        fold = self._folds(np.asarray(y), is_classifier(self.model))
        splits = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(self.folds)]
        return float(np.mean(cross_val_score(self.model, X, y, cv=splits, scoring=self.scoring, error_score="raise")))

    def _folds(self, y: np.ndarray, balance: bool) -> np.ndarray:
        """Deal the groups out in random order, evenly by class: scikit-learn's own group folds hardly change when groups differ in size."""
        _check_rows(len(y), groups=self.groups)
        labels = _combinations(y.reshape(len(y), -1).T).astype(np.int64)
        # The labels pick the folds, so every shuffle gets new ones, and the same ones in any process and any order.
        rng = np.random.default_rng([self.seed, zlib.crc32(labels.tobytes())])
        names = np.arange(len(y)) if self.groups is None else np.asarray(self.groups)
        _, first, unit = np.unique(names, return_index=True, return_inverse=True)
        if len(first) < self.folds:
            raise ValueError(f"trusted_cv cannot make {self.folds} folds from {len(first)} groups")
        size, kind = np.bincount(unit.ravel()), labels[first] if balance else np.zeros(len(first), dtype=int)
        fold = np.empty(len(first), dtype=int)
        filled = np.zeros((self.folds, kind.max() + 1))
        for group in rng.permutation(len(first)):  # each goes to the fold with the fewest rows of its class so far, or in all
            fewest = np.lexsort((rng.random(self.folds), filled.sum(axis=1), filled[:, kind[group]]))[0]
            fold[group] = fewest
            filled[fewest, kind[group]] += size[group]
        return np.asarray(fold[unit.ravel()])


def trusted_cv(model: Any, *, scoring: str | Callable[..., float], groups: ArrayLike | None = None, folds: int = 5,
               seed: int = 0) -> TrustedCV:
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
    """
    if not hasattr(model, "fit"):
        raise TypeError(f"model must be a scikit-learn model or pipeline, not {type(model).__name__}. Write your own function for anything else")
    if folds != int(folds) or folds < 2:
        raise ValueError("folds must be a whole number, at least 2")
    try:
        import sklearn.base  # noqa: F401
    except ImportError as error:
        raise ImportError("trusted_cv needs scikit-learn: pip install scikit-learn") from error
    return TrustedCV(model, scoring, _as_numpy(groups), int(folds), seed)
