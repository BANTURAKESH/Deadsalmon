"""Look for rows that probably come from the same individual when no ID says so."""

import sys
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

SUSPICIOUS = 0.1
MIN_ROWS, MAX_ROWS, MIN_FEATURES = 20, 5000, 20
SHARED_FACTORS = (5, 10, 20, 40)


@dataclass(frozen=True)
class GroupCheck:
    groups: np.ndarray
    """A guessed group for every row. Rows without a partner are alone in theirs."""
    linked: float
    """Share of rows that are far more similar to some other row than unrelated rows would be."""
    checked: bool = True
    """False when the table is too small or too large to judge."""

    @property
    def suspicious(self):
        # One pair alone can be chance, and in the smallest tables it is already 10% of the rows.
        return self.linked >= SUSPICIOUS and self.linked * len(self.groups) > 2.5


def find_groups(X):
    """Guess which rows belong together, from the features alone.

    Finds repeat samples only if they resemble each other much more than unrelated rows do. Many small
    batches look the same. The guess can be wrong or incomplete, so finding nothing proves nothing.
    """
    values = _numbers(X)
    n = len(values)
    alone = np.arange(n)
    if not MIN_ROWS <= n <= MAX_ROWS or values.shape[1] < MIN_FEATURES:
        return GroupCheck(alone, 0.0, checked=False)

    ranks = stats.norm.ppf((stats.rankdata(values, axis=0) - 0.5) / n)
    ranks = (ranks - ranks.mean(axis=0)) / ranks.std(axis=0)
    # So high that unrelated rows pass it by chance in about 1% of tables.
    cut = stats.norm.isf(0.01 / (n * (n - 1) / 2))
    linked, similarity = max(
        (((z > cut).any(axis=1).mean(), z) for z in _similarities(ranks)), key=lambda found: found[0]
    )
    ungrouped = GroupCheck(alone, float(linked))
    if not ungrouped.suspicious:
        return ungrouped
    distance = np.clip(3 * cut - similarity, 0, None)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "average")
    return GroupCheck(fcluster(tree, 2.5 * cut, "distance"), float(linked))


def _similarities(ranks):
    """Row correlations as robust z-scores, after removing a few numbers of factors that all rows share."""
    left, size, right = np.linalg.svd(ranks, full_matrices=False)
    upper = np.triu_indices(len(ranks), 1)
    # The smallest tables have no room to remove any factor.
    for k in [k for k in SHARED_FACTORS if k < min(ranks.shape) / 4] or [0]:
        # The Fisher transform keeps strong similarity visible when there are few features.
        correlation = np.corrcoef(ranks - (left[:, :k] * size[:k]) @ right[:k])
        similarity = np.arctanh(np.clip(correlation, -0.999999, 0.999999))
        pairs = similarity[upper]
        middle = np.median(pairs)
        z = (similarity - middle) / (1.4826 * np.median(np.abs(pairs - middle)))
        np.fill_diagonal(z, 0)
        yield z


def _numbers(X):
    """The numeric columns that vary, with gaps filled by the column median."""
    if hasattr(X, "columns"):  # a pandas table, so pandas is already loaded
        X = X.apply(sys.modules["pandas"].to_numeric, errors="coerce")
    values = np.array(X, dtype=float)
    if values.ndim != 2:
        return np.empty((len(values), 0))
    values = values[:, np.isfinite(values).mean(axis=0) > 0.5]
    values = np.where(np.isfinite(values), values, np.nan)
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values) if values.size else values
    return values[:, np.ptp(values, axis=0) > 0] if values.size else values
