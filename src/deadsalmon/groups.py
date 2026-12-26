"""Look for rows that probably come from the same individual when no ID says so."""

import sys
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

SUSPICIOUS, SUSPICIOUS_IF_SMALL, SMALL = 0.1, 0.2, 60
MIN_ROWS, MAX_ROWS, MIN_FEATURES = 20, 5000, 20
SHARED_FACTORS = (5, 10, 20, 40)
MOST = 0.5


@dataclass(frozen=True)
class GroupCheck:
    groups: np.ndarray
    """A guessed group for every row. Rows without a partner are alone in theirs."""
    linked: float
    """Share of rows that are far more similar to some other row than unrelated rows would be."""
    checked: bool = True
    """False when the table is too small, too large or too uniform to judge."""

    @property
    def suspicious(self) -> bool:
        """Enough rows are linked to suspect repeats. Small tables link more rows by chance, so they need more."""
        return bool(self.linked >= (SUSPICIOUS_IF_SMALL if len(self.groups) < SMALL else SUSPICIOUS))


def find_groups(X) -> GroupCheck:
    """Guess which rows belong together, from the features alone.

    Finds repeat samples only if they resemble each other much more than unrelated rows do. Batches, tissues and
    cell types can look the same. The guess can be wrong or incomplete, so finding nothing proves nothing.
    """
    n = np.shape(X)[0]
    alone = np.arange(n)
    unchecked = GroupCheck(alone, 0.0, checked=False)
    if not MIN_ROWS <= n <= MAX_ROWS:
        return unchecked
    values = _numbers(X)
    if values.shape[1] < MIN_FEATURES:
        return unchecked

    ranks = stats.norm.ppf((stats.rankdata(values, axis=0) - 0.5) / n)
    ranks = (ranks - ranks.mean(axis=0)) / ranks.std(axis=0)
    # So high that, if similarities were normal, unrelated rows would pass it in about 1% of tables.
    cut = stats.norm.isf(0.01 / (n * (n - 1) / 2))
    # The smallest tables have no room to remove any factor.
    factors = [k for k in SHARED_FACTORS if k < min(ranks.shape) / 4] or [0]
    parts = np.linalg.svd(ranks, full_matrices=False)
    linked, similarity = _most_linked(ranks, parts, factors, cut)
    if not GroupCheck(alone, linked).suspicious:
        # With only a few individuals, the factors that were removed are the individuals themselves. Then most rows
        # have a partner. If only some do, it may be a minority that differs, such as the cases.
        plain = _most_linked(ranks, parts, [0], cut)
        if plain[0] >= MOST:
            linked, similarity = plain
    if similarity is None:
        return unchecked
    ungrouped = GroupCheck(alone, linked)
    if not ungrouped.suspicious:
        return ungrouped
    distance = np.clip(3 * cut - similarity, 0, None)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "average")
    return GroupCheck(fcluster(tree, 2.5 * cut, "distance"), linked)


def _most_linked(ranks, parts, factors, cut):
    """The share of rows similar to another row, and the similarities, for the factor count that links most."""
    found = (((z > cut).any(axis=1).mean(), z) for z in _similarities(ranks, parts, factors))
    linked, similarity = max(found, key=lambda each: each[0], default=(0.0, None))
    return float(linked), similarity


def _similarities(ranks, parts, factors):
    """Row correlations as robust z-scores, after removing each number of factors that all rows share."""
    left, size, right = parts
    upper = np.triu_indices(len(ranks), 1)
    for k in factors:
        # The Fisher transform keeps strong similarity visible when there are few features.
        correlation = np.corrcoef(ranks - (left[:, :k] * size[:k]) @ right[:k])
        similarity = np.arctanh(np.clip(correlation, -0.999999, 0.999999))
        pairs = similarity[upper]
        middle = np.median(pairs)
        spread = 1.4826 * np.median(np.abs(pairs - middle))
        if spread < 1e-9:  # most rows are identical, so nothing stands out
            continue
        z = (similarity - middle) / spread
        np.fill_diagonal(z, 0)
        yield z


def _numbers(X):
    """The numeric columns where no single value fills 90% of the rows, with gaps filled by the column median.

    A rare value, such as the few ones in a dummy column, would make unrelated rows that share it look like repeats.
    """
    if hasattr(X, "tocsc"):  # a scipy sparse table: drop its nearly empty columns before making it dense
        X = X.tocsc()
        X = X[:, np.diff(X.indptr) > 0.1 * X.shape[0]].toarray()
    elif hasattr(X, "columns"):  # a pandas table, so pandas is already loaded
        X = X.apply(sys.modules["pandas"].to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    values = np.array(X, dtype=float)
    if values.ndim != 2:
        return np.empty((len(values), 0))
    values = values[:, np.isfinite(values).mean(axis=0) > 0.5]
    values = np.where(np.isfinite(values), values, np.nan)
    if not values.size:
        return values
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    ordered, most = np.sort(values, axis=0), int(np.ceil(0.9 * len(values)))
    return values[:, (ordered[most - 1:] > ordered[:len(values) - most + 1]).all(axis=0)]
