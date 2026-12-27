"""Look for rows that probably come from the same individual when no ID says so."""

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import squareform

SUSPICIOUS, SUSPICIOUS_IF_SMALL, SMALL = 0.1, 0.2, 60
MIN_ROWS, MAX_ROWS, MIN_FEATURES = 20, 5000, 20
SHARED_FACTORS = (5, 10, 20, 40)
MOST = 0.5


@dataclass(frozen=True, eq=False)
class GroupCheck:
    """What `find_groups` guessed. `suspicious` says whether there are enough look-alikes to suspect repeats."""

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


# On some Apple chips, numpy up to 2.2 warns of a division by zero when it multiplies ordinary tables. The results are right.
@np.errstate(divide="ignore", over="ignore", invalid="ignore")
def find_groups(X: Any) -> GroupCheck:
    """Guess which rows belong together, from the features alone.

    Finds repeat samples only if they resemble each other much more than unrelated rows do. Batches, tissues and
    cell types can look the same. The guess can be wrong or incomplete, so finding nothing proves nothing.

    X is an array, a DataFrame, a sparse table, a torch tensor or an AnnData object with one row per sample. It needs 20 to 5,000 rows and at least 20 usable
    numeric columns; otherwise `checked` is False. 5,000 rows and 2,000 columns take about 10 seconds and 3 GB of memory.

    >>> rng = np.random.default_rng(0)
    >>> person = np.repeat(np.arange(30), 3)
    >>> X = rng.normal(size=(30, 100))[person] + 0.3 * rng.normal(size=(90, 100))
    >>> found = find_groups(X)
    >>> found.suspicious, len(np.unique(found.groups))  # there are 30 people, and the guess put some of them together
    (True, 28)
    """
    _check_table(X)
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
    parts = _shared_factors(ranks, max(factors))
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


def _most_linked(ranks: np.ndarray, parts: tuple[bool, np.ndarray], factors: list[int], cut: float) -> tuple[float, np.ndarray | None]:
    """The share of rows similar to another row, and the similarities, for the factor count that links most."""
    found = (((z > cut).any(axis=1).mean(), z) for z in _similarities(ranks, parts, factors))
    linked, similarity = max(found, key=lambda each: each[0], default=(0.0, None))
    return float(linked), similarity


def _shared_factors(ranks: np.ndarray, most: int) -> tuple[bool, np.ndarray]:
    """The directions in which rows differ most, strongest first, and whether they belong to the rows or the columns.

    From the smaller of the two cross products, which is much faster than a full decomposition of a large table.
    """
    rows, columns = ranks.shape
    by_rows = rows <= columns
    if not most:
        return by_rows, np.empty((min(rows, columns), 0))
    product = ranks @ ranks.T if by_rows else ranks.T @ ranks
    return by_rows, eigh(product, subset_by_index=(len(product) - most, len(product) - 1))[1][:, ::-1]


def _similarities(ranks: np.ndarray, parts: tuple[bool, np.ndarray], factors: list[int]) -> Iterator[np.ndarray]:
    """Row correlations as robust z-scores, after removing each number of factors that all rows share."""
    by_rows, directions = parts
    upper = np.triu_indices(len(ranks), 1)
    for k in factors:
        # The Fisher transform keeps strong similarity visible when there are few features.
        top = directions[:, :k]
        correlation = np.corrcoef(ranks - (top @ (top.T @ ranks) if by_rows else (ranks @ top) @ top.T))
        similarity = np.arctanh(np.clip(correlation, -0.999999, 0.999999))
        pairs = similarity[upper]
        middle = np.median(pairs)
        spread = 1.4826 * np.median(np.abs(pairs - middle))
        if spread < 1e-9:  # most rows are identical, so nothing stands out
            continue
        z = (similarity - middle) / spread
        np.fill_diagonal(z, 0)
        yield z


def neighbours_alike(X: Any, groups: Any = None) -> bool | None:
    """Whether rows that follow each other are clearly more alike than other rows, as in a table sorted by site. None if that cannot be judged.

    Compares rows of different `groups` only. Of a large table, it looks at 5,000 rows spread over all of it.
    """
    _check_table(X)
    n = len(X) if isinstance(X, list) else np.shape(X)[0]
    kept = np.unique(np.linspace(0, n - 1, min(n, MAX_ROWS)).astype(int))
    part = X.iloc[kept] if hasattr(X, "iloc") else X[kept] if hasattr(X, "shape") else np.asarray(X, dtype=float)[kept]
    values = _numbers(part)
    unit = kept if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()[kept]
    after = np.flatnonzero(unit[1:] != unit[:-1])
    if len(after) < MIN_ROWS - 1 or not values.size:
        return None
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    first, second = np.random.default_rng(0).integers(len(values), size=(2, 20_000))
    products = np.dot(values, values.T)  # not pair by pair: 20,000 copies of a wide row would not fit in memory
    other, next_to_it = products[first, second][unit[first] != unit[second]], products[after, after + 1]
    return bool(next_to_it.mean() - other.mean() > 6 * other.std() / np.sqrt(len(after)))


def _as_numpy(values: Any) -> Any:
    """A torch tensor as a numpy array, also from a graphics card, and hidden values of a masked array as missing. Anything else stays as it is."""
    if isinstance(values, np.ma.MaskedArray) and np.ma.is_masked(values):
        return np.ma.filled(values.astype(object), np.nan)
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        values = values.detach().cpu()
        return np.asarray(values.float() if str(getattr(values, "dtype", "")) == "torch.bfloat16" else values)  # numpy has no bfloat16
    return values


def _check_table(X: Any) -> None:
    """Refuse a dataset that loads each row when asked, because numpy would load all of it, such as a million images."""
    if not isinstance(X, (list, tuple)) and not any(hasattr(X, each) for each in ("__array__", "tocsc", "iloc", "obs_names")):
        raise TypeError(f"{type(X).__name__} is not a table of numbers")


def _numbers(X: Any) -> np.ndarray:
    """The numeric columns where no single value fills 90% of the rows, with gaps filled by the column median.

    A rare value, such as the few ones in a dummy column, would make unrelated rows that share it look like repeats.
    """
    if hasattr(X, "obs") and hasattr(X, "obs_names") and not hasattr(X, "iloc"):  # an AnnData object, or one like it without a table
        table = None if getattr(X, "isbacked", False) else getattr(X, "X", None)
        if table is None or hasattr(table, "dask"):  # one that stays on the disk may be too large to read
            return np.empty((np.shape(X)[0], 0))
        X = table
    _check_table(X)
    if len(getattr(X, "shape", (0, 0))) != 2:  # such as images: not worth copying from a graphics card
        return np.empty((len(X), 0))
    X = _as_numpy(X)
    if hasattr(X, "tocsc"):  # a scipy sparse table: drop its nearly empty columns before making it dense
        X = X.tocsc()
        X = X[:, np.diff(X.indptr) > 0.1 * X.shape[0]].toarray()
    elif hasattr(X, "iloc"):  # a pandas table, so pandas is already loaded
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
