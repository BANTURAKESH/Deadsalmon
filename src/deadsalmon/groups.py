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
MAX_CELLS, MOST_ASKED = 10_000_000, 2500  # for exact copies, which are quicker to find than rows that are only alike: about 15 seconds at most
SHARED_FACTORS = (5, 10, 20, 40)
MOST = 0.5
CLEARLY = 1.75  # without it, tables of few 0/1 columns got many false warnings. 1.5 to 2 did about as well


@dataclass(frozen=True, eq=False)
class GroupCheck:
    """What `find_groups` guessed. `suspicious` says whether there are enough look-alikes to suspect repeats."""

    groups: np.ndarray
    """A guessed group for every row. Rows without a partner are alone in theirs."""
    linked: float
    """Share of rows that are far more similar to some other row than unrelated rows would be."""
    checked: bool = True
    """False when the table is too small, too large or too uniform to judge."""
    copies: int = 0
    """How many rows are exact copies of another one, apart from row numbers and text that is different in every row. Counted only in tables of up to 5,000 rows, and only if different rows would hardly agree by chance."""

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
    if not 1 < n <= MAX_ROWS:
        return unchecked
    values = _numbers(X)
    copies = copies_between(X, alone) or 0
    unchecked = GroupCheck(alone, 0.0, checked=False, copies=copies)
    if n < MIN_ROWS or values.shape[1] < MIN_FEATURES:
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
        # have a partner. If only some do, it may be a minority that differs, such as the cases. But those would all resemble each other,
        # so rows with exactly one partner count too.
        plain = _most_linked(ranks, parts, [0], cut)
        pairs = _in_pairs(plain[1], cut)
        if plain[0] >= MOST:
            linked, similarity = plain
        elif GroupCheck(alone, pairs).suspicious:
            linked, similarity = pairs, plain[1]
    if similarity is None:
        return unchecked
    ungrouped = GroupCheck(alone, linked, copies=copies)
    if not ungrouped.suspicious:
        return ungrouped
    distance = np.clip(3 * cut - similarity, 0, None)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "average")
    return GroupCheck(fcluster(tree, 2.5 * cut, "distance"), linked, copies=copies)


def copies_between(X: Any, names: Any, strata: Any = None) -> int | None:
    """How many rows are exact copies of a row with another name, if different rows would hardly agree by chance. None if X is not a table in memory, or too large to look.

    IDs in the table do not count, because one individual under two names has two of them. Rows with fewer than three measured values, or with the
    same value nearly throughout, such as a failed sample stored as zeros, are not counted.
    """
    X, unit = _table(X), np.unique(np.asarray(names), return_inverse=True)[1].ravel()
    columns = (*np.shape(X), 0)[1]
    if not columns or (len(unit) > MAX_ROWS and len(unit) * columns > MAX_CELLS):
        return None
    if not hasattr(X, "tocsr"):  # the strata can be the individuals, and then a column of them is an ID too
        column = X.iloc if hasattr(X, "iloc") else np.asarray(X)
        X = column[:, [not (_equal(column[:, i], names) or _equal(column[:, i], strata)) for i in range(columns)]]
    values, whole = _whole_rows(X, unit, names)
    values = np.where(np.isnan(values), np.inf, values)  # a gap equals a gap
    values = values[:, (values != values[:1]).any(axis=0)]
    if not values.shape[1]:
        return 0
    measured = np.isfinite(values)
    size = measured.sum(axis=1)
    middle = np.sort(values, axis=1)[np.arange(len(values)), np.maximum(size - 1, 0) // 2]  # gaps come last. A value that fills most of a row is in the middle too
    others = (measured & (values != middle[:, None])).sum(axis=1)
    telling = np.flatnonzero((size >= 3) & (others > np.where(size < 5, 0, np.maximum(1, 0.1 * size))))
    if len(telling) < 2:
        return 0
    whole = whole[telling]
    copied = np.bincount(np.unique(np.stack([whole, unit[telling]]), axis=1)[0])[whole] > 1  # the same row in several units
    rows, row = np.unique(values[telling], axis=0, return_inverse=True)
    row = row.ravel()
    asked = np.unique(row[copied])
    return int((copied & np.isin(row, asked[_unlike_all_others(rows, asked)])).sum())


def _unlike_all_others(rows: np.ndarray, asked: np.ndarray) -> np.ndarray:
    """Which of the `asked` rows could not equal another by chance. All `rows` differ from each other.

    In a table of few or coarse columns, different individuals can agree in everything. Then others nearly agree too.
    """
    n, columns = rows.shape
    if n > 1 and len(asked):
        pairs, splits = np.log(n**2 / 2), set()
        for column in rows.T:
            values, count = np.unique(column, return_counts=True)
            if 2 * len(values) <= n:  # a column for no beside one for yes says nothing new. Measured values can split the rows alike and still count
                first = np.unique(column, return_index=True)[1]
                split = hash(first[np.searchsorted(values, column)].tobytes())
                if split in splits:
                    continue
                splits.add(split)
            pairs += np.log(max(((count**2).sum() - n) / (n * (n - 1)), 2 / n**2))  # how often two rows agree in this column
        if np.exp(pairs) > 0.001:
            return np.zeros(len(asked), dtype=bool)
    looked = rows[:, np.linspace(0, columns - 1, min(columns, 300)).astype(int)]
    judged = asked[np.unique(np.linspace(0, len(asked) - 1, min(len(asked), MOST_ASKED)).astype(int))]
    unlike = np.zeros(len(judged), dtype=bool)
    for i, each in enumerate(judged):
        apart = (looked != looked[each]).sum(axis=1)
        apart[each] = looked.shape[1]
        unlike[i] = apart.min() >= max(3, 0.2 * looked.shape[1])
    return unlike[np.searchsorted(judged, asked, side="right") - 1]  # of very many rows, each that was judged speaks for those next to it


def _most_linked(ranks: np.ndarray, parts: tuple[bool, np.ndarray], factors: list[int], cut: float) -> tuple[float, np.ndarray | None]:
    """The share of rows similar to another row, and the similarities, for the factor count that links most."""
    found = (((z > cut).any(axis=1).mean(), z) for z in _similarities(ranks, parts, factors))
    linked, similarity = max(found, key=lambda each: each[0], default=(0.0, None))
    return float(linked), similarity


def _in_pairs(similarity: np.ndarray | None, cut: float) -> float:
    """The share of rows that are similar to exactly one other row, which in turn is similar to no other.

    Tables of a few 0/1 columns have such pairs by chance, but those hardly stand out. A pair has to be much closer than either row is to a third one.
    """
    if similarity is None:
        return 0.0
    partner = similarity.argmax(axis=1)
    third, best = np.sort(similarity, axis=1)[:, -2:].T
    third = np.maximum(third, third[partner])
    return float(((partner[partner] == np.arange(len(partner))) & (best > cut) & (third <= cut) & (best > CLEARLY * third)).mean())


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
        rest = ranks - (top @ (top.T @ ranks) if by_rows else (ranks @ top) @ top.T)
        # Only taken away, never added: rows that share something real can look less alike than this correction expects.
        similarity = _fisher(np.corrcoef(rest)) - np.maximum(_fisher(_from_removal(rest, top if by_rows else ranks @ top)), 0)
        pairs = similarity[upper]
        middle = np.median(pairs)
        spread = 1.4826 * np.median(np.abs(pairs - middle))
        if spread < 1e-9:  # most rows are identical, so nothing stands out
            continue
        z = (similarity - middle) / spread
        np.fill_diagonal(z, 0)
        yield z


def _fisher(correlation: np.ndarray) -> np.ndarray:
    return np.asarray(np.arctanh(np.clip(correlation, -0.999999, 0.999999)))


def _from_removal(rest: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """The correlations that unrelated rows get from having these factors removed.

    A noisy row makes up much of a factor. Removing the factor takes a piece of that row out of every other one, so rows without anything in common
    become alike. With equal noise in all rows this is small.
    """
    if not removed.shape[1]:
        return np.zeros((len(rest), len(rest)))
    part = removed / np.linalg.norm(removed, axis=0)
    left = np.maximum(1 - (part**2).sum(axis=1), 1e-6)  # how much of each row is still there
    noise = (rest**2).mean(axis=1) / left
    shared = (part * noise[:, None]) @ part.T
    covariance = part @ (part.T @ (part * noise[:, None])) @ part.T - shared - shared.T
    covariance[np.diag_indices(len(rest))] += noise
    size = np.sqrt(np.maximum(np.diag(covariance), 1e-300))
    return np.asarray(covariance / size[:, None] / size)


def neighbours_alike(X: Any, groups: Any = None) -> bool | None:
    """Whether rows that follow each other are clearly more alike than other rows, as in a table sorted by site. None if that cannot be judged.

    Compares rows of different `groups` only. Of a large table, it looks at 5,000 rows spread over all of it.
    """
    kept, values = _some_rows(X)
    unit = kept if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()[kept]
    after = np.flatnonzero(unit[1:] != unit[:-1])
    if len(after) < MIN_ROWS - 1 or not values.size:
        return None
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    first, second = np.random.default_rng(0).integers(len(values), size=(2, 20_000))
    products = np.dot(values, values.T)  # not pair by pair: 20,000 copies of a wide row would not fit in memory
    other, next_to_it = products[first, second][unit[first] != unit[second]], products[after, after + 1]
    return bool(next_to_it.mean() - other.mean() > 6 * other.std() / np.sqrt(len(after)))


def _some_rows(X: Any) -> tuple[np.ndarray, np.ndarray]:
    """Which rows were kept, and their numbers: all rows, or 5,000 spread over a larger table."""
    _check_table(X)
    n = len(X) if isinstance(X, list) else np.shape(X)[0]
    kept = np.unique(np.linspace(0, n - 1, min(n, MAX_ROWS)).astype(int))
    part = X.iloc[kept] if hasattr(X, "iloc") else X[kept] if hasattr(X, "shape") else np.asarray(X, dtype=float)[kept]
    return kept, _numbers(part)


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
    return _filled_numbers(_gappy_numbers(X))


def _filled_numbers(values: np.ndarray) -> np.ndarray:
    if not values.size:
        return values
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    ordered, most = np.sort(values, axis=0), int(np.ceil(0.9 * len(values)))
    return values[:, (ordered[most - 1:] > ordered[:len(values) - most + 1]).all(axis=0)]


def _gappy_numbers(X: Any) -> np.ndarray:
    """The numeric columns that are filled in more than half of the rows, with nan in the gaps."""
    X = _table(X)
    if hasattr(X, "tocsc"):  # a scipy sparse table: drop its nearly empty columns before making it dense
        X = X.tocsc()
        X = X[:, np.diff(X.indptr) > 0.1 * X.shape[0]].toarray()
    elif hasattr(X, "iloc"):  # a pandas table, so pandas is already loaded
        X = X.apply(sys.modules["pandas"].to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return _half_filled(X)


def _half_filled(X: Any) -> np.ndarray:
    values = np.array(X, dtype=float)
    if values.ndim != 2:
        return np.empty((len(values), 0))
    values = values[:, np.isfinite(values).mean(axis=0) > 0.5]
    return np.where(np.isfinite(values), values, np.nan)


def _table(X: Any) -> Any:
    """X, or the table inside an AnnData object. It has no columns if it is not a table in memory."""
    if hasattr(X, "obs") and hasattr(X, "obs_names") and not hasattr(X, "iloc"):  # an AnnData object, or one like it without a table
        table = None if getattr(X, "isbacked", False) else getattr(X, "X", None)
        if table is None or hasattr(table, "dask"):  # one that stays on the disk may be too large to read
            return np.empty((np.shape(X)[0], 0))
        X = table
    _check_table(X)
    if len(getattr(X, "shape", (0, 0))) != 2:  # such as images: not worth copying from a graphics card
        return np.empty((len(X), 0))
    return _as_numpy(X)


def _whole_rows(X: Any, unit: np.ndarray, names: Any) -> tuple[np.ndarray, np.ndarray]:
    """The columns filled in more than half of the rows, with codes for text, and a number for every row that only rows share that are equal in all columns.

    Leaves out the `names` of the units, row numbers, and text that no two units share, such as an e-mail address. Other numbers can be measurements, even if no two are equal.
    """
    if hasattr(X, "tocsr"):  # a scipy sparse table
        full = X.tocsr(copy=True)
        full.sum_duplicates()  # sorts too
        full.eliminate_zeros()
        rows = [full.indices[a:b].tobytes() + full.data[a:b].tobytes() for a, b in zip(full.indptr, full.indptr[1:])]
        values = _gappy_numbers(X)
    else:
        if hasattr(X, "iloc"):
            known: dict[Any, int] = {}
            X = np.stack([_codes(X.iloc[:, i], known, unit) for i in range(X.shape[1])], axis=1) if X.shape[1] else np.empty(X.shape)
        X = np.array(X, dtype=float)
        try:
            named = (X == np.asarray(names, dtype=float)[:, None]).all(axis=0)
        except (TypeError, ValueError):  # the names are text
            named = np.zeros(X.shape[1], dtype=bool)
        X[:, named | (X[1:] == X[:-1] + 1).all(axis=0)] = np.nan
        rows = [row.tobytes() for row in np.where(np.isfinite(X), X + 0.0, np.nan)]  # -0.0 + 0.0 is 0.0
        values = _half_filled(X)
    seen: dict[bytes, int] = {}
    return values, np.array([seen.setdefault(row, len(seen)) for row in rows], dtype=int)


def _equal(column: Any, names: Any) -> bool:
    try:
        return bool(np.array_equal(column, names))
    except (TypeError, ValueError):  # cells that hold arrays
        return False


def _codes(column: Any, known: dict[Any, int], unit: np.ndarray) -> np.ndarray:
    """A pandas column as numbers: its own, or if it holds anything else, one for each different value, the same in all columns. An empty text is a gap.

    Nothing but gaps if it looks like a name: filled in more than half of the rows, mostly not with numbers, and no two units share a value.
    """
    pandas = sys.modules["pandas"]
    numbers = np.asarray(pandas.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan))
    number = ~np.isnan(numbers)
    if (number | column.isna().to_numpy()).all():
        return numbers
    try:
        code, values = pandas.factorize(column)
    except TypeError:  # lists, arrays or dicts
        return np.full(len(column), np.nan)
    filled = np.array([*(not isinstance(value, str) or bool(value.strip()) for value in values), False])[code]  # a gap has -1, the last one
    if number[filled].all():
        return numbers
    alone = len(np.unique(code[filled] * (unit.max() + 1) + unit[filled])) == len(np.unique(code[filled]))
    if alone and filled.mean() > 0.5 and number.sum() <= filled.sum() / 2:
        return np.full(len(column), np.nan)
    codes = np.array([*(-known.setdefault(value, len(known)) for value in values), 0])[code]  # downwards, so that they are no row numbers
    return np.asarray(np.where(filled, codes, np.nan))
