"""Input that used to give a wrong answer without saying so."""

import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import cycle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from deadsalmon import audit, find_groups, shuffle_labels

audit = partial(audit, chance=0.5)  # the scores here are AUCs, or stand for one

Y = np.repeat([0, 1], 30)


def signed_sum(X, y):
    """At the top level of a file, so that other processes can find it."""
    return float((y * X[:, 0]).sum())


def level(X, y):
    return float(y[:7].mean())


def rows(seed=0):
    return np.random.default_rng(seed).normal(size=(60, 5))


def half(X, y):
    return 0.5


def never(X, y):
    pytest.fail("the pipeline ran before the inputs were checked")


@pytest.mark.parametrize("name", ["groups", "strata", "order"])
@pytest.mark.parametrize("values", [np.arange(70), np.arange(50), np.arange(60)[:, None], "patient"])
def test_groups_strata_and_order_need_one_value_per_row(name, values):
    with pytest.raises(ValueError, match=f"{name} must have one value per row"):
        shuffle_labels(Y, np.random.default_rng(0), **{name: values})


@pytest.mark.parametrize("name", ["groups", "strata", "order"])
@pytest.mark.parametrize("gap", [np.nan, None, pd.NA, pd.NaT, np.datetime64("NaT")])
def test_missing_ids_and_times_are_refused(name, gap):
    values = np.arange(60).astype(object)
    values[3] = gap
    with pytest.raises(ValueError, match=f"{name} has missing values"):
        audit(never, rows(), Y, check_groups=False, **{name: values})


@pytest.mark.parametrize("extra, reason", [
    ({"alpha": 5}, "alpha"), ({"alpha": 0}, "alpha"), ({"alpha": float("nan")}, "alpha"),
    ({"min_inflation": float("nan")}, "min_inflation"),
])
def test_settings_that_would_switch_the_check_off_are_refused(extra, reason):
    with pytest.raises(ValueError, match=reason):
        audit(never, rows(), Y, **extra)


@pytest.mark.parametrize("wrap", [np.array, pd.DataFrame, sparse.csr_matrix])
def test_a_pipeline_that_edits_its_data_cannot_affect_the_next_run(wrap):
    X, y = wrap(rows()), Y.copy()

    def edits(X, y):
        first = float(np.asarray(X[:, 0].sum() if not hasattr(X, "iloc") else X.iloc[:, 0].sum()))
        if hasattr(X, "iloc"):
            X.iloc[:, 0] = 0.0
        elif hasattr(X, "data") and sparse.issparse(X):
            X.data[:] = 0.0
        else:
            X[:, 0] = 0.0
        y[:] = 0
        return first

    result = audit(edits, X, y, n_null=3, check_groups=False, chance=lambda X, y: float(y.sum()))
    assert np.allclose(result.null_scores, result.real_score) and result.real_score != 0
    assert result.chance == 30 and np.array_equal(y, Y)


def test_copies_keep_the_memory_layout_so_scores_do_not_change():
    X = np.asfortranarray(rows())
    audit(lambda X, y: float(X.flags.f_contiguous), X, Y, n_null=2, check_groups=False, chance=0.99)
    assert audit(lambda X, y: float(X.flags.f_contiguous), X, Y, n_null=2, check_groups=False).real_score == 1


def test_a_process_pool_gives_the_same_result():
    plain = audit(signed_sum, rows(), Y, n_null=6, chance=level)
    with ProcessPoolExecutor(2) as pool:
        parallel = audit(signed_sum, rows(), Y, n_null=6, chance=level, mapper=pool.map)
    np.testing.assert_array_equal(plain.null_scores, parallel.null_scores)
    assert plain.chance == parallel.chance


def test_order_moves_whole_rows_when_there_are_several_targets():
    y = np.column_stack([np.arange(60), np.arange(60) + 100])
    for seed in range(20):
        moved = shuffle_labels(y, np.random.default_rng(seed), order=np.arange(60))
        assert (moved[:, 1] - moved[:, 0] == 100).all() and not np.array_equal(moved, y)


def test_a_score_that_fails_says_which_runs_it_failed_on():
    with pytest.raises(ValueError, match="non-finite score on the real labels"):
        audit(lambda X, y: float("nan"), rows(), Y, n_null=5)
    scores = iter([0.5, 0.5, float("nan")])
    with pytest.raises(ValueError, match="pipeline gave a non-finite score on shuffle 2 of 5"):
        audit(lambda X, y: next(scores), rows(), Y, n_null=5)


def test_order_stays_quiet_when_moved_outcomes_are_unrelated():
    y = np.random.default_rng(0).integers(0, 2, 480)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        audit(lambda X, y: 0.5, np.zeros((480, 1)), y, order=np.arange(480))


def test_a_stratum_beyond_the_second_is_shuffled_too():
    y, site = np.tile([0, 1], 60), np.repeat([0, 1, 2], 40)
    moved = shuffle_labels(y, np.random.default_rng(0), strata=site)
    for name in range(3):
        assert moved[site == name].sum() == 20 and not np.array_equal(moved[site == name], y[site == name])


def repeats(people, samples, features=400, seed=0):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), samples)
    return (rng.normal(size=(people, features))[person] + rng.normal(size=(len(person), features))), person


@pytest.mark.parametrize("people, samples", [(3, 60), (5, 40), (12, 20)])
def test_a_few_people_with_many_rows_each_are_found(people, samples):
    X, person = repeats(people, samples)
    found = find_groups(X)
    assert found.suspicious
    assert ((found.groups[:, None] == found.groups) == (person[:, None] == person)).mean() > 0.95


@pytest.mark.parametrize("share", [0.01, 0.03, 0.05])
def test_unrelated_rows_that_are_mostly_zero_are_not_called_repeats(share):
    X = (np.random.default_rng(0).random((200, 200)) < share).astype(float)
    assert not find_groups(X).suspicious


def test_dummy_columns_next_to_ordinary_ones_are_not_called_repeats():
    rng = np.random.default_rng(0)
    dummies = [np.eye(20)[rng.integers(0, 20, 200)] for _ in range(3)]
    assert not find_groups(np.hstack([rng.normal(size=(200, 30)), *dummies])).suspicious


def test_small_tables_need_more_evidence():
    alarms = [find_groups(np.random.default_rng(seed).normal(size=(30, 300))).suspicious for seed in range(80)]
    assert np.mean(alarms) <= 0.02


@pytest.mark.parametrize("identical", [150, 180, 200])
def test_a_table_of_mostly_identical_rows_is_reported_as_unchecked(identical):
    X = np.random.default_rng(0).normal(size=(200, 50))
    X[:identical] = X[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = find_groups(X)
    assert not found.checked and not found.suspicious


@pytest.mark.parametrize("make", [sparse.csr_matrix, sparse.coo_array])
def test_a_sparse_table_gives_the_same_groups_as_a_dense_one(make):
    X, _ = repeats(40, 4)
    X = np.where(X > 0.8, X, 0)
    X[:, :50] = np.random.default_rng(0).random((160, 50)) < 0.02
    assert find_groups(X).suspicious
    assert np.array_equal(find_groups(make(X)).groups, find_groups(X).groups)


def test_nullable_pandas_columns_are_read_like_ordinary_ones():
    X, _ = repeats(40, 4)
    X[::7, 5] = np.nan
    plain = pd.DataFrame(X)
    assert np.array_equal(find_groups(plain.convert_dtypes()).groups, find_groups(plain).groups)
    assert find_groups(plain.convert_dtypes()).suspicious


def test_a_table_that_is_too_large_to_look_for_repeats_is_not_cleared():
    result = audit(half, np.zeros((5200, 25)), np.tile([0, 1], 2600), n_null=2)
    assert result.verdict == "cannot tell"


@pytest.mark.parametrize("shape", [(5001, 20), (100, 19)])
def test_the_limits_on_table_size_are_exact(shape):
    assert not find_groups(np.random.default_rng(0).normal(size=shape)).checked


def near_half():
    """A sound pipeline without signal: its score goes a little up and down."""
    scores = cycle([0.48, 0.52, 0.49, 0.5])
    return lambda X, y: next(scores)


@pytest.mark.parametrize("X", [
    np.random.default_rng(0).normal(size=(60, 10)), np.random.default_rng(0).normal(size=(15, 100)),
    (np.random.default_rng(0).random((300, 1000)) < 0.02).astype(float), np.array([["a", "b"]] * 60),
    {"image": np.zeros((60, 4))}, None, np.zeros((60, 8, 8)),
], ids=["few columns", "few rows", "rare values", "text", "dict", "nothing", "images"])
def test_data_that_cannot_be_checked_for_repeats_is_not_cleared(X):
    y = np.arange(len(X) if hasattr(X, "shape") else 60) % 2
    assert audit(half, X, y, n_null=2).verdict == "cannot tell"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit(near_half(), X, y, n_null=2, check_groups=False).verdict == "no inflation found"


def test_a_list_with_a_missing_id_is_refused():
    names = [f"p{i}" for i in range(60)]
    names[3] = float("nan")
    with pytest.raises(ValueError, match="missing values"):
        audit(never, rows(), Y, groups=names, check_groups=False)


def test_a_forgotten_mean_is_pointed_out():
    with pytest.raises(ValueError, match="one number"):
        audit(lambda X, y: np.array([0.5, 0.6]), rows(), Y, check_groups=False)


class Scalar:
    """Like a torch scalar: `size` is a method."""

    shape = ()

    def size(self):
        return ()

    def __float__(self):
        return 0.25


@pytest.mark.parametrize("score", [0.25, np.float32(0.25), np.array(0.25), np.array([0.25]), [0.25], pd.Series([0.25], index=["a"]), Scalar()])
def test_any_single_number_is_a_score(score):
    assert audit(lambda X, y: score, rows(), Y, n_null=2, check_groups=False).real_score == 0.25


class Bunch(dict):
    """Like scikit-learn's: its own `copy` returns a plain dict."""

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)


@pytest.mark.parametrize("X, first", [
    ([[1.0], [2.0]] * 30, lambda X: X[0]), ({"a": np.ones(60)}, lambda X: X["a"]), (Bunch(a=np.ones(60)), lambda X: X.a),
])
def test_nested_data_is_copied_too(X, first):
    def edits(X, y):
        seen = float(first(X)[0])
        first(X)[0] = 0.0
        return seen

    assert np.array_equal(audit(edits, X, Y, n_null=3, check_groups=False).null_scores, [1, 1, 1])


class SparseSubset(sparse.csr_matrix):
    """Like a subset of an AnnData table: `deepcopy` gives the whole table it came from, and only `copy` gives the subset."""

    def __deepcopy__(self, memo):
        return sparse.csr_matrix(rows())

    def copy(self):
        return sparse.csr_matrix(self)


class TableSubset(pd.DataFrame):
    def __deepcopy__(self, memo=None):
        return pd.DataFrame(rows())

    def copy(self, deep=True):
        return pd.DataFrame(self.to_numpy().copy())


@pytest.mark.parametrize("kind", [SparseSubset, TableSubset])
@pytest.mark.parametrize("wrap", [lambda X: X, lambda X: [X], lambda X: (X, X), lambda X: {"rna": {"counts": X}}, lambda X: Bunch(rna=X)])
def test_a_subset_of_a_table_does_not_turn_back_into_the_whole_table(kind, wrap):
    subset, seen = rows()[::-1], []  # the same shape, so a mix-up would give no error

    def pipeline(X, y):
        while isinstance(X, (dict, list, tuple)):
            X = next(iter(X.values())) if isinstance(X, dict) else X[0]
        seen.append(X.toarray() if sparse.issparse(X) else X.to_numpy())
        return 0.5

    audit(pipeline, wrap(kind(subset)), Y, n_null=2, check_groups=False)
    assert len(seen) == 3 and all(np.array_equal(each, subset) for each in seen)


def test_data_that_contains_itself_can_be_copied():
    X = [rows()]
    X.append(X)
    assert audit(lambda X, y: float(X[1] is X), X, Y, n_null=2, check_groups=False).real_score == 1


@pytest.mark.parametrize("make", [np.array, sparse.csr_matrix, sparse.csc_matrix])
def test_subsets_of_real_anndata_tables_stay_subsets(make):
    anndata = pytest.importorskip("anndata")
    table = anndata.AnnData(make(rows()), obs=pd.DataFrame({"age": np.arange(60.0)}, index=[str(i) for i in range(60)]))
    table.layers["counts"] = table.X.copy()
    chosen = np.random.default_rng(0).permutation(60)[:40]
    subset, genes = table[chosen], table[chosen, :2]

    def content(X):
        return X.toarray() if sparse.issparse(X) else np.asarray(X)

    for part, expected in ((subset.X, rows()[chosen]), (subset.layers["counts"], rows()[chosen]), (genes.X, rows()[chosen, :2]),
                           (subset.obs, chosen[:, None])):
        seen = []
        audit(lambda X, y: seen.append(content(X)) or 0.5, part, Y[chosen], n_null=2, check_groups=False)  # noqa: B023
        assert len(seen) == 3 and all(np.array_equal(each, expected) for each in seen)


def test_data_that_cannot_be_copied_is_passed_as_it_is():
    file = open(__file__)
    with file:
        assert audit(lambda X, y: float(X is file), file, Y, n_null=2, check_groups=False).real_score == 1


def test_a_time_series_is_cleared_only_when_it_is_said_to_be_one_series():
    X, _ = repeats(40, 4)
    y = np.random.default_rng(0).integers(0, 2, 160)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # neighbouring times look like repeats, so nothing is said about them
        assert audit(half, X, y, order=np.arange(160)).verdict == "cannot tell"
    assert audit(near_half(), X, y, order=np.arange(160), check_groups=False).verdict == "no inflation found"


def test_guessed_groups_work_together_with_strata():
    X, person = repeats(40, 4)
    site, seen = np.arange(160) % 4 // 2, []
    audit(lambda X, y: seen.append(y.copy()) or 0.5, X, person % 2, groups="inferred", strata=site, n_null=2)
    assert all(moved[site == 0].sum() == 40 for moved in seen)


def test_labels_that_change_within_an_individual_are_explained():
    with pytest.raises(ValueError, match="really changes within an individual"):
        audit(never, rows(), np.tile([0, 1], 30), groups=np.repeat(np.arange(30), 2))


def test_a_table_where_only_some_rows_have_a_repeat_is_suspicious():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 300))
    X[20:40] = X[:20] + 0.3 * rng.normal(size=(20, 300))
    assert find_groups(X).suspicious


@pytest.mark.parametrize("share", [0.15, 0.2, 0.5])
def test_an_outcome_group_that_differs_from_the_rest_is_not_called_repeats(share):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 500))
    X[: int(200 * share)] += rng.normal(size=500)
    assert not find_groups(X).suspicious
