"""Mistakes in the input that used to pass without a word: rows in another order, missing outcomes in a list of text, and copies that went unnoticed."""

import re
import warnings

import numpy as np
import pytest

from deadsalmon import audit, check_future, find_groups, shuffle_labels, trusted_cv
from deadsalmon.groups import copies_between

pd = pytest.importorskip("pandas")
AROUND = np.tile([0.49, 0.51], 10)


def scores(*values):
    """A pipeline that gives these scores one after another, the first on the labels as given."""
    left = iter(values)
    return lambda X, y: next(left)


def quiet(X, y, **given):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return audit(scores(0.6, *AROUND), X, y, **{"chance": 0.5, "check_groups": False, **given})


# --- rows in another order ------------------------------------------------------------------------------------------

def named(names=None):
    """20 people with 3 rows each, all inputs with the same row names."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(60, 5)), index=names or [f"sample {i}" for i in range(60)]).add_prefix("gene")
    person = pd.Series(np.repeat(np.arange(20), 3), index=table.index)
    return table, person % 2, person


def mixed(column):
    return column.sample(frac=1, random_state=1)


@pytest.mark.parametrize("names", [None, list(range(60))], ids=["names", "numbers"])
@pytest.mark.parametrize("which", ["y", "groups", "strata", "order"])
def test_inputs_that_name_the_same_rows_in_another_order_are_refused(which, names):
    X, y, person = named(names)
    given = {"groups": {"groups": mixed(person)}, "strata": {"strata": mixed(person)}, "order": {"order": mixed(person)}}.get(which, {})
    with pytest.raises(ValueError, match=f"{which} names the same rows as X, but in another order"):
        quiet(X, mixed(y) if which == "y" else y, **given)


def test_the_way_out_of_another_order_works():
    X, y, _ = named()
    with pytest.raises(ValueError) as told:
        quiet(X, mixed(y))
    assert "Pass y.loc[X.index]" in str(told.value) and "y.to_numpy()" in str(told.value)
    assert quiet(X, mixed(y).loc[X.index]).verdict == quiet(X, mixed(y).to_numpy()).verdict == "no inflation found"


@pytest.mark.parametrize("kind", ["table", "AnnData"])
def test_a_table_that_was_numbered_anew_gets_both_ways_out(kind):
    """After sorting, X was scaled and got new row numbers, so the order is right although the names differ. Sorting y like X would mix up the rows."""
    X, y, _ = named(list(range(60)))
    X, y = X.sample(frac=1, random_state=1), mixed(y)
    assert X.index.equals(y.index)
    X = pd.DataFrame(X.to_numpy()) if kind == "table" else pytest.importorskip("anndata").AnnData(X.to_numpy())
    with pytest.raises(ValueError) as told:
        quiet(X, y)
    told = str(told.value)
    assert "X is numbered from 0" in told and told.index("pass y.to_numpy()") < told.index("If not, ")
    assert quiet(X, y.to_numpy()).verdict == "no inflation found"


def test_the_way_out_never_names_what_an_anndata_object_does_not_have():
    anndata = pytest.importorskip("anndata")
    X, y, _ = named(list(range(5, 65)))
    cells = anndata.AnnData(X)
    with pytest.raises(ValueError, match="give both the same names") as told:
        quiet({"rna": cells, "atac": cells[::-1].copy()}, y.to_numpy())
    assert "to_numpy" not in str(told.value)


def test_whole_numbers_and_the_same_numbers_with_a_point_are_the_same_names():
    X, y, _ = named(list(range(1, 61)))
    y.index = y.index.astype(float)
    assert quiet(X, y).verdict == "no inflation found"
    with pytest.raises(ValueError, match="in another order"):
        quiet(X, mixed(y))


def test_the_line_for_names_that_only_match_as_text_works():
    anndata = pytest.importorskip("anndata")
    X, y, _ = named(list(range(5, 65)))
    with pytest.raises(ValueError) as told:
        quiet(anndata.AnnData(X.set_axis(X.index.astype(str))), mixed(y))
    line = "y.set_axis(y.index.astype(str)).loc[X.obs_names.astype(str)]"
    assert line in str(told.value)
    X = anndata.AnnData(X.set_axis(X.index.astype(str)))
    assert (eval(line, {"X": X, "y": mixed(y)}).to_numpy() == y.to_numpy()).all()  # noqa: S307
    assert quiet(X, eval(line, {"X": X, "y": mixed(y)})).verdict == "no inflation found"  # noqa: S307


@pytest.mark.parametrize("kind", [float, object])
def test_numbers_that_anndata_turned_into_text_are_compared_however_they_were_stored(kind):
    X, y, _ = named(list(range(5, 65)))
    y.index = y.index.astype(kind)
    X = X.set_axis(y.index.map(str))
    assert quiet(X, y).verdict == "no inflation found"
    with pytest.raises(ValueError, match="in another order"):
        quiet(X, mixed(y))


@pytest.mark.parametrize("names", [range(60), [f"s{i}" for i in range(60)], pd.date_range("2024", periods=60), np.arange(60) + 0.5,
                                   pd.MultiIndex.from_product([range(20), range(3), [0]])], ids=["numbers", "text", "dates", "decimals", "three levels"])
def test_a_table_with_names_of_two_levels_is_accepted(names):
    X, y, person = named()
    X.index = pd.MultiIndex.from_product([range(20), range(3)], names=["patient", "visit"])
    y.index = person.index = names
    assert quiet(X, y).verdict == quiet(X, y.to_numpy(), groups=person).verdict == "no inflation found"
    assert quiet(X.set_axis(names), y.set_axis(X.index)).verdict == "no inflation found"
    with pytest.raises(ValueError, match="in another order"):
        quiet(X, mixed(y.set_axis(X.index)))


@pytest.mark.parametrize("X_as", [lambda X: X.to_numpy(), lambda X: X.reset_index(drop=True), lambda X: {"genes": X.to_numpy()}], ids=["array", "numbered anew", "dict"])
def test_without_the_names_of_x_neither_of_two_other_inputs_is_said_to_be_right(X_as):
    """Here y is the one in another order. Sorting groups like y would put both out of line with X, and then nothing would look wrong."""
    X, y, person = named()
    for check in (lambda: quiet(X_as(X), mixed(y), groups=person), lambda: check_future(lambda X, y: np.zeros(60), X.to_numpy(), mixed(y), order=person)):
        with pytest.raises(ValueError, match="cannot tell which of the two is in the order of X") as told:
            check()
        assert re.search(r"y\.loc\[(groups|order)\.index\] or (groups|order)\.loc\[y\.index\]", str(told.value)) and "Pass" not in str(told.value)
    with pytest.raises(ValueError, match=re.escape("Pass strata.loc[y.index]")):
        shuffle_labels(mixed(y), 0, strata=person)


NUMBERS, DAYS = pd.Index(range(1000, 1060)), pd.date_range("2024", periods=60, tz="UTC")
STORED = {
    "numbers that can have gaps": (NUMBERS, NUMBERS.astype("Int64")), "row numbers": (pd.RangeIndex(60), pd.Index(range(60), dtype="Int64")), "two time zones": (DAYS, DAYS.tz_convert("Europe/Berlin")),
    "categories in an order": (pd.CategoricalIndex(NUMBERS), pd.CategoricalIndex(NUMBERS, ordered=True)), "categories of text": (pd.CategoricalIndex(NUMBERS.astype(str)), NUMBERS),
    "text and numbers": (pd.Index(["12a", *map(str, NUMBERS[1:])]), pd.Index(["12a", *NUMBERS[1:]], dtype=object)),
    "two levels": tuple(pd.MultiIndex.from_arrays([names, range(60)]) for names in (NUMBERS, NUMBERS.astype("Int64"))),
    "a missing name": (pd.Index([1, None, *range(3, 61)], dtype="Int64"), pd.Index([1, None, *range(3, 61)], dtype="Int64")),
}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("kind", STORED)
def test_the_same_names_stored_in_another_way_are_the_same_names(kind, swap):
    X, y, _ = named()
    X.index, y.index = STORED[kind][::-1] if swap else STORED[kind]
    assert quiet(X, y).verdict == "no inflation found"
    with pytest.raises(ValueError, match="in another order"):
        quiet(X, mixed(y))
    if kind in ("numbers that can have gaps", "two time zones"):
        assert quiet(X, mixed(y).loc[X.index]).verdict == "no inflation found"


def test_names_that_repeat_are_not_to_be_sorted():
    """Sorting would mix up the visits of each person, and then nothing would look wrong any more."""
    X, y, person = named()
    X.index = y.index = person
    for other in (mixed(y), y.set_axis(np.repeat(range(20), [4, 2, *[3] * 18]))):
        with pytest.raises(ValueError, match="cannot tell which row is which") as told:
            quiet(X, other)
        assert "ort both" not in str(told.value) and ".loc" not in str(told.value) and "from one table" in str(told.value)


def test_tables_of_a_dict_that_are_not_about_the_rows_are_left_alone():
    X, y, _ = named()
    genes = pd.Series(range(5), index=X.columns)
    assert quiet({"counts": X, "length": genes, "pathway": genes[::-1]}, y).verdict == "no inflation found"


def test_other_names_are_compared_quickly(monkeypatch):
    """Turning a million names into text takes seconds."""
    X, y, _ = named(list(range(5, 65)))
    monkeypatch.setattr(pd.Index, "map", lambda *_: pytest.fail("not needed for names of one kind"))
    assert quiet(X, y.set_axis(range(6, 66))).verdict == "no inflation found"
    assert quiet(X.set_axis([f"sample {i}" for i in range(60)]), y).verdict == "no inflation found"


def test_two_columns_are_compared_even_if_the_table_has_no_names():
    X, y, person = named()
    with pytest.raises(ValueError, match="groups names the same rows as y"):
        quiet(X.to_numpy(), y, groups=mixed(person))


def test_each_table_of_a_dict_is_compared():
    X, y, _ = named()
    with pytest.raises(ValueError, match=re.escape('X["blood"] names the same rows as X["genes"]')):
        quiet({"genes": X, "blood": mixed(X)}, y)


def test_an_anndata_object_is_compared_by_its_row_names():
    anndata = pytest.importorskip("anndata")
    X, y, _ = named()
    cells = anndata.AnnData(X)
    assert quiet(cells, y).verdict == "no inflation found"
    with pytest.raises(ValueError, match=re.escape("y.loc[X.obs_names]")):
        quiet(cells, mixed(y))


def test_a_name_with_several_rows_is_compared_too():
    X, y, person = named([f"person {i // 3}" for i in range(60)])
    with pytest.raises(ValueError, match="in another order or number") as told:
        quiet(X, mixed(y))
    assert ".loc" not in str(told.value)


def test_the_groups_of_the_baseline_are_compared():
    linear = pytest.importorskip("sklearn.linear_model")
    X, y, person = named()
    baseline = trusted_cv(linear.LogisticRegression(), scoring="roc_auc", groups=mixed(person))
    with pytest.raises(ValueError, match="the groups of trusted_cv names the same rows as X"):
        quiet(X, y, strata=person, chance=baseline)
    with pytest.raises(ValueError, match="another order"):
        baseline(X, y.to_numpy())


def test_shuffling_and_the_forecast_check_compare_the_order_too():
    X, y, person = named()
    with pytest.raises(ValueError, match="groups names the same rows as y"):
        shuffle_labels(y, 0, groups=mixed(person))
    time = pd.Series(np.arange(60), index=X.index)
    with pytest.raises(ValueError, match="order names the same rows as X"):
        check_future(lambda X, y: np.zeros(60), X, y, order=mixed(time))


@pytest.mark.parametrize("change", [
    lambda X, y: (X, y.reset_index(drop=True)),
    lambda X, y: (X.iloc[:-1], y.iloc[1:]),  # the outcome of the next day
    lambda X, y: (X.reset_index(drop=True)[X.reset_index(drop=True).index % 7 > 0], y.reset_index(drop=True)[:51]),
    lambda X, y: (X, y.set_axis([f"other {i}" for i in range(60)])),
    lambda X, y: (X, y.set_axis([*X.index[1:], "one more"])),
    lambda X, y: (X, y.set_axis([*X.index[1:], X.index[1]])),
], ids=["no names", "shifted by one", "rows left out", "other names", "one other name", "one name twice"])
def test_other_row_names_are_no_reason_to_stop(change):
    X, y = change(*named()[:2])
    assert quiet(X, y).verdict == "no inflation found"


# --- missing outcomes in text ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("store", [list, np.array, lambda values: np.array(values, dtype=object), lambda values: np.array(values).astype("S")], ids=["list", "array of text", "array of objects", "bytes"])
def test_missing_outcomes_among_text_are_refused(store):
    y = ["yes", "no", float("nan")] * 20
    with pytest.raises(ValueError, match="20 rows have no label"):
        quiet(np.zeros((60, 3)), store(y), chance=1 / 3)
    with pytest.raises(ValueError, match="20 rows have no label"):
        shuffle_labels(store(y), 0)
    with pytest.raises(ValueError, match="groups has missing values"):
        quiet(np.zeros((60, 3)), np.tile([0, 1], 30), groups=store([f"P{i}" for i in range(59)] + [float("nan")]))


@pytest.mark.skipif(not hasattr(getattr(np, "dtypes", None), "StringDType"), reason="numpy 2 has this type")
def test_missing_outcomes_in_text_of_any_length_are_refused():
    answers = np.array(["yes", "no", float("nan")] * 20, dtype=np.dtypes.StringDType())
    with pytest.raises(ValueError, match="20 rows have no label"):
        quiet(np.zeros((60, 3)), answers)
    with pytest.raises(ValueError, match="groups has missing values"):
        quiet(np.zeros((60, 3)), np.arange(60) % 2, groups=answers)


def test_a_baseline_on_its_own_refuses_missing_outcomes_among_text():
    dummy = pytest.importorskip("sklearn.dummy")
    with pytest.raises(ValueError, match="20 rows have no label"):
        trusted_cv(dummy.DummyClassifier(), scoring="accuracy")(np.zeros((60, 3)), ["yes", "no", float("nan")] * 20)


def test_none_can_be_an_answer():
    assert quiet(np.zeros((60, 3)), ["none", "None", "mild"] * 20, chance=1 / 3).design["commonest"] == pytest.approx(1 / 3)


# --- copies that went unnoticed -------------------------------------------------------------------------------------

def visits(rng, people=60, each=3, fixed=12, moving=2):
    """Several visits per person, at which most columns do not change."""
    person = np.repeat(np.arange(people), each)
    return np.hstack([rng.normal(size=(people, fixed))[person], rng.normal(size=(len(person), moving))]), person


@pytest.mark.parametrize("each, fixed, moving", [(2, 12, 2), (3, 12, 2), (3, 25, 3), (3, 8, 8), (1, 12, 2)])
def test_copies_are_noticed_if_a_person_has_similar_visits(each, fixed, moving):
    X, person = visits(np.random.default_rng(0), each=each, fixed=fixed, moving=moving)
    again = person < 15
    twice, names = np.vstack([X, X[again]]), np.r_[person, person[again] + 1000]
    assert quiet(twice, names % 2, groups=names, check_groups=True).shared_copies == 2 * again.sum()
    assert copies_between(X, person)[0] == 0


def test_similar_visits_of_people_who_agree_by_chance_are_no_copies():
    """Coarse answers: others nearly agree as well, so equal rows prove nothing."""
    for table in range(20):
        rng = np.random.default_rng(table)
        X = rng.integers(0, 3, (60, 6))[np.repeat(np.arange(60), 3)].astype(float)
        assert copies_between(X, np.repeat(np.arange(60), 3))[0] == 0


def drifting(rng, people, rows):
    """10 vital signs that drift together, as whole numbers. Different people often agree in all of them."""
    together, alone = np.cumsum(0.3 * rng.normal(size=(people, rows, 1)), axis=1), np.cumsum(0.3 * rng.normal(size=(people, rows, 10)), axis=1)
    return np.round(0.9 * together + 0.1 * alone).reshape(-1, 10), np.repeat(np.arange(people), rows)


@pytest.mark.parametrize("people, rows", [(5, 200), (10, 100), (20, 60)])
def test_different_people_with_many_alike_rows_are_no_copies(people, rows):
    """An early version of 0.5.2 said so of 5 to 14 of 20 such tables, and 0.5.1 of 1."""
    assert sum(copies_between(*drifting(np.random.default_rng(table), people, rows))[0] > 0 for table in range(20)) <= 2


def test_different_people_with_alike_answers_at_every_visit_are_no_copies():
    called = 0
    for table in range(20):
        rng = np.random.default_rng(table)
        person = np.repeat(np.arange(100), 5)
        answers = np.clip(np.round(2 + 0.9 * rng.normal(size=(100, 1)) + 0.43 * rng.normal(size=(100, 15))), 0, 4)[person]
        changed = rng.random(answers.shape) < 0.05
        answers[changed] = rng.integers(0, 5, changed.sum())
        called += copies_between(answers, person)[0] > 0
    assert called <= 1


@pytest.mark.parametrize("people, rows, standard", [(30, 20, 10), (30, 20, 3), (30, 20, 20), (100, 5, 20), (60, 3, 10), (60, 3, 3)])
def test_people_on_the_same_standard_settings_are_no_copies(people, rows, standard):
    """Some share the usual settings of a device, each value sometimes one step off. An early version of 0.5.2 said so of nearly all such tables, and 0.5.1 of none."""
    called = 0
    for table in range(20):
        rng = np.random.default_rng(table)
        settings = np.array([12, 5, 8, 9, 16, 30, 2, 10, 12, 5, 8, 7]) + rng.integers(-6, 7, (people, 12))
        settings[:standard] = settings[0]
        off = rng.integers(-1, 2, (people * rows, 12)) * (rng.random((people * rows, 12)) < 0.1)
        called += copies_between(np.repeat(settings, rows, axis=0) + off, np.repeat(np.arange(people), rows))[0] > 0
    assert called <= 1


def test_one_person_who_never_leaves_the_standard_is_no_copy():
    X, person = visits(np.random.default_rng(0))
    X[:6] = X[0]  # all visits of the first person, and one of the second
    X[[3, 5], -2:] += [[1], [2]]
    assert copies_between(X, person) == (0, 4)


def test_a_few_entries_with_one_value_changed_do_not_hide_the_copies_of_visits():
    X, person = visits(np.random.default_rng(0))
    again, nearly = person < 15, (person >= 20) & (person < 30)
    changed = X[nearly].copy()
    changed[:, 3] += 1
    assert copies_between(np.vstack([X, X[again], changed]), np.r_[person, person[again] + 100, person[nearly] + 200])[0] == 2 * again.sum()


def test_one_copied_visit_is_mentioned():
    """It could also be someone who shares a standard with the other person, so it is not sure."""
    X, person = visits(np.random.default_rng(0))
    assert copies_between(np.vstack([X, X[:1]]), np.r_[person, 60]) == (0, 2)


@pytest.mark.parametrize("off", [0.05, 0.1])
@pytest.mark.parametrize("rows", ["1 or 10", "1 to 3", "2 to 6"])
def test_people_on_a_standard_with_unequal_numbers_of_rows_are_no_copies(rows, off):
    called = 0
    for table in range(40):
        rng = np.random.default_rng(table)
        each = {"1 or 10": rng.choice([1, 10], 60), "1 to 3": rng.integers(1, 4, 60), "2 to 6": rng.integers(2, 7, 60)}[rows]
        settings = np.array([12, 5, 8, 9, 16, 30, 2, 10, 12, 5, 8, 7]) + rng.integers(-6, 7, (60, 12))
        settings[:3] = settings[0]
        person = np.repeat(np.arange(60), each)
        changed = rng.integers(-1, 2, (len(person), 12)) * (rng.random((len(person), 12)) < off)
        called += copies_between(settings[person] + changed, person)[0] > 0
    assert called <= 6  # as many as by 0.5.1. With single rows counted as whole people, it was up to 19


def less_precise(X):
    return X.astype(np.float32).astype(float)


@pytest.mark.parametrize("scale", [1e-12, 1, 1e9])
def test_copies_are_noticed_in_another_precision(scale):
    X = np.random.default_rng(0).normal(size=(100, 20)) * scale
    twice = np.vstack([X, less_precise(X[:20])])
    assert quiet(twice, np.arange(120) % 2).shared_copies == 40 and find_groups(twice).copies == 40
    same = np.r_[np.full(100, 0.1), less_precise(np.full(20, 0.1))]
    assert copies_between(np.column_stack([twice, same]), np.arange(120)) == (40, 0)


def test_copies_are_noticed_after_a_pca():
    decomposition = pytest.importorskip("sklearn.decomposition")
    X = np.random.default_rng(0).normal(size=(120, 60))
    parts = decomposition.PCA(20).fit_transform(np.vstack([X, X[:30]]))
    assert quiet(parts, np.arange(150) % 2).shared_copies == 60


def test_copies_are_noticed_in_a_sparse_table_of_another_precision():
    sparse = pytest.importorskip("scipy.sparse")
    X = np.random.default_rng(0).exponential(size=(100, 40)) * (np.random.default_rng(1).random((100, 40)) < 0.5)
    assert quiet(sparse.csr_matrix(np.vstack([X, less_precise(X[:20])])), np.arange(120) % 2).shared_copies == 40


def test_large_whole_numbers_and_tiny_values_stay_different():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(50, 10))
    for last in (2**30 + rng.permutation(100), 1e-300 * np.arange(1, 101), 1e300 * np.arange(1, 101) / 100):
        assert copies_between(np.column_stack([np.vstack([base, base]), last]), np.arange(100))[0] == 0


def times(kind, minutes):
    time = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(minutes, unit="min"))
    if kind == "Julian date":
        return 2460310.5 + np.asarray(minutes) / 1440
    if "pyarrow" in kind:
        pytest.importorskip("pyarrow")
        return (time.dt.date if "date32" in kind else time).astype(kind)
    return time.dt.tz_localize("Europe/Paris") if kind == "in a time zone" else time


TIMES = ["datetime", "in a time zone", "timestamp[us][pyarrow]", "date32[pyarrow]"]


@pytest.mark.parametrize("kind", TIMES)
def test_a_time_of_the_same_record_does_not_hide_the_copy(kind):
    X, time = np.random.default_rng(0).normal(size=(100, 20)), np.random.default_rng(1).permutation(5000)[:120] * 1440
    table = pd.DataFrame(np.vstack([X, X[:20]])).assign(entered=times(kind, time))
    found = quiet(table, np.arange(120) % 2)
    assert (found.shared_copies, found.unsure_copies) == (0, 40) and "times or whole numbers that differ in every row" in str(found)
    table = table.assign(entered=times(kind, np.r_[time[:100], time[:20]]))
    table.loc[[5, 105], "entered"] = None
    assert quiet(table, np.arange(120) % 2).shared_copies == find_groups(table).copies == 40


@pytest.mark.parametrize("kind", ["datetime", "Julian date"])
def test_different_people_of_the_same_day_are_no_copies(kind):
    """All columns but the time are the weather of the day."""
    rng = np.random.default_rng(0)
    day = rng.integers(0, 40, 100)
    table = pd.DataFrame(rng.normal(15, 5, (40, 10)).round(1)[day]).assign(at=times(kind, day * 1440 + rng.permutation(600)[:100]))
    assert copies_between(table, np.arange(100))[0] == 0
    if kind == "Julian date":
        assert copies_between(table.assign(at=np.where(np.arange(100) < 3, 0, table["at"])), np.arange(100))[0] == 0  # 0 stands for a missing time


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("start, length", [(2460310.5, 0.12), (1.77e9, 60)], ids=["Julian date of one morning", "seconds of one minute"])
def test_times_that_all_look_the_same_after_seven_digits_still_differ(start, length, sparse):
    rng = np.random.default_rng(0)
    table = np.column_stack([rng.normal(size=(12, 10))[rng.integers(0, 12, 100)], start + length * rng.random(100)])
    table = pytest.importorskip("scipy.sparse").csr_array(table) if sparse else table
    assert copies_between(table, np.arange(100)) == (0, 100)


# --- rows that could not be judged ----------------------------------------------------------------------------------

def fingerprints(copied):
    X = (np.random.default_rng(0).random((120, 1024)) < 0.05).astype(float)
    return np.vstack([X, X[:copied]])


def test_equal_rows_that_may_be_chance_are_mentioned():
    found = quiet(fingerprints(30), np.arange(150) % 2)
    assert (found.verdict, found.shared_copies, found.unsure_copies) == ("no inflation found", 0, 60)
    assert any(why.startswith("60 rows equal another row") for why in found.reasons())
    found = quiet(fingerprints(0), np.arange(120) % 2)
    assert found.unsure_copies == 0 and "rows equal" not in str(found)


def test_equal_rows_in_a_sparse_table_are_mentioned():
    sparse = pytest.importorskip("scipy.sparse")
    assert quiet(sparse.csr_matrix(fingerprints(30)), np.arange(150) % 2).unsure_copies == 60
    X = sparse.random(1000, 1024, 0.02, random_state=0, format="csr")
    X.data[:] = 1
    found = quiet(sparse.vstack([X, X[:250]]).tocsr(), np.arange(1250) % 2)
    assert (found.shared_copies, found.unsure_copies) == (0, 500)


@pytest.mark.parametrize("filled", [0.45, 0.3])
def test_equal_rows_in_a_table_of_mostly_gaps_are_mentioned(filled):
    rng = np.random.default_rng(0)
    X = np.where(rng.random((120, 60)) < filled, rng.normal(size=(120, 60)), np.nan)
    assert copies_between(np.vstack([X, X[:30]]), np.arange(150)) == (0, 60)


def test_equal_rows_are_mentioned_if_the_id_of_both_is_missing():
    rng = np.random.default_rng(0)
    answers, number = rng.integers(0, 5, (120, 4)).astype(float), rng.permutation(9000)[:120].astype(float)
    number[:30] = np.nan
    X = np.column_stack([answers, number])
    assert copies_between(np.vstack([X, X[:30]]), np.arange(150))[1] >= 60


def test_many_large_whole_numbers_do_not_slow_the_search(monkeypatch):
    """Each column that may be an ID has to be sorted. More than a few cannot all be IDs, so the rest can be left."""
    calls = []
    for name in ("argsort", "unique"):
        sort = getattr(np, name)
        monkeypatch.setattr(np, name, lambda *given, sort=sort, **more: calls.append(1) or sort(*given, **more))
    copies_between(np.random.default_rng(0).integers(0, 10**9, (200, 3000)), np.arange(200))
    assert len(calls) < 5000


def test_rows_that_only_differ_in_a_number_that_may_be_an_id_are_mentioned():
    X = np.random.default_rng(0).normal(size=(100, 20))
    twice = np.column_stack([np.random.default_rng(1).permutation(90_000)[:120], np.vstack([X, X[:20]])])
    found = quiet(twice, np.arange(120) % 2)
    assert (found.shared_copies, found.unsure_copies) == (0, 40) and "whole numbers that differ in every row" in str(found)


def test_a_table_of_little_but_an_id_is_not_full_of_equal_rows():
    rng = np.random.default_rng(0)
    assert quiet(np.column_stack([rng.permutation(9000)[:100], rng.integers(0, 2, 100)]).astype(float), np.arange(100) % 2).unsure_copies == 0


def test_measurements_in_large_whole_numbers_are_not_taken_for_ids():
    """No two people share an intensity, so all of them would look like IDs, and sex, dose and site alone agree often."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(10**5, 10**9, (60, 30)), rng.integers(0, 2, 60), rng.integers(0, 3, 60), rng.integers(0, 3, 60)]).astype(float)
    assert quiet(X, np.arange(60) % 2).unsure_copies == 0


def test_a_whole_number_that_some_people_share_is_a_measurement():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(50, 10))
    number = np.r_[np.arange(0, 100, 2), np.arange(100, 0, -2)] * 7.0  # equal values, but never next to each other
    number[[10, 90]] = 7001, 7002
    assert quiet(np.column_stack([np.vstack([base, base]), number]), np.arange(100) % 2).unsure_copies == 0


def test_rows_without_any_measurement_are_not_called_equal():
    X = np.random.default_rng(0).normal(size=(60, 12))
    X[:10] = np.nan
    assert quiet(X, np.arange(60) % 2).unsure_copies == 0


def test_a_series_in_time_is_not_told_about_copies():
    X = np.random.default_rng(0).normal(size=(60, 5))
    assert "not looked for" not in str(quiet(X, np.arange(60) % 2, groups=np.repeat([0, 1, 2], 20), order=np.arange(60)))


def test_the_answer_says_when_nobody_looked_for_copies():
    X = np.random.default_rng(0).normal(size=(60, 20))
    found = quiet(X, np.arange(60) % 2, groups=np.arange(60))
    assert found.design["copies_compared"] is None and "Exact copies were not looked for, because of check_groups=False" in str(found)
    assert "not looked for" not in str(quiet(X, np.arange(60) % 2)) + str(quiet(X, np.arange(60) % 2, groups=np.arange(60), check_groups=True))


def test_a_clean_answer_names_the_balance_of_the_folds():
    linear = pytest.importorskip("sklearn.linear_model")
    X, y = np.random.default_rng(0).normal(size=(60, 5)), np.arange(60) % 2
    level = trusted_cv(linear.LogisticRegression(), scoring="accuracy")
    found = quiet(X, y, chance=level)
    found = found if found.verdict == "no inflation found" else audit(lambda X, y: level(X, y) + 1e-6, X, y, chance=level, check_groups=False)
    assert "KFold and GroupKFold need balanced=False" in str(found)
