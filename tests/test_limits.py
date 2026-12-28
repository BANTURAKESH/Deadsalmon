"""The exact limits of the rules. Each test failed when the bug it is about was planted in a copy of the library."""

import doctest
import json
import sys
import warnings

import numpy as np
import pytest

from deadsalmon import AuditResult, GroupCheck, audit, find_groups, shuffle_labels

X, Y = np.zeros((60, 1)), np.repeat([0, 1], 30)
SPREAD = np.linspace(-1, 1, 20) / np.linspace(-1, 1, 20).std(ddof=1)  # 20 numbers with mean 0 and standard deviation 1


def scores(null, real=0.5):
    """A pipeline that gives `real` first and then these scores, whatever the labels are."""
    left = iter([real, *null])
    return lambda X, y: next(left)


def test_alpha_sets_the_width_of_the_bounds():
    null = 0.6 + 0.1 * SPREAD
    wide, narrow, none = (audit(scores(null), X, Y, check_groups=False, alpha=alpha) for alpha in (0.01, 0.05, 0.5))
    # 2.539 and 1.729 are the 99% and 95% points of the t distribution with 19 degrees of freedom, as printed in tables.
    assert (0.6 - wide.lower_bound) / (0.1 / 20**0.5) == pytest.approx(2.539, abs=0.001)
    assert (0.6 - narrow.lower_bound) / (0.1 / 20**0.5) == pytest.approx(1.729, abs=0.001)
    assert none.lower_bound == pytest.approx(0.6)


def test_an_excess_of_exactly_min_inflation_counts():
    null = np.array([0.625, 0.875])  # these numbers have no rounding error: the mean is 0.75 and the excess 0.25
    assert AuditResult(0.9, null, 0.5, 0.7, min_inflation=0.25).verdict == "inflated"
    assert AuditResult(0.9, null, 0.5, 0.7, min_inflation=0.2501).verdict == "slightly above chance"


@pytest.mark.parametrize("perfect, chance", [(1.0, 0.5), (0.0, -0.3)])
def test_a_perfect_score_that_never_changes_is_a_leak_and_not_a_pipeline_that_ignores_the_labels(perfect, chance):
    assert audit(lambda X, y: perfect, X, Y, chance=chance, check_groups=False).verdict == "inflated"
    assert audit(lambda X, y: perfect - 0.1, X, Y, chance=chance, check_groups=False).verdict == "cannot tell"


@pytest.mark.parametrize("ahead, shuffles, verdict", [
    (10, 10, "cannot tell"), (18, 20, "cannot tell"),  # by luck in 0.00098 and 0.0002 of audits
    (9, 10, "no inflation found"), (17, 20, "no inflation found"),  # 0.011 and 0.0013
])
def test_ahead_in_more_shuffles_than_luck_gives_once_in_a_thousand_clears_nothing(ahead, shuffles, verdict):
    null = 0.5 + 0.01 * np.linspace(-1, 1, shuffles)
    assert AuditResult(0.5, null, 0.5, 0.49, ahead=ahead).verdict == verdict


@pytest.mark.parametrize("errors_below, below", [(3.4, False), (3.8, True)])
def test_scores_count_as_below_chance_when_luck_gives_that_once_in_a_thousand(errors_below, below):
    """For 20 shuffles the limit is 3.58 standard errors, as printed in tables of the t distribution."""
    null = 0.5 + 0.1 * (SPREAD - errors_below / 20**0.5)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        assert audit(scores(null), X, Y, check_groups=False).below_chance is below
    assert len(notes) == below


def test_a_series_needs_ten_rows_and_ten_are_enough():
    ten = np.arange(10)
    assert sorted(shuffle_labels(ten, 0, order=ten)) == ten.tolist()
    with pytest.raises(ValueError, match="at least 10 rows"):
        shuffle_labels(ten[:9], 0, order=ten[:9])


def test_every_series_is_moved_by_10_to_90_percent_of_its_length():
    for n in range(10, 61):
        rows, rng = np.arange(n), np.random.default_rng(n)
        moved_by = {int(np.flatnonzero(shuffle_labels(rows, rng, order=rows) == 0)[0]) for _ in range(500)}
        assert moved_by == {k for k in range(n) if n <= 10 * k <= 9 * n}, n


def test_rows_with_the_same_time_keep_their_order():
    rows = np.arange(400)
    time = rows % 3  # so in time, rows 0, 3, 6 and so on come first, then 1, 4, 7, then 2, 5, 8
    in_time = np.concatenate([rows[::3], rows[1::3], rows[2::3]])
    moved = shuffle_labels(rows, 0, order=time)[in_time]
    start = int(np.flatnonzero(moved == 0)[0])
    assert np.array_equal(np.roll(moved, -start), in_time)


def test_a_table_that_could_not_be_searched_is_not_said_to_have_no_repeats():
    with pytest.warns(UserWarning, match="could not check this table and assumed no repeats"):
        audit(scores(0.5 + 0.1 * SPREAD), X, Y, groups="inferred")


@pytest.mark.parametrize("rows, linked, suspicious", [(59, 0.2, True), (59, 0.19, False), (60, 0.1, True), (60, 0.09, False)])
def test_small_tables_need_twice_as_many_look_alikes_to_be_suspicious(rows, linked, suspicious):
    assert GroupCheck(np.arange(rows), linked).suspicious is suspicious


@pytest.mark.parametrize("gap", [np.nan, np.inf])
def test_a_column_that_is_mostly_gaps_does_not_count_as_a_column(gap):
    table = np.random.default_rng(0).normal(size=(100, 20))  # 20 columns are the fewest that can be searched
    table[:40, 0] = gap
    assert find_groups(table).checked
    table[:60, 0] = gap
    assert not find_groups(table).checked


def lookalikes(people):
    rng = np.random.default_rng(0)
    return np.repeat(rng.normal(size=(people, 100)), 60 // people, axis=0) + 0.1 * rng.normal(size=(60, 100))


@pytest.mark.parametrize("message, table, labels, null, options", [
    ("clearly below chance", X, Y, 0.3, {"check_groups": False}),
    ("look like repeats", lookalikes(20), Y, 0.5, {}),
    ("could not check this table", X, Y, 0.5, {"groups": "inferred"}),
    ("varies within the guessed groups", lookalikes(20), np.arange(60), 0.5, {"groups": "inferred", "chance": 0.5}),
    ("25% of rows look like repeats but", lookalikes(20), np.where(np.arange(60) < 15, np.arange(60) + 2, np.arange(60) // 3 % 2), 0.5,
     {"groups": "inferred", "chance": 0.5}),
    ("still resemble the real ones", lookalikes(6), Y, 0.5, {"groups": "inferred"}),
    ("only 6 ways", X, Y, 0.5, {"groups": np.arange(60) // 15}),
    ("every label is the same", X, Y, 0.5, {"strata": np.arange(60) // 20, "check_groups": False}),
])
def test_warnings_point_to_the_line_that_called_audit(message, table, labels, null, options):
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        audit(scores(null + 0.1 * SPREAD), table, labels, **options)
    assert any(message in str(note.message) for note in notes)
    assert {note.filename for note in notes} == {__file__}


def test_the_mapper_runs_the_baseline_too():
    sizes = []

    def counting(function, shuffles):
        found = [function(labels) for labels in shuffles]
        sizes.append(len(found))
        return found

    audit(lambda X, y: float(y[0]), X, Y, chance=lambda X, y: float(y[1]), n_null=7, mapper=counting, check_groups=False)
    assert sizes == [1, 7, 6]  # the baseline is tried once before the long part


@pytest.mark.parametrize("excess, verdict", [(0.1, "inflated"), (0.03, "slightly above chance"), (0.0, "no inflation found"), (-0.1, "cannot tell")])
@pytest.mark.parametrize("shift", [-0.5, 3.0])
@pytest.mark.filterwarnings("ignore:null scores average")
def test_adding_a_number_to_every_score_and_to_chance_changes_nothing(excess, verdict, shift):
    null = 0.5 + excess + 0.02 * SPREAD
    plain, shifted = (audit(scores(null + by, real=0.52 + by), X, Y, chance=0.5 + by, min_inflation=0.05, check_groups=False) for by in (0, shift))
    assert plain.verdict == shifted.verdict == verdict
    assert plain.inflation == pytest.approx(shifted.inflation) and plain.p_value == shifted.p_value


@pytest.mark.parametrize("rename", [
    lambda person: 11 - person, lambda person: 100 - 7 * person, lambda person: np.char.add("p", person.astype(str)),
], ids=["reversed", "numbers with gaps", "text"])
def test_other_names_for_the_groups_keep_whole_groups_and_the_number_with_each_label(rename):
    rng = np.random.default_rng(0)
    person = rng.permutation(np.repeat(np.arange(12), np.arange(1, 13)))  # 1 to 12 rows each, in mixed order
    labels = person % 3
    for seed in range(20):
        moved = shuffle_labels(labels, seed, groups=rename(person))
        each = [set(moved[person == name].tolist()) for name in range(12)]
        assert all(len(found) == 1 for found in each)
        assert sorted(found.pop() for found in each) == [0] * 4 + [1] * 4 + [2] * 4


def test_settings_given_as_numpy_numbers_can_be_saved():
    options = {"n_null": np.int64(5), "alpha": np.float32(0.25), "min_inflation": np.float32(0.5), "seed": np.int64(3)}
    result = audit(lambda X, y: float(y[0]), X, Y, check_groups=False, **options)
    saved = json.loads(json.dumps(result.to_dict()))
    assert (saved["design"]["n_null"], saved["design"]["alpha"], saved["min_inflation"], saved["design"]["seed"]) == (5, 0.25, 0.5, 3)
    assert len(audit(lambda X, y: float(y[0]), X, Y, check_groups=False, n_null=5.0).null_scores) == 5


@pytest.mark.parametrize("module", ["core", "groups"])
def test_the_examples_in_the_docstrings_print_what_they_say(module):
    failed, tried = doctest.testmod(sys.modules[f"deadsalmon.{module}"])
    assert tried and not failed


def test_scores_that_differ_only_by_rounding_are_ties():
    tie = 0.1 + 0.2  # which is 0.30000000000000004
    assert AuditResult(tie, np.array([0.3, 0.3, 0.3, 0.1]), 0.5, 0.2).p_value == 0.8
    assert AuditResult(1.0 + 1e-6, np.full(4, 1.0), 0.5, 0.2).p_value == 0.2  # a small difference is still a difference


def test_a_steady_small_excess_is_an_excess_and_a_tie_is_not():
    assert audit(scores([0.500001] * 20, 0.5), X, Y, chance=0.5, check_groups=False).verdict == "inflated"
    result = audit(scores([0.5] * 15 + [0.51] * 2 + [0.49] * 3), X, Y, chance=0.5, check_groups=False)
    assert result.ahead == 2 and result.verdict == "no inflation found"


def test_the_sentence_for_a_paper_names_the_confidence_level_that_was_used():
    for alpha, level in ((0.1, "90%"), (0.05, "95%")):
        assert f"one-sided {level} confidence bounds" in audit(scores(0.5 + 0.1 * SPREAD), X, Y, chance=0.5, alpha=alpha, check_groups=False).methods()


@pytest.mark.parametrize("gap", ["NaT", "<NA>"])
def test_a_missing_time_or_name_is_found_in_text(gap):
    with pytest.raises(ValueError, match="groups has missing values"):
        shuffle_labels(Y, 0, groups=np.array([gap, *map(str, range(59))]))


def test_one_time_zone_in_two_spellings_is_one_zone():
    times = [f"2024-01-{day:02}T09:30{'+05:30' if day % 2 else '+0530'}" for day in range(1, 29)]
    assert len(shuffle_labels(np.arange(28) // 5 % 2, 0, order=times)) == 28
