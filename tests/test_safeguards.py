"""Mistakes that would clear a leak or accuse a sound pipeline without a word: a wrong baseline, very few individuals, checks that did not run."""

import warnings

import numpy as np
import pytest

from deadsalmon import audit, find_groups, shuffle_labels, trusted_cv

rng = np.random.default_rng(0)
X, y = rng.normal(size=(120, 5)), np.repeat([0, 1], 60)
person, site = np.arange(120) // 3, np.arange(120) // 3 % 2
AROUND = np.linspace(-0.05, 0.05, 20)


def scores(*values):
    """A pipeline that gives these scores one after another, the first on the labels as given."""
    left = iter(values)
    return lambda X, y: next(left)


def said(result):
    return " ".join(result.reasons())


def ridge(**options):
    from sklearn.linear_model import Ridge

    return trusted_cv(Ridge(), scoring="r2", **options)


def never(X, y):
    raise AssertionError("the pipeline ran before the settings were checked")


# --- the baseline ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("options, advice", [
    (dict(groups=person), r"trusted_cv\(\.\.\., groups=groups\)"),
    (dict(groups=person, order=np.arange(120)), r"trusted_cv\(\.\.\., groups=groups\)"),
    (dict(order=np.arange(120)), "trains on the past only"),
])
def test_a_baseline_that_splits_single_rows_is_refused_when_rows_belong_together(options, advice):
    with pytest.raises(ValueError, match=advice):
        audit(never, X, y, chance=ridge(), **options)


def test_a_baseline_that_splits_an_individual_is_refused():
    with pytest.raises(ValueError, match="splits some of your `groups`"):
        audit(never, X, y, groups=person, chance=ridge(groups=np.arange(120) // 2))


def test_a_baseline_with_the_same_or_wider_groups_is_accepted():
    for wider in (person, person // 2):
        audit(scores(0.5, *AROUND), X, y, groups=person, chance=ridge(groups=wider))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit(scores(0.5, *AROUND), rng.normal(size=(120, 30)), y, groups="inferred", chance=ridge())  # it never clears anything


def test_a_baseline_of_single_rows_within_strata_is_pointed_out():
    result = audit(ridge(seed=2), X, np.tile([0, 1], 60), strata=person % 4, check_groups=False, chance=ridge())
    assert "Your baseline splits single rows" in said(result)
    result = audit(ridge(groups=person, seed=2), X, np.tile([0, 1], 60), strata=person % 4, check_groups=False, chance=ridge(groups=person))
    assert "splits single rows" not in said(result)


def test_a_cleared_pipeline_is_told_that_its_baseline_is_trusted():
    against = audit(scores(0.5, *(0.5 + AROUND)), X, y, check_groups=False, chance=lambda X, y: 0.5)
    alone = audit(scores(0.5, *(0.5 + AROUND)), X, y, check_groups=False, chance=0.5)
    assert against.verdict == alone.verdict == "no inflation found"
    assert "leak that both share" in said(against) and "leak that both share" not in said(alone)


def test_an_excess_over_a_baseline_names_the_other_cause():
    result = audit(scores(0.7, *(0.7 + AROUND)), X, y, check_groups=False, chance=lambda X, y: 0.5)
    assert result.verdict == "inflated" and "another way of averaging" in said(result) and "negative" not in said(result)


def test_errors_that_are_negative_in_the_baseline_only_are_pointed_out():
    result = audit(scores(3.0, *(3 + AROUND)), X, y, check_groups=False, chance=lambda X, y: -3.0)
    assert "negative numbers in both" in said(result)


@pytest.mark.parametrize("groups, folds, advice", [
    (person[:80], 5, "one value per row"), (np.where(person < 5, np.nan, person), 5, "missing values"), (np.arange(130), 5, "one value per row"),
    (person, 2.5, "whole number"), (person, 1, "whole number"),
])
def test_a_baseline_with_unusable_groups_or_folds_is_refused(groups, folds, advice):
    with pytest.raises(ValueError, match=advice):
        ridge(groups=groups, folds=folds)(X, y.astype(float))


@pytest.mark.parametrize("kind", ["array", "object", "Series", "category"])
def test_the_baseline_takes_outcomes_that_are_text(kind):
    pandas = pytest.importorskip("pandas")
    from sklearn.linear_model import LogisticRegression

    text = np.where(y == 1, "sick", "healthy")
    labels = {"array": text, "object": text.astype(object), "Series": pandas.Series(text), "category": pandas.Series(text, dtype="category")}[kind]
    baseline = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)
    assert baseline(X, labels) == pytest.approx(baseline(X, y))


# --- a chance level that nobody gave --------------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0.4, 0.5, 0.7])
def test_nothing_is_decided_when_the_chance_level_was_only_assumed(level):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assumed = audit(scores(level, *(level + AROUND)), X, y, check_groups=False)
        stated = audit(scores(level, *(level + AROUND)), X, y, check_groups=False, chance=0.5)
    assert assumed.verdict == "cannot tell" and "chance=0.5" in assumed.reasons()[0] and "trusted_cv" in assumed.reasons()[0]
    assert assumed.flagged == stated.flagged and "assumed" not in said(stated)
    assert assumed.design["chance"] == "assumed" and stated.design["chance"] == "number"


# --- very few individuals -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("individuals, settled", [(4, False), (5, False), (6, False), (8, True)])
def test_with_very_few_individuals_no_excess_over_a_baseline_is_called_a_leak(individuals, settled):
    who = np.arange(120) * individuals // 120
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        result = audit(scores(0.7, *(0.7 + AROUND)), X, who % 2, groups=who, chance=lambda X, y: 0.5)
    assert result.flagged and result.verdict == ("inflated" if settled else "cannot tell")
    assert ("only more individuals help" in said(result)) != settled
    assert any("ways to hand out" in str(note.message) for note in notes) != settled


def test_exactly_twenty_arrangements_are_enough_for_a_stated_chance_level():
    who = np.arange(120) // 20
    assert audit(scores(0.7, *(0.7 + AROUND)), X, who % 2, groups=who, chance=0.5).verdict == "inflated"


# --- checks that did not run ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("columns, individuals, order", [(5, 40, None), (30, 12, None), (30, 4, np.arange(120))])
def test_a_clean_result_says_when_the_individuals_could_not_be_compared(columns, individuals, order):
    who = np.arange(120) * individuals // 120
    labels = np.arange(120) % 2 if order is not None else who % 2
    result = audit(scores(0.5, *(0.5 + AROUND)), rng.normal(size=(120, columns)), labels, groups=who, order=order, chance=0.5)
    assert result.verdict == "no inflation found" and not result.design["groups_compared"]
    assert "could not be compared" in said(result) and "often missed" not in said(result)


def test_a_clean_result_says_when_the_individuals_were_compared():
    result = audit(scores(0.5, *(0.5 + AROUND)), rng.normal(size=(120, 30)), person % 2, groups=person, chance=0.5)
    assert result.design["groups_compared"] and "often missed" in said(result) and "could not be compared" not in said(result)


def test_a_comparison_that_was_turned_off_is_not_called_impossible():
    result = audit(scores(0.5, *(0.5 + AROUND)), rng.normal(size=(120, 30)), person % 2, groups=person, chance=0.5, check_groups=False)
    assert result.design["groups_compared"] is None
    assert "two names" in said(result) and "could not be compared" not in said(result) and "clear likeness" not in said(result)


def test_two_names_for_one_individual_are_given_as_the_names_themselves():
    who = np.repeat(np.arange(30), 4)
    alike = rng.normal(size=(30, 40))[who] + 0.1 * rng.normal(size=(120, 40))
    names = np.array([f"p{100 + 2 * a + b % 2}" for a, b in zip(who, np.arange(120), strict=True)])
    with pytest.warns(UserWarning, match=r"for example p\d\d\d and p\d\d\d"):
        audit(scores(0.5, *(0.5 + AROUND)), alike, who % 2, groups=names, chance=0.5)


# --- what the messages say ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [{}, dict(strata=np.arange(120) % 2), dict(order=np.arange(120))])
def test_a_cleared_pipeline_with_signal_is_told_about_features_that_give_the_outcome_away(options):
    def chance():  # with strata, a fixed level clears nothing
        return scores(*(0.5 + AROUND[::-1])) if "strata" in options else 0.5

    signal = audit(scores(0.9, *(0.5 + AROUND)), X, np.arange(120) // 2 % 2, check_groups=False, chance=chance(), **options)
    none = audit(scores(0.5, *(0.5 + AROUND)), X, np.arange(120) // 2 % 2, check_groups=False, chance=chance(), **options)
    assert "gives the outcome away" in said(signal) and "gives the outcome away" not in said(none)
    assert "gives the outcome away" in signal.methods()


def test_the_methods_text_gives_the_bounds_from_low_to_high():
    result = audit(scores(0.5, *(0.5 + AROUND)), X, y, check_groups=False, chance=0.5)
    assert result.lower_bound < result.upper_bound
    assert f"bounds {result.lower_bound:.3f} and {result.upper_bound:.3f}" in result.methods()


def test_scores_below_chance_within_sites_name_small_sites_as_the_cause():
    with pytest.warns(UserWarning, match="small strata"):
        audit(scores(0.4, *(0.3 + AROUND)), X, person // 2 % 2, groups=person, strata=site, chance=0.5)


def test_the_share_of_rows_in_strata_that_cannot_change_is_given():
    labels = np.where(np.arange(120) < 30, 0, np.arange(120) % 2)
    with pytest.warns(UserWarning, match="^25% of rows are in strata"):
        audit(scores(0.5, *(0.5 + AROUND)), X, labels, strata=np.arange(120) // 30, check_groups=False, chance=0.5)


def test_a_score_that_is_not_a_number_on_text_labels_suggests_numbers():
    with pytest.raises(ValueError, match="0 and 1"):
        audit(lambda X, y: float("nan"), X, np.where(y == 1, "sick", "healthy"), check_groups=False, chance=0.5)


def test_the_plot_draws_the_scores_chance_and_the_real_score():
    drawn = {}

    class Axes:
        def hist(self, values, **style):
            drawn["shuffled labels"] = values

        def axvline(self, at, **style):
            drawn[style["label"]] = at

        def set(self, **words):
            drawn.update(words)

        def legend(self, **style):
            pass

    result = audit(scores(0.8, *(0.7 + AROUND)), X, y, check_groups=False, chance=0.5)
    assert isinstance(result.plot(Axes()), Axes)
    assert drawn["chance"] == 0.5 and drawn["labels as given"] == 0.8 and drawn["title"] == "Inflated"
    assert np.array_equal(drawn["shuffled labels"], result.null_scores)


# --- scores, tables and times ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1, 1e6, 1e12])
def test_a_reordered_copy_of_the_pipeline_is_seen_as_the_same_in_any_unit(unit):
    parts = lambda X, y: unit * np.random.default_rng(int(y[:9].sum())).uniform(size=50)  # noqa: E731
    result = audit(lambda X, y: -sum(parts(X, y)), X, np.tile([0, 1], 60), check_groups=False, chance=lambda X, y: -sum(parts(X, y)[::-1]))
    assert result.same_as_baseline and result.verdict == "cannot tell"


class Table:
    """Has columns, as polars and pyarrow tables do, but is not a pandas table."""

    def __init__(self, values):
        self.values, self.shape, self.columns = values, values.shape, list(range(values.shape[1]))

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype)


def test_tables_that_are_not_from_pandas_are_searched_for_repeats_too():
    who = np.repeat(np.arange(30), 4)
    alike = rng.normal(size=(30, 40))[who] + 0.1 * rng.normal(size=(120, 40))
    assert find_groups(Table(alike)).suspicious
    assert audit(scores(0.5, *(0.5 + AROUND)), Table(alike), who % 2, groups=who, chance=0.5).verdict == "no inflation found"


def test_text_times_from_several_time_zones_are_refused():
    hours = [f"2024-01-02T{hour:02}:00" for hour in range(12)]
    shuffle_labels(np.tile([0, 1], 6), 0, order=[hour + "-08:00" for hour in hours])
    shuffle_labels(np.tile([0, 1], 6), 0, order=[hour + ("Z" if i % 2 else "+00:00") for i, hour in enumerate(hours)])
    with pytest.raises(ValueError, match="UTC"):
        shuffle_labels(np.tile([0, 1], 6), 0, order=[hour + ("-08:00" if i % 2 else "+00:00") for i, hour in enumerate(hours)])


def test_guesses_and_baselines_can_be_compared_without_an_error():
    found, baseline = find_groups(X), ridge(groups=person)
    assert found == found and found != find_groups(X) and len({found, baseline}) == 2
    assert baseline != ridge(groups=person)


# --- a third round of reviews -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("always, chance", [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)])
def test_a_score_that_never_changes_clears_nothing_whatever_it_is(always, chance):
    result = audit(lambda X, y: always, X, y, chance=chance, check_groups=False)
    assert result.verdict == "cannot tell" and "did not change" in said(result)


def test_a_total_leak_is_still_called_inflated():
    assert audit(lambda X, y: 1.0, X, y, chance=0.5, check_groups=False).verdict == "inflated"


def test_an_id_for_every_row_does_not_need_groups_in_the_baseline():
    baseline = trusted_cv(__import__("sklearn.linear_model").linear_model.LogisticRegression(), scoring="f1")
    result = audit(lambda X, y: baseline(X, y), X, y, groups=np.arange(120), chance=baseline, n_null=3)
    assert "splits single rows" not in said(result)


@pytest.mark.parametrize("gap", [np.nan, 7])
def test_groups_that_cannot_be_sorted_are_explained_with_a_baseline_too(gap):
    names = np.array([f"p{i}" for i in person], dtype=object)
    names[3] = gap
    with pytest.raises((TypeError, ValueError), match="`?groups`? (has|have|mix)"):
        audit(never, X, y, groups=names, chance=ridge(groups=names))


def test_a_score_that_is_clearly_better_than_most_shuffles_is_not_called_no_better():
    high = np.linspace(0.8, 0.9, 99)
    high[0] = 0.99
    result = audit(scores(0.95, *high), X, y, chance=0.5, check_groups=False, n_null=99)
    assert result.verdict == "inflated" and result.p_value == 0.02 and "about as well" not in said(result)
    assert "about as well" in said(audit(scores(0.85, *high), X, y, chance=0.5, check_groups=False, n_null=99))


def test_a_small_clear_excess_is_not_said_to_be_unclear():
    result = audit(scores(0.5, *(0.51 + AROUND / 10)), X, y, chance=0.5, check_groups=False, min_inflation=0.05)
    assert result.verdict == "slightly above chance" and "vary too much" not in said(result)


def test_the_number_of_individuals_that_can_swap_is_not_made_up():
    changes, patient = np.repeat([0, 0], 60), np.arange(120) // 2
    changes[[0, 2, 4]] = 1
    with pytest.warns(UserWarning, match="only 8 ways"):
        result = audit(scores(0.9, *(0.9 + AROUND / 10)), X, changes, strata=patient, chance=0.5, check_groups=False)
    assert "120 individuals" not in said(result) and "only more individuals help" in said(result)


def test_a_column_that_is_the_same_for_everyone_does_not_hide_who_looks_alike():
    draw = np.random.default_rng(1)
    who = np.repeat(np.arange(30), 4)
    truth = np.where(np.arange(30) >= 24, np.arange(30) - 18, np.arange(30))  # 24 to 29 are 6 to 11 again
    table = draw.normal(size=(30, 200))[truth][who] + 0.5 * draw.normal(size=(120, 200))
    table = np.column_stack([table, np.tile([1, 2, 3, 4], 30)])
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        audit(lambda X, y: 0.5, table, who % 2, groups=who, chance=0.5, n_null=2)
    texts = [str(note.message) for note in notes]
    first, second = next(text for text in texts if "for example" in text).split("for example ")[1].split(". Are")[0].split(" and ")
    assert int(second) - int(first) == 18 and not any("invalid value" in text for text in texts)


def test_too_many_individuals_to_compare_is_one_of_the_reasons():
    result = audit(scores(0.5, *(0.5 + AROUND)), np.zeros((12_002, 1)), np.arange(12_002) // 2 % 2, groups=np.arange(12_002) // 2, chance=0.5)
    assert "20 to 5,000 individuals" in said(result)


def test_outcomes_in_several_columns_that_never_change_within_a_series_cannot_move():
    series = np.arange(120) // 12
    with pytest.raises(ValueError, match="no label can move"):
        audit(never, X, np.eye(2)[series % 2], order=np.arange(120), groups=series, chance=0.5)


def test_a_baseline_that_splits_only_one_individual_is_refused():
    names = person.copy()
    names[0] = 1000
    with pytest.raises(ValueError, match="splits some of your `groups`"):
        audit(never, X, y, groups=person, chance=ridge(groups=names))


def test_very_few_individuals_get_no_advice_that_would_not_help():
    few = np.arange(50) // 10
    with pytest.warns(UserWarning, match="only 10 ways"):
        result = audit(scores(0.9, *(0.9 + AROUND)), np.zeros((50, 1)), few % 2, groups=few, chance=0.5)
    assert "folds" not in said(result) and result.verdict == "cannot tell"


def test_strata_are_not_mentioned_without_strata():
    result = audit(scores(0.5, *(0.5 + AROUND)), X, y, chance=lambda X, y: 0.5, check_groups=False)
    assert result.verdict == "no inflation found" and "strata are individuals" not in said(result)


def test_a_baseline_of_single_rows_is_pointed_out_with_an_id_for_every_row_too():
    result = audit(scores(0.5, *(0.5 + AROUND)), X, y, groups=np.arange(120), strata=np.arange(120) % 60, chance=ridge(), check_groups=False)
    assert result.design["chance"] == "trusted_cv of single rows"


def test_one_repeated_id_is_enough_to_refuse_a_baseline_of_single_rows():
    names = np.arange(120)
    names[1] = 0
    with pytest.raises(ValueError, match="splits single rows"):
        audit(never, X, y, groups=names, chance=ridge())


@pytest.mark.parametrize("real, named", [(0.83, True), (0.87, True), (0.895, False), (0.91, False), (0.7, False)])
def test_a_real_score_among_the_shuffled_ones_is_pointed_out(real, named):
    result = audit(scores(real, *np.linspace(0.8, 0.9, 20)), X, y, chance=0.5, check_groups=False)
    assert ("about as well as shuffled ones" in said(result)) == named


def test_three_shuffles_that_all_score_lower_are_not_as_good():
    assert "about as well" not in said(audit(scores(0.99, 0.8, 0.82, 0.85), X, y, chance=0.5, check_groups=False, n_null=3))


def test_the_second_outcome_can_move_when_the_first_cannot():
    series = np.arange(120) // 12
    two = np.column_stack([series % 2, np.arange(120) % 2])
    assert audit(lambda X, y: 0.5, X, two, order=np.arange(120), groups=series, chance=0.5, n_null=2).design["units"] == 10


def test_groups_of_the_baseline_need_one_value_per_row():
    with pytest.raises(ValueError, match="one value per row"):
        audit(never, X, y, groups=person, chance=ridge(groups=person[:50]))


@pytest.mark.parametrize("level", [0.1, 1e6])
def test_a_feature_with_the_same_average_for_everyone_is_ignored_when_ids_are_compared(level):
    """Averages of the same numbers can differ in their last digit, which says nothing about who is who."""
    table = rng.normal(size=(120, 30))
    table[:, 0] = level * (1 + np.arange(120) % 3)
    table[1::3, 0], table[2::3, 0] = level * 3, level * 2
    table[60:] = np.vstack([table[:60] + 0.01 * rng.normal(size=(60, 30))])
    with pytest.warns(UserWarning, match="look like another group"):
        audit(scores(0.5, *(0.5 + AROUND)), table, np.tile([0, 0, 0, 1, 1, 1], 20), groups=person, chance=0.5)
