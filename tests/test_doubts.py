"""What must keep a result from sounding surer than it is. An outside review found each of these cases."""

import json
import tracemalloc
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, cross_val_score

from deadsalmon import AuditResult, audit, check_future, find_groups, shuffle_labels, trusted_cv
from deadsalmon.agents import ReplayError, replay_audit
from deadsalmon.cli import _looks_like_error, main
from deadsalmon.groups import neighbours_alike

SPREAD = np.linspace(-1, 1, 20) / np.linspace(-1, 1, 20).std(ddof=1)  # 20 numbers with mean 0 and standard deviation 1
X, Y = np.zeros((60, 1)), np.repeat([0, 1], 30)


def said(null, real=0.5, table=X, y=Y, **options):
    """What `audit` says about a pipeline that scores `real`, and then these numbers on shuffled labels."""
    left = iter([real, *null])
    return audit(lambda X, y: next(left), table, y, **{"check_groups": False, "chance": 0.5, "n_null": len(null)} | options)


# --- scores below chance --------------------------------------------------------------------------------------------


def test_scores_below_chance_clear_nothing():
    result = said(0.47 + 0.05 * SPREAD)  # its upper bound is 0.489
    assert not result.below_chance and result.upper_bound < 0.5
    text = str(result)
    assert result.verdict == "cannot tell" and "0.030 below chance, which can hide a leak of about that size" in text and "n_null" in text


def test_scores_that_reach_chance_can_still_be_cleared():
    assert said(0.49 + 0.05 * SPREAD).verdict == "no inflation found"


def test_strata_do_not_hide_that_scores_are_below_chance():
    with pytest.warns(UserWarning, match="clearly below chance"):
        result = said(0.4 + 0.01 * SPREAD, strata=np.tile([0, 1], 30))
    assert "clearly below chance" in str(result)


# --- leaving out one individual at a time ---------------------------------------------------------------------------


def one_out(seed, leak):
    rng = np.random.default_rng(seed)
    person, table, y = np.repeat(np.arange(12), 10), rng.normal(size=(120, 200)), rng.permutation(np.tile([0, 1], 60))

    def analysis(X, y):
        if leak:
            X = X[:, np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:10]]
        return cross_val_score(LogisticRegression(), X, y, groups=person, cv=LeaveOneGroupOut(), scoring="accuracy").mean()

    return audit(analysis, table, y, strata=person, check_groups=False, chance=trusted_cv(LogisticRegression(), scoring="accuracy", groups=person, folds=12))


def test_leaving_out_one_person_at_a_time_can_be_cleared_and_still_caught():
    sound = one_out(0, leak=False)
    assert sound.verdict == "no inflation found" and "a leak that both share stays hidden" in str(sound) and "seed" not in str(sound)
    assert one_out(0, leak=True).verdict == "inflated"


def test_the_same_folds_by_accident_still_clear_nothing():
    same = trusted_cv(LinearRegression(), scoring="r2")
    result = audit(lambda X, y: same(X, y), np.random.default_rng(0).normal(size=(60, 3)), np.arange(60) * 0.7, check_groups=False, chance=same)
    assert result.verdict == "cannot tell" and "seed=1" in str(result) and "as many folds as there are individuals" in str(result)


# --- a wrong chance level -------------------------------------------------------------------------------------------


def test_accuracy_against_one_half_is_told_the_share_of_the_commonest_outcome_first():
    rare = np.arange(60) % 10 == 0
    result = said(0.88 + 0.01 * SPREAD, y=rare, real=0.9)
    assert result.reasons()[0].startswith("Is `chance` right? The commonest outcome makes up 90% of the rows, so a score of 0.500 is too low if it is accuracy")


@pytest.mark.parametrize("null, y", [(0.95, np.arange(60) % 10 == 0), (0.6, Y)])
def test_the_share_is_not_named_when_it_cannot_explain_the_excess(null, y):
    assert "commonest" not in str(said(null + 0.01 * SPREAD, y=y, real=0.97))


def test_folds_that_never_change_are_named_as_a_cause():
    for options in ({}, {"chance": lambda X, y: 0.5}):
        assert "cv=5" in str(said(0.6 + 0.01 * SPREAD, **options)) and "sorted by site" in str(said(0.6 + 0.01 * SPREAD, **options))


def test_an_error_returned_as_a_positive_number_is_refused_and_not_called_inflated():
    table, y = np.random.default_rng(0).normal(size=(60, 3)), np.random.default_rng(1).normal(size=60)
    baseline = trusted_cv(LinearRegression(), scoring="neg_mean_absolute_error")
    with pytest.raises(ValueError, match=r"neg_mean_absolute_error.*negative.*returned 0\.8"):
        said([0.8] * 20, real=0.8, table=table, y=y, chance=baseline)
    assert said(-0.8 + 0.1 * SPREAD, real=-0.8, table=table, y=y, chance=baseline).verdict != "inflated"
    ratio = trusted_cv(DummyRegressor(), scoring=lambda model, X, y: 1.0)  # a scorer of your own has no name to go by
    assert said([0.8] * 20, real=0.8, table=table, y=y, chance=ratio).verdict != "inflated"


def test_opposite_signs_are_the_first_thing_said():
    result = said(0.8 + 0.1 * SPREAD, real=0.8, chance=lambda X, y: -0.8)
    assert "return them as negative numbers" in result.reasons()[0]


# --- tables sorted by site -------------------------------------------------------------------------------------------


def sites(rows_each=20, spread=1.0, features=20):
    rng = np.random.default_rng(0)
    return spread * rng.normal(size=(5, features))[np.repeat(np.arange(5), rows_each)] + rng.normal(size=(5 * rows_each, features))


@pytest.mark.parametrize("table, groups, noticed", [
    (sites(), None, True), (np.random.default_rng(1).permutation(sites()), None, False), (sites(spread=0), None, False),
    (sites().tolist(), None, True), (sites(rows_each=2000), None, True),
    (np.repeat(sites(), 3, axis=0), np.repeat(np.arange(100), 3), True),
    (np.repeat(sites(spread=0), 3, axis=0), np.repeat(np.arange(100), 3), False),  # rows of one person always look alike, and that says nothing
    (sites()[:15], None, None), ([{"a": 1}] * 40, None, None),
], ids=["sorted", "mixed", "no sites", "a list", "many rows", "sorted people", "people", "too small", "no numbers"])
def test_a_table_sorted_by_site_is_noticed(table, groups, noticed):
    n = len(table)
    y = np.arange(n) % 2 if groups is None else groups % 2
    result = said(0.5 + 0.01 * SPREAD, table=table, y=y, groups=groups)
    assert result.design["sorted"] is noticed
    assert ("Neighbouring rows look alike" in str(result)) == bool(noticed) and result.verdict == "no inflation found"


def test_the_order_of_a_time_series_is_no_news():
    result = said(0.5 + 0.01 * SPREAD, table=sites(), y=np.arange(100) // 7 % 2, order=np.arange(100))
    assert result.design["sorted"] is None


def test_rows_in_random_order_are_never_called_sorted():
    results = [said(0.5 + 0.05 * SPREAD, table=np.random.default_rng(seed).normal(size=(60, 5))) for seed in range(200)]
    assert not any(result.design["sorted"] for result in results)


# --- small excesses and texts for a paper ---------------------------------------------------------------------------


def test_a_small_excess_says_how_large_it_can_be_and_that_signal_can_cause_it():
    result = said(0.52 + 0.01 * SPREAD, order=np.arange(60), min_inflation=0.05, y=np.arange(60) // 7 % 2)
    assert result.verdict == "slightly above chance"
    assert "at most about +0.024" in str(result) and "Real signal can cause it too" in str(result)
    assert "Real signal" not in str(said(0.52 + 0.01 * SPREAD, min_inflation=0.05))


def test_the_sentence_for_a_paper_does_not_state_an_assumed_level_as_a_fact():
    text = said(0.5 + 0.01 * SPREAD, chance=None).methods()
    assert "assumed" in text and "a fixed value" not in text and "print(result)" in text
    assert "print(result)" not in said(0.5 + 0.01 * SPREAD).methods()


# --- inputs ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("y, reason", [(None, "y must hold one value per row"), (3, "y must hold one value per row"), ([], "y must hold one value per row")])
def test_an_outcome_without_rows_is_refused(y, reason):
    with pytest.raises(ValueError, match=reason):
        audit(lambda X, y: 0.5, X, y, chance=0.5)
    with pytest.raises(ValueError, match=reason):
        shuffle_labels(y, 0)


def test_a_missing_label_is_not_blamed_on_groups():
    with pytest.raises(ValueError, match="1 rows have no label"):
        shuffle_labels([1.0, np.nan], 0)


def test_features_and_outcome_in_the_wrong_order_are_noticed():
    with pytest.raises(ValueError, match="Are X and y swapped"):
        audit(lambda X, y: 0.5, Y, np.zeros((60, 5)), chance=0.5, check_groups=False)


def test_a_column_name_as_groups_says_what_to_pass():
    with pytest.raises(ValueError, match=r"table\['pid'\]"):
        audit(lambda X, y: 0.5, X, Y, groups="pid", chance=0.5)


def test_missing_values_are_named_when_the_first_score_is_not_a_number():
    with pytest.raises(ValueError, match="Missing values or text in X can cause this"):
        said([0.5] * 20, real=np.nan)


def test_a_list_of_two_tables_is_not_taken_for_two_rows():
    halves = [[[0.0]] * 50, [[1.0]] * 50]
    assert said([0.5] * 20, table=halves, y=np.arange(100) % 2).design["rows"] == 100


def test_a_method_cannot_be_its_own_baseline():
    class Analysis:
        def score(self, X, y):
            return 0.5

    mine = Analysis()
    with pytest.raises(ValueError, match="chance is the pipeline itself.*seed"):
        audit(mine.score, X, Y, chance=mine.score, check_groups=False)


def test_outcomes_with_several_columns_move_as_whole_rows():
    y = np.random.default_rng(0).normal(size=(60, 2))
    seen = []
    audit(lambda X, y: seen.append(y) or float(y[0, 0]), X, y, chance=0.0, check_groups=False)
    assert all({tuple(row) for row in moved} == {tuple(row) for row in y} for moved in seen) and not np.array_equal(seen[1], y)


# --- the command line -----------------------------------------------------------------------------------------------


SCRIPT = """
import json, sys
import pandas as pd
table = pd.read_csv(sys.argv[1])
json.dump({"cross_entropy": 0.4 + 0.1 * float(table.outcome[:10].mean())}, open(sys.argv[2], "w"))
"""


def test_an_error_without_lower_is_better_is_noticed_whatever_the_verdict(tmp_path, capsys):
    (tmp_path / "script.py").write_text(SCRIPT)
    (tmp_path / "data.csv").write_text("a,outcome\n" + "".join(f"{row},{row % 2}\n" for row in range(60)))
    options = [str(tmp_path / "script.py"), str(tmp_path / "data.csv"), "--score", "cross_entropy", "--chance", "0.69", "--no-repeats", "--n-null", "5", "--no-sandbox"]
    assert main(["replay", *options]) == 0
    assert "If cross_entropy is an error, add --lower-is-better." in capsys.readouterr().out
    main(["replay", *options, "--json"])
    saved = json.loads(capsys.readouterr().out)
    assert "If cross_entropy is an error, add --lower-is-better." in saved["reasons"] and saved["verdict"] == "cannot tell"
    assert "flagged" not in saved and saved["above_chance"] is False
    main(["replay", *options, "--json", "--lower-is-better"])
    assert not any("--lower-is-better" in reason for reason in json.loads(capsys.readouterr().out)["reasons"])


def test_the_result_of_the_margin_is_unchanged():
    null = np.array([0.53, 0.55])
    assert AuditResult(0.7, null, 0.5, 0.51, min_inflation=0.05).verdict == "slightly above chance"


# --- forecasts, folds and scripts -----------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.3])
def test_the_bound_of_a_forecast_check_has_the_confidence_that_was_asked_for(alpha):
    rng = np.random.default_rng(0)
    noise = lambda X, y: rng.normal(size=100)  # noqa: E731
    found = check_future(noise, np.zeros((100, 1)), rng.normal(size=100), order=np.arange(100), alpha=alpha)
    error = found.correlations.std(ddof=1) / np.sqrt(20)
    assert found.moved is None and found.lower_bound == pytest.approx(found.correlations.mean() - stats.t.ppf(1 - alpha, 19) * error)


@pytest.mark.parametrize("leaks, seen", [(4, True), (5, False)])
def test_the_five_series_with_the_most_predictions_are_looked_at_and_no_other(leaks, seen):
    series, y = np.repeat(np.arange(7), 20), np.random.default_rng(0).normal(size=140)

    def forecast(X, y):  # one series uses its own last outcome
        return np.where(series == leaks, y[series == leaks][-1], 0.5)

    assert bool(check_future(forecast, np.zeros((140, 1)), y, order=np.tile(np.arange(20), 7), groups=series).moved) is seen


def test_folds_for_a_number_to_predict_are_not_balanced_by_its_values():
    y = np.repeat([0.0, 1.0], [95, 5])  # with balance, each fold would get one of the five high rows
    folds = [trusted_cv(LinearRegression(), scoring="r2", seed=seed)._folds(y, False) for seed in range(20)]
    assert any(len(set(fold[95:])) < 5 for fold in folds)
    balanced = [trusted_cv(LogisticRegression(), scoring="roc_auc", seed=seed)._folds(y, True) for seed in range(20)]
    assert all(len(set(fold[95:])) == 5 for fold in balanced)


def test_trusted_cv_balances_only_the_folds_of_a_classifier():
    asked = []

    class Watched(type(trusted_cv(LinearRegression(), scoring="r2"))):
        def _folds(self, y, balance):
            asked.append(balance)
            return super()._folds(y, balance)

    for model, score in ((LinearRegression(), "r2"), (LogisticRegression(), "roc_auc")):
        Watched(model, score, None, 5, 0)(np.random.default_rng(0).normal(size=(60, 2)), Y)
    assert asked == [False, True]


def script(tmp_path, body):
    (tmp_path / "script.py").write_text("import json, os, sys\n" + body)
    return tmp_path / "script.py"


TABLE = pd.DataFrame({"a": X[:, 0], "outcome": Y})


def test_a_function_as_chance_is_turned_around_too_when_lower_is_better(tmp_path):
    three = script(tmp_path, "json.dump({'mae': 3.0}, open(sys.argv[2], 'w'))")
    result = replay_audit(three, TABLE, score="mae", lower_is_better=True, chance=lambda X, y: 5.0, n_null=2, sandbox=False, check_groups=False)
    assert result.real_score == -3 and result.chance == -5 and result.inflation == 2


def test_a_result_nested_too_deeply_to_read_is_an_error_of_the_script(tmp_path):
    deep = script(tmp_path, "open(sys.argv[2], 'w').write('[' * 200_000)")
    with pytest.raises(ReplayError, match="output.json is not valid JSON"):
        replay_audit(deep, TABLE, n_null=2, sandbox=False, check_groups=False)


def test_a_script_does_not_get_the_tokens_of_this_process(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "secret")
    curious = script(tmp_path, "json.dump({'auc': float('MY_TOKEN' in os.environ)}, open(sys.argv[2], 'w'))")
    assert replay_audit(curious, TABLE, n_null=2, sandbox=False, check_groups=False).real_score == 0


def test_the_guess_of_groups_does_not_depend_on_the_order_of_rows_or_columns():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(20), 3)
    table = rng.normal(size=(20, 200))[person] + rng.normal(size=(60, 200))
    rows, columns = rng.permutation(60), rng.permutation(200)
    first, second = find_groups(table), find_groups(table[rows][:, columns])
    together = lambda groups: groups[:, None] == groups[None, :]  # noqa: E731
    assert first.suspicious and first.linked == second.linked
    assert np.array_equal(together(first.groups)[np.ix_(rows, rows)], together(second.groups))


# --- found by the review of these very changes ----------------------------------------------------------------------


def visits():
    """20 people with 3 visits of 2 rows, who differ in how often they have the outcome. The features only say who it is."""
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(20), 6)
    y = np.repeat((rng.random(60) < np.where(np.arange(20) % 2, 0.9, 0.1)[person[::2]]).astype(int), 2)
    return 3 * rng.normal(size=(20, 10))[person] + rng.normal(size=(120, 10)), y, person, np.repeat(np.arange(60), 2)


@pytest.mark.parametrize("part", ["row", "visit"])
def test_leaving_out_a_part_of_a_person_is_not_cleared_by_a_baseline_that_does_the_same(part):
    table, y, person, visit = visits()
    model, split = LogisticRegression(), LeaveOneOut() if part == "row" else LeaveOneGroupOut()
    trusted = trusted_cv(model, scoring="accuracy", groups=None if part == "row" else visit, folds=120 if part == "row" else 60)
    result = audit(lambda X, y: cross_val_score(model, X, y, groups=visit, cv=split, scoring="accuracy").mean(), table, y,
                   groups=None if part == "row" else visit, strata=person, check_groups=False, chance=trusted, n_null=5)
    assert result.verdict == "cannot tell" and result.same_as_baseline


def test_the_look_at_neighbouring_rows_needs_little_memory_for_a_wide_table():
    wide = np.random.default_rng(0).normal(size=(60, 20_000))  # 10 MB
    tracemalloc.start()
    neighbours_alike(wide)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 200e6


def test_a_table_that_cannot_be_compared_does_not_lose_the_audit():
    class Odd:
        shape = (60, 1)

        def __getitem__(self, rows):
            raise NotImplementedError

    for table in (Odd(), sparse.bsr_matrix(np.ones((60, 4)))):
        result = said(0.5 + 0.05 * SPREAD, table=table)
        assert result.verdict == "no inflation found" and result.design["sorted"] is None


@pytest.mark.parametrize("kind", [np.array, pd.Series, list])
def test_a_column_of_texts_can_have_several_outcomes(kind):
    texts, several = kind(["some text", "another"] * 30), np.random.default_rng(0).integers(2, size=(60, 3))
    assert said(0.5 + 0.05 * SPREAD, table=texts, y=several).verdict == "no inflation found"


def test_a_column_of_numbers_with_several_outcomes_is_still_asked_about():
    with pytest.raises(ValueError, match="swapped"):
        said([0.5] * 3, table=np.zeros(60), y=np.zeros((60, 3)))


@pytest.mark.parametrize("columns", [1, 2])
def test_groups_can_be_guessed_with_several_outcomes(columns):
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(20), 3)
    table = rng.normal(size=(20, 200))[person] + rng.normal(size=(60, 200))
    y = np.stack([person % 2, person % 3], axis=1)[:, :columns]
    result = said(0.5 + 0.05 * SPREAD, table=table, y=y if columns > 1 else y[:, 0], groups="inferred")
    assert result.inferred_groups and result.design["units"] < 40  # and not 60 single rows


def test_guessed_groups_that_are_the_outcomes_are_noticed_with_several_outcomes_too():
    rng = np.random.default_rng(0)
    kind = np.arange(60) % 6  # six kinds of rows, and the outcomes are the same within each
    table, several = rng.normal(size=(6, 200))[kind] + rng.normal(size=(60, 200)), np.stack([kind % 2, kind % 2 == 0], axis=1)
    with pytest.warns(UserWarning, match="still resemble the real ones"):
        assert said(0.9 + 0.01 * SPREAD, table=table, y=several, groups="inferred").may_show_signal


def test_rows_of_nested_lists_are_left_to_the_pipeline():
    assert said(0.5 + 0.05 * SPREAD, table=[[[[1], [2, 3]], 50.0] for _ in range(60)]).verdict == "no inflation found"


def test_two_analyses_that_hold_tables_are_not_compared_by_their_contents():
    @dataclass
    class Analysis:
        weights: np.ndarray

        def __call__(self, X, y):
            return float(self.weights @ y[:2])

    assert audit(Analysis(np.ones(2)), X, Y, chance=Analysis(np.zeros(2)), check_groups=False).inflation > 0


@pytest.mark.parametrize("name, error", [("wer", True), ("test_wer", True), ("power", False), ("answer", False), ("auc_lower", False)])
def test_names_that_only_end_like_an_error_are_not_taken_for_one(name, error):
    assert _looks_like_error(name) is error
