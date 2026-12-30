"""What an outside critique turned up: answers that left out why they say little, and a setup that contradicts itself."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from deadsalmon import audit, trusted_cv
from deadsalmon.cli import main

GIVES_AWAY = "gives the outcome away"
FEW = "clean result says very little"


def fixed_scores(*null, real=0.5):
    """An analysis whose score is known in advance: `real` on the outcomes as given, and then `null`, one after another."""
    left = iter((real, *null))
    return lambda X, y: next(left)


def around(chance, n):
    return [chance + 0.01 * (-1) ** i for i in range(n)]


def said(result):
    return " ".join(result.reasons())


# A feature that gives the outcome away.

@pytest.mark.parametrize("n_null", [5, 10, 18, 20])
def test_the_blind_spot_is_named_with_any_number_of_shuffles(n_null):
    y = np.repeat([0, 1], 40)
    result = audit(fixed_scores(*around(0.5, n_null), real=0.98), np.zeros((80, 1)), y, chance=0.5, n_null=n_null, check_groups=False)
    assert result.verdict == "no inflation found" and GIVES_AWAY in said(result)


def test_the_blind_spot_is_named_when_the_audit_cannot_tell():
    y = np.repeat([0, 1], 40)
    result = audit(fixed_scores(*around(0.47, 20), real=0.98), np.zeros((80, 1)), y, chance=0.5, check_groups=False)
    assert result.verdict == "cannot tell" and GIVES_AWAY in said(result)


def test_the_blind_spot_is_not_named_when_the_real_labels_score_no_better():
    y = np.repeat([0, 1], 40)
    for n_null in (10, 20):
        result = audit(fixed_scores(*around(0.5, n_null), real=0.5), np.zeros((80, 1)), y, chance=0.5, n_null=n_null, check_groups=False)
        assert GIVES_AWAY not in said(result)


# Few individuals.

def test_a_clean_result_with_very_few_individuals_says_that_it_says_little():
    y, person = np.repeat([0, 1, 0, 1], 5), np.repeat(np.arange(4), 5)
    with pytest.warns(UserWarning, match="only 6 ways"):
        few = audit(fixed_scores(*around(0.5, 20)), np.zeros((20, 1)), y, groups=person, chance=0.5)
    assert few.verdict == "no inflation found" and FEW in few.reasons()[0]
    many = audit(fixed_scores(*around(0.5, 20)), np.zeros((40, 1)), np.repeat([0, 1], 20), chance=0.5, check_groups=False)
    assert FEW not in said(many)


# The folds of the baseline.

def table(rows=60):
    rng = np.random.default_rng(0)
    return rng.normal(size=(rows, 4)), rng.permutation(np.repeat([0, 1], rows // 2))


@pytest.mark.parametrize("model, options, expected", [
    (LogisticRegression(), {}, "The baseline has 5 folds that balance the classes."),
    (LogisticRegression(), {"folds": 7, "balanced": False}, "The baseline has 7 folds that do not balance the classes."),
    (LogisticRegression(), {"folds": 60, "pooled": True, "balanced": False}, "The baseline has 60 folds. It needs as many as your analysis:"),
    (Ridge(), {"folds": 4}, "The baseline has 4 folds."),
])
@pytest.mark.parametrize("level", ["at the baseline", "above it"])
def test_the_answer_says_which_folds_the_baseline_had(model, options, expected, level):
    X, y = table()
    score = "accuracy" if isinstance(model, LogisticRegression) else "neg_mean_squared_error"
    baseline = trusted_cv(model, scoring=score, seed=3, **options)
    offset = 0.2 if level == "above it" else 0.0
    noise = np.random.default_rng(1)
    result = audit(lambda X, y: baseline(X, y) + offset + 0.001 * noise.normal(), X, y, chance=baseline, n_null=12, check_groups=False)
    assert result.verdict == ("inflated" if offset else "no inflation found")
    assert expected in said(result) and "as many as your analysis" in said(result)


def test_the_folds_are_not_mentioned_if_the_analysis_is_a_trusted_cv_with_the_same_ones():
    X, y = table()
    result = audit(trusted_cv(LogisticRegression(), scoring="accuracy", seed=1), X, y, chance=trusted_cv(LogisticRegression(), scoring="accuracy"), check_groups=False)
    assert "The baseline has" not in said(result)
    result = audit(trusted_cv(LogisticRegression(), scoring="accuracy", seed=1, folds=3), X, y, chance=trusted_cv(LogisticRegression(), scoring="accuracy"), check_groups=False)
    assert "The baseline has 5 folds" in said(result)


# Rows that follow each other in time.

def test_neighbouring_rows_that_look_alike_can_be_a_time_series():
    rng = np.random.default_rng(0)
    steps = np.cumsum(rng.normal(size=(200, 6)), axis=0)
    y = rng.integers(2, size=200)
    result = audit(fixed_scores(*around(0.5, 20)), steps, y, chance=0.5, check_groups=False)
    assert result.design["sorted"] and "follow each other in time, pass `order`" in said(result)
    mixed = audit(fixed_scores(*around(0.5, 20)), steps[rng.permutation(200)], y, chance=0.5, check_groups=False)
    assert "pass `order`" not in said(mixed)


def test_an_excess_along_time_says_that_more_shuffles_do_not_settle_it():
    y = np.random.default_rng(0).integers(2, size=200)
    result = audit(fixed_scores(*around(0.6, 20)), np.zeros((200, 1)), y, order=np.arange(200), chance=lambda X, y: 0.5, check_groups=False)
    assert result.verdict == "inflated" and "more shuffles do not settle it" in said(result)


# Individuals that only the baseline knows.

def visits(people=40, each=3, seed=0):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), each)
    X = rng.normal(size=(people, 30))[person] + 0.1 * rng.normal(size=(people * each, 30))
    return X, rng.permutation(np.repeat([0, 1], people // 2))[person], person


def never(X, y):
    raise AssertionError("the analysis must not run")


def test_individuals_that_only_the_baseline_knows_are_refused_before_anything_runs():
    X, y, person = visits()
    baseline = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)
    with pytest.raises(ValueError, match="Pass the same `groups` to audit"):
        audit(never, X, y, chance=baseline, check_groups=False)
    with pytest.raises(ValueError, match="Pass the same `groups` to audit"):
        audit(never, X, y, chance=baseline, check_groups=False, strata=person % 2)


@pytest.mark.filterwarnings("ignore")
def test_sound_uses_of_groups_in_the_baseline_alone_are_not_refused():
    X, y, person = visits()
    quick = {"n_null": 2, "check_groups": False}
    baseline = lambda groups: trusted_cv(LogisticRegression(), scoring="accuracy", groups=groups)  # noqa: E731
    changing = np.random.default_rng(0).integers(2, size=len(y))
    analysis = fixed_scores(*around(0.5, 2) * 5)
    audit(analysis, X, changing, chance=baseline(person), strata=person, **quick)  # the outcome changes within a person
    audit(analysis, X, changing, chance=baseline(person % 8), **quick)             # whole sites held out
    audit(analysis, X, y, chance=baseline(np.arange(len(y))), **quick)             # every row is somebody else
    pairs = np.r_[np.arange(100), np.arange(20)]                                   # few relatives, who happen to share an outcome
    audit(fixed_scores(*around(0.5, 2)), np.zeros((120, 1)), np.r_[np.repeat([0, 1], 50), np.zeros(20, int)], chance=baseline(pairs), **quick)


@pytest.mark.filterwarnings("ignore")
def test_individuals_that_only_the_baseline_knows_still_get_an_answer_if_nothing_was_ruled_out():
    X, y, person = visits()
    result = audit(fixed_scores(*around(0.5, 20)), X, y, chance=trusted_cv(LogisticRegression(), scoring="accuracy", groups=person))
    assert result.verdict == "cannot tell"


# Text in the table.

@pytest.mark.filterwarnings("ignore")
def test_a_score_of_nan_can_come_from_text():
    X, y = table()
    X = pd.DataFrame(X).astype(object)
    X.iloc[3, 1] = "<0.5"
    with pytest.raises(ValueError, match="Missing values or text in X"):
        audit(lambda X, y: cross_val_score(LogisticRegression(), X, y, cv=StratifiedKFold(5)).mean(), X, y, chance=0.5, check_groups=False)


# A stricter limit, and going on with more shuffles.

SCRIPT = """
import json, sys
import pandas as pd
table = pd.read_csv(sys.argv[1])
json.dump({"auc": 0.5 + 0.06 + 0.4 * abs(table.outcome.head(20).mean() - 0.5)}, open(sys.argv[2], "w"))
"""


def test_the_command_line_takes_a_stricter_limit(tmp_path, capsys):
    pd.DataFrame({"a": range(60), "outcome": [0, 1] * 30}).to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "analysis.py").write_text(SCRIPT)
    command = ["replay", str(tmp_path / "analysis.py"), str(tmp_path / "data.csv"), "--no-repeats", "--no-sandbox", "--n-null", "5", "--json"]
    limits = {}
    for alpha in ("0.05", "0.001"):
        assert main([*command, "--alpha", alpha]) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed["design"]["alpha"] == float(alpha)
        limits[alpha] = printed["lower_bound"]
    assert limits["0.001"] < limits["0.05"]
    for wrong in ("0", "1", "nan"):
        assert main([*command, "--alpha", wrong]) == 2
        assert "--alpha must be between 0.000001 and 0.5" in capsys.readouterr().err


def test_a_checkpoint_goes_on_with_more_shuffles(tmp_path):
    X, y = table()
    calls = []

    def analysis(X, y):
        calls.append(1)
        return cross_val_score(LogisticRegression(), X, y, cv=KFold(5), scoring="accuracy").mean()

    options = {"chance": 0.5, "check_groups": False, "checkpoint": tmp_path / "kept.jsonl"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = audit(analysis, X, y, n_null=20, **options)
        assert len(calls) == 21
        more = audit(analysis, X, y, n_null=50, **options)
        assert len(calls) == 21 + 30
        whole = audit(analysis, X, y, n_null=50, chance=0.5, check_groups=False)
    assert more.null_scores[:20].tolist() == first.null_scores.tolist() and more.null_scores.tolist() == whole.null_scores.tolist()


# What reviewers of these changes found.

def test_batches_drawn_across_people_do_not_switch_the_refusal_off():
    X, y, person = visits()
    batches = np.random.default_rng(2).permutation(len(y)) // 3  # as many as there are people
    with pytest.raises(ValueError, match="leave `strata` out"):
        audit(never, X, y, chance=trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person), strata=batches, check_groups=False)


@pytest.mark.parametrize("options", [dict(balanced=np.bool_(False)), dict(pooled=np.bool_(True)), dict(folds=np.int64(4))])
def test_a_result_can_be_saved_whatever_kind_of_number_the_baseline_was_given(options):
    y = np.repeat([0, 1], 40)
    result = audit(fixed_scores(*around(0.5, 5)), np.random.default_rng(0).normal(size=(80, 3)), y, n_null=5, check_groups=False,
                   chance=trusted_cv(LogisticRegression(), scoring="accuracy", **options))
    assert json.loads(json.dumps(result.to_dict()))["design"]["baseline"]["folds"] in (4, 5)


@pytest.mark.parametrize("person", [None, np.arange(40) // 2])
def test_folds_of_one_individual_are_not_said_to_balance_the_classes(person):
    y = np.random.default_rng(1).permutation(np.repeat([0, 1], 10))[np.arange(40) // 2]
    level = trusted_cv(LogisticRegression(), scoring="accuracy", groups=person, folds=40 if person is None else 20)
    result = audit(fixed_scores(*[-1.0] * 5), np.random.default_rng(0).normal(size=(40, 3)), y, n_null=5, groups=person, chance=level, check_groups=False)
    assert result.design["baseline"]["balanced"] is None
    assert "folds. It needs as many as your analysis:" in said(result) and "balance" not in said(result).split("The baseline has")[1][:200]


def test_a_baseline_that_scores_all_folds_together_says_so():
    y = np.repeat([0, 1], 40)
    for pooled in (True, False):
        result = audit(fixed_scores(*[0.9] * 5), np.random.default_rng(0).normal(size=(80, 3)), y, n_null=5, check_groups=False,
                       chance=trusted_cv(LogisticRegression(), scoring="roc_auc", pooled=pooled))
        assert result.verdict == "inflated" and ("leave out pooled=True" in said(result)) is pooled


@pytest.mark.parametrize("alpha, level", [(0.05, "95%"), (0.025, "97.5%"), (0.01, "99%"), (0.005, "99.5%"), (0.001, "99.9%")])
def test_a_stricter_limit_is_not_rounded_to_certainty(alpha, level):
    result = audit(fixed_scores(*around(0.5, 20)), np.zeros((80, 1)), np.repeat([0, 1], 40), chance=0.5, alpha=alpha, check_groups=False)
    assert f"one-sided {level} limit" in said(result)


@pytest.mark.parametrize("alpha", [0.6, 0.9, 1e-17, 0, 1, float("nan")])
def test_a_limit_that_makes_no_sense_is_refused(alpha, tmp_path, capsys):
    with pytest.raises(ValueError, match="alpha must be"):
        audit(never, np.zeros((80, 1)), np.repeat([0, 1], 40), chance=0.5, alpha=alpha, check_groups=False)
    (tmp_path / "a.py").write_text("raise SystemExit(1)")
    (tmp_path / "b.csv").write_text("outcome\n0\n1\n")
    assert main(["replay", str(tmp_path / "a.py"), str(tmp_path / "b.csv"), "--no-repeats", "--alpha", str(alpha)]) == 2
    assert "--alpha must be" in capsys.readouterr().err


def test_more_shuffles_are_not_advised_where_only_more_individuals_help():
    person = np.repeat(np.arange(4), 10)
    wide = [0.5 + 0.2 * (-1) ** i for i in range(20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = audit(fixed_scores(*wide), np.random.default_rng(0).normal(size=(40, 3)), person % 2, groups=person, chance=lambda X, y: 0.5)
    assert result.verdict == "no inflation found" and FEW in said(result) and "More shuffles" not in said(result)


def test_with_few_shuffles_a_better_real_score_can_be_luck():
    y = np.repeat([0, 1], 40)
    few, enough = (audit(fixed_scores(*around(0.5, n), real=0.98), np.zeros((80, 1)), y, chance=0.5, n_null=n, check_groups=False) for n in (5, 20))
    assert "by luck in about 1 of 6 cases" in said(few) and GIVES_AWAY in said(few)
    assert "by luck in about 1 of" not in said(enough) and GIVES_AWAY in said(enough)


def test_a_clean_answer_along_time_says_that_it_trusts_in_one_series():
    y = np.random.default_rng(0).integers(2, size=200)
    result = audit(fixed_scores(*around(0.5, 20)), np.zeros((200, 1)), y, order=np.arange(200), chance=lambda X, y: 0.5, check_groups=False)
    assert result.verdict == "no inflation found" and "trusts that all rows are one series" in said(result)


@pytest.mark.parametrize("spread, clear", [(0.05, False), (0.005, True)])
def test_more_shuffles_are_not_said_to_settle_low_scores_of_very_few_individuals(spread, clear):
    person = np.repeat(np.arange(4), 10)
    low = [0.48 + spread * (-1) ** i for i in range(20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = audit(fixed_scores(*low), np.random.default_rng(0).normal(size=(40, 3)), person % 2, groups=person, chance=lambda X, y: 0.5)
    assert result.verdict == "cannot tell" and result.below_chance is clear
    assert "settle that" not in said(result) and "new folds on every call" in said(result)


def test_an_ignored_excess_with_very_few_individuals_says_that_it_says_little():
    person = np.repeat(np.arange(4), 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = audit(fixed_scores(*around(0.52, 20)), np.random.default_rng(0).normal(size=(40, 3)), person % 2, groups=person, chance=lambda X, y: 0.5, min_inflation=0.05)
    assert result.verdict == "slightly above chance" and "the limit on it, say very little then" in said(result)
