"""Following the printed advice must not get a sound analysis accused. Each test runs a design as the guide and the messages say."""

import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

import deadsalmon
from deadsalmon import audit, check_future, trusted_cv
from deadsalmon.cli import _as_options, _looks_like_error, main

AROUND = np.linspace(-0.05, 0.05, 20)


def verdicts(design, tables=8):
    return [design(np.random.default_rng(table)).verdict for table in range(tables)]


def said(score, *null, **options):
    """What `audit` says about a pipeline with these scores: first the real one, then those on shuffled labels."""
    scores = iter([score, *null])
    options = {"check_groups": False, "chance": 0.5, "n_null": len(null)} | options
    return audit(lambda X, y: next(scores), np.zeros((120, 2)), np.arange(120) % 2, **options)


def sites(rng, folds_by_site):
    """Sites differ in how often they have cases and in their scanner, and nothing leaks."""
    site = np.repeat(np.arange(4), 50)
    y = (rng.random(200) < np.array([0.2, 0.4, 0.6, 0.8])[site]).astype(int)
    X = rng.normal(size=(4, 30))[site] + rng.normal(size=(200, 30))
    analysis = trusted_cv(LogisticRegression(), scoring="roc_auc", seed=1)
    baseline = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=site if folds_by_site else None, folds=4 if folds_by_site else 5)
    return audit(analysis, X, y, strata=site, check_groups=False, chance=baseline)


def test_a_baseline_that_splits_sites_as_the_analysis_does_clears_a_sound_analysis():
    assert verdicts(lambda rng: sites(rng, folds_by_site=False)).count("inflated") <= 1
    assert verdicts(lambda rng: sites(rng, folds_by_site=True)).count("inflated") == 8  # why nobody may be told to hold out whole sites


def machines(rng, leak):
    """Twelve machines, each with its own level. The forecast knows only the past, or with a leak also the days around a test day."""
    machine, day = np.repeat(np.arange(12), 80), np.tile(np.arange(80), 12)
    level = 2 * rng.normal(size=12)
    X = np.column_stack([np.eye(12)[machine], rng.normal(size=(960, 3))])
    y = level[machine] + rng.normal(size=960)

    def past(X, y):
        errors = []
        for cut in rng.integers(30, 65, size=3):  # new cuts on every call
            train, test = day < cut - 10, (day >= cut) & (day < cut + 15)
            errors.append(np.abs(Ridge().fit(X[train], y[train]).predict(X[test]) - y[test]).mean())
        return -np.mean(errors)

    def peeks(X, y):  # the average of each machine's day, seen before the split
        return past(np.column_stack([X, y + rng.normal(size=960)]), y)

    return audit(peeks if leak else past, X, y, groups=machine, order=day, chance=lambda X, y: past(X, y))


def test_several_series_need_a_baseline_that_also_trains_on_each_ones_past():
    assert verdicts(lambda rng: machines(rng, leak=False)).count("inflated") <= 2  # 7 of 200 other tables
    assert verdicts(lambda rng: machines(rng, leak=True), 3) == ["inflated"] * 3


@pytest.mark.parametrize("design, advice, never", [
    (dict(strata=np.arange(120) // 60), "splits the sites or batches as your analysis does", "holds out whole strata"),
    (dict(strata=np.arange(120) // 60), "if the strata are individuals, holds them out whole, once your analysis does too", ""),
    (dict(groups=np.arange(120) // 12, order=np.arange(120)), "unless yours holds out whole series: then hold those out too, and train on the past only if yours does", ""),
    (dict(order=np.arange(120)), "trains on the past only", "whole series"),
])
def test_the_printed_advice_names_a_baseline_of_the_same_design(design, advice, never):
    y = (np.arange(120) % np.where(np.arange(120) < 60, 2, 3) == 0).astype(int)  # the strata differ in how often they have the outcome
    scores = iter(np.r_[0.8, 0.8 + AROUND])
    text = " ".join(audit(lambda X, y: next(scores), np.zeros((120, 2)), y, chance=0.5, check_groups=False, **design).reasons())
    assert advice in text and (not never or never not in text)


def test_a_fixed_chance_level_never_clears_an_analysis_with_strata():
    result = said(0.5, *(0.5 + AROUND), strata=np.arange(120) // 60)
    assert result.verdict == "cannot tell" and "below chance" in " ".join(result.reasons())
    again = iter(np.r_[0.5, 0.5 + AROUND])
    trusted = iter(0.5 + AROUND[::-1])
    result = audit(lambda X, y: next(again), np.zeros((120, 2)), np.arange(120) % 2, strata=np.arange(120) // 60, check_groups=False, chance=lambda X, y: next(trusted))
    assert result.verdict == "no inflation found"


def test_a_wrong_chance_level_is_named_as_a_suspect():
    assert "Is `chance` right?" in " ".join(said(0.8, *(0.8 + AROUND)).reasons())
    assert "Is `chance` right?" not in " ".join(said(0.5, *(0.5 + AROUND)).reasons())
    level = iter(0.5 + AROUND)
    assert "Is `chance` right?" not in " ".join(said(0.8, *(0.8 + AROUND), chance=lambda X, y: next(level)).reasons())


def test_a_clean_result_says_that_it_trusts_the_claim_of_different_individuals():
    trust = "trusts that every row is a different individual"
    assert trust in " ".join(said(0.5, *(0.5 + AROUND)).reasons())
    assert trust not in " ".join(said(0.8, *(0.8 + AROUND)).reasons())
    assert trust not in " ".join(said(0.5, *(0.5 + AROUND), groups=np.arange(120), order=None).reasons())


def test_folds_that_never_change_are_named_beside_a_baseline():
    level = iter(0.5 + AROUND)
    assert "your folds never change" in " ".join(said(0.8, *(0.8 + AROUND), chance=lambda X, y: next(level)).reasons())


@pytest.mark.parametrize("baseline", [False, True])
def test_a_score_that_is_not_a_number_stops_the_audit_at_once(baseline):
    calls = []

    def fails(X, y):
        calls.append(1)
        return float("nan") if len(calls) == 3 else 0.5

    with pytest.raises(ValueError, match="gave a non-finite score on"):
        audit(fails, np.zeros((40, 2)), np.arange(40) % 2, check_groups=False, chance=(lambda X, y: 0.5) if baseline else 0.5)
    assert len(calls) == 3


@pytest.mark.parametrize("chance", [Ridge(), [0.5], np.array([0.5, 0.5])])
def test_a_chance_that_is_no_number_and_no_function_is_refused_with_advice(chance):
    with pytest.raises((TypeError, ValueError), match="chance must be a number or a function of .*trusted_cv"):
        said(0.5, *(0.5 + AROUND), chance=chance)


def test_a_list_of_the_wrong_length_is_refused():
    for check in (lambda X: audit(lambda X, y: 0.5, X, np.arange(100) % 2, chance=0.5),
                  lambda X: check_future(lambda X, y: y, X, np.arange(100) % 2, order=np.arange(100))):
        with pytest.raises(ValueError, match="X has 50 rows, but y has 100"):
            check([[1.0, 2.0]] * 50)
    assert audit(lambda X, y: 0.5, [np.zeros((100, 2)), np.zeros((100, 9))], np.arange(100) % 2, chance=0.5, n_null=2).null_scores.tolist() == [0.5, 0.5]  # two tables


@pytest.mark.parametrize("design", [dict(groups=np.arange(120) // 6), dict(strata=np.arange(120) // 6)])
def test_a_few_visits_per_person_are_told_what_to_pass(design):
    with pytest.raises(ValueError, match="For a few visits per person, pass the person as `strata`"):
        said(0.5, *(0.5 + AROUND), order=np.arange(120), **design)


def test_check_future_refuses_classes_whose_order_it_cannot_know():
    with pytest.raises(ValueError, match="Pass numbers in the right order"):
        check_future(lambda X, y: np.zeros(90), np.zeros((90, 1)), np.tile(["low", "mid", "high"], 30), order=np.arange(90))


def test_methods_name_the_source_of_chance_and_the_margin():
    text = said(0.5, *(0.5 + AROUND), min_inflation=0.02).methods()
    assert "a fixed value" in text and "0.02" in text
    level = iter(0.5 + AROUND)
    text = said(0.5, *(0.5 + AROUND), chance=lambda X, y: next(level), seed=np.random.default_rng(0)).methods()
    assert "comparison cross-validation" in text and "Generator" not in text and "seed" not in text


def test_a_saved_result_has_its_bound_and_the_share_of_groups_that_look_alike():
    saved = said(0.5, *(0.5 + AROUND)).to_dict()
    assert saved["alike_groups"] == 0 and saved["lower_bound"] < 0.5


def test_p_at_exactly_one_in_twenty_counts_as_better():
    assert "do score better" in " ".join(said(0.9, *(0.5 + AROUND[:19])).reasons())


def test_trusted_cv_evens_out_groups_of_very_different_size():
    group = np.r_[np.zeros(60, dtype=int), np.repeat(np.arange(1, 71), 2)]
    cv, labels = trusted_cv(Ridge(), scoring="r2", groups=group), np.random.default_rng(0)
    largest = [np.bincount(cv._folds(labels.normal(size=71)[group], balance=False)).max() for _ in range(30)]
    assert np.mean(largest) < 80  # about 88 if every group counted the same


def test_trusted_cv_does_not_hide_a_model_that_fails():
    with pytest.raises(ValueError, match="NaN"):
        trusted_cv(Ridge(), scoring="r2")(np.full((40, 2), np.nan), np.arange(40.0))


def test_the_command_line_rewords_only_phrases_that_the_library_still_uses():
    source = Path(deadsalmon.__file__).parent
    library = re.sub(r'"\s*(f?)"|\\', "", "".join((source / name).read_text() for name in ("core.py", "agents.py", "groups.py")))
    phrases = re.findall(r'\((?:"([^"]+)"|\'([^\']+)\'), "[^"]*(?:--|command)', re.search(r"def _as_options.*?return message", (source / "cli.py").read_text(), re.S)[0])
    assert len(phrases) >= 10
    for phrase in (one or other for one, other in phrases):
        assert phrase in library and _as_options(phrase) != phrase, phrase


SCRIPT = """import json, sys
import pandas as pd
table = pd.read_csv(sys.argv[1])
json.dump({"KEY": VALUE}, open(sys.argv[2], "w"))
"""


@pytest.mark.parametrize("key, value, level, code, hint", [
    ("neg_rmse", "-0.01", "-0.03 - 0.0001 * table.outcome[:7].sum()", 1, False),  # a leak that removes two thirds of a small error
    ("accuracy", "0.8", None, 1, False), ("rmse", "0.8", None, 1, True),
])
def test_the_command_line_does_not_overlook_or_misname_other_scores(tmp_path, capsys, key, value, level, code, hint):
    (tmp_path / "data.csv").write_text("x,outcome\n" + "".join(f"{row},{row % 2}\n" for row in range(40)))
    (tmp_path / "a.py").write_text(SCRIPT.replace("KEY", key).replace("VALUE", f"{value} + 0.0001 * table.outcome[:9].sum()"))
    how = ["--chance", "0.5"]
    if level:
        (tmp_path / "b.py").write_text(SCRIPT.replace("KEY", key).replace("VALUE", level))
        how = ["--baseline", str(tmp_path / "b.py")]
    assert main(["replay", str(tmp_path / "a.py"), str(tmp_path / "data.csv"), "--no-repeats", "--no-sandbox", "--score", key, *how, "--fail-if-inflated"]) == code
    out = capsys.readouterr().out
    assert ("is an error, add --lower-is-better" in out) == hint
    assert ("Is --chance right?" in out) == (level is None)


def test_an_excess_below_the_margin_is_no_comfort_with_strata_and_a_fixed_chance_level():
    result = said(0.53, *(0.53 + AROUND / 5), strata=np.arange(120) // 60, min_inflation=0.05)
    text = " ".join(result.reasons())
    assert result.above_chance and result.verdict == "cannot tell"
    assert "so it is ignored" in text and "Shuffling within strata can push sound scores below chance" in text
    assert said(0.53, *(0.53 + AROUND / 5), min_inflation=0.05).verdict == "slightly above chance"


def test_a_clean_result_says_that_it_trusts_the_number_for_chance():
    trust = "Too high a number hides a leak"
    assert trust in " ".join(said(0.0, *AROUND, chance=0.0).reasons())
    level = iter(0.5 + AROUND[::-1])
    assert trust not in " ".join(said(0.5, *(0.5 + AROUND), chance=lambda X, y: next(level)).reasons())
    assert trust not in " ".join(said(0.8, *(0.8 + AROUND)).reasons())


def test_a_baseline_for_whole_series_held_out_splits_like_the_analysis():
    def held_out(rng, past_only):
        """A sound analysis that holds out whole machines, against a baseline that does too."""
        day, machine = np.tile(np.arange(80), 12), np.repeat(np.arange(12), 80)
        X, y = rng.normal(size=(960, 5)), rng.normal(size=960)

        def analysis(X, y, late=False):
            fold, cut = rng.permutation(12)[machine] % 4, 40
            errors = []
            for k in range(4):
                train, test = (fold != k) & (day < cut - 30 if late else True), (fold == k) & (day >= cut)
                errors.append(np.abs(Ridge().fit(X[train], y[train]).predict(X[test]) - y[test]).mean())
            return -np.mean(errors)

        return audit(analysis, X, y, groups=machine, order=day, chance=lambda X, y: analysis(X, y, late=past_only))

    assert verdicts(lambda rng: held_out(rng, past_only=False)).count("inflated") <= 1
    assert verdicts(lambda rng: held_out(rng, past_only=True)).count("inflated") >= 4  # why nobody is told to train on the past only there


@pytest.mark.parametrize("X", [[list("abc"), np.zeros((60, 3))], [{"depth": 1}, np.zeros((60, 3))], [None, np.zeros((60, 3))], ["file.csv"],
                               ["a.csv", "b.csv"], [np.zeros((30, 3)), np.zeros((30, 3))], [np.zeros((2, 300)), np.zeros((60, 3))]])
def test_a_list_that_the_pipeline_unpacks_is_passed_on(X):
    assert audit(lambda X, y: 0.5 + y[:9].mean() / 100, X, np.arange(60) % 2, chance=0.5, check_groups=False).verdict
    assert check_future(lambda X, y: np.zeros(len(y)), X, np.arange(60) % 2, order=np.arange(60)) is not None


@pytest.mark.parametrize("name", ["rmse", "cv_rmse", "nrmse", "test_mae", "smape", "RMSLE", "nll", "deviance", "log_loss", "brier_score", "mean_squared_error"])
def test_the_usual_names_of_errors_are_noticed(name):
    assert _looks_like_error(name)


@pytest.mark.parametrize("name", ["map", "accuracy", "f1", "r2", "neg_rmse", "test_neg_rmse", "brier_skill_score", "deviance_explained", "spearman", "kappa"])
def test_scores_where_higher_is_better_are_not_taken_for_errors(name):
    assert not _looks_like_error(name)


def test_short_series_get_advice_for_changing_and_for_fixed_outcomes():
    person, visit = np.repeat(np.arange(15), 4), np.tile(np.arange(4), 15)
    X, fixed = np.zeros((60, 2)), person % 2
    with pytest.raises(ValueError, match="if the outcome changes within a person. If it does not, keep `groups` and leave out order"):
        audit(lambda X, y: 0.5, X, fixed, groups=person, order=visit, chance=0.5)
    assert audit(lambda X, y: 0.5, X, fixed, groups=person, chance=0.5) is not None
    with pytest.raises(ValueError, match="If the outcome does not change within a person, pass the person as `groups` instead"):
        audit(lambda X, y: 0.5, X, fixed, strata=person, order=visit, chance=0.5)


def test_a_step_before_the_audit_is_named_beside_a_high_real_score():
    result = said(0.9, *(0.5 + AROUND))
    assert "So does a step that used the outcome before the audit" in " ".join(result.reasons())
    assert "or a step that used the outcome before the audit" in result.methods()


def test_two_trusted_baselines_with_the_same_seed_are_told_to_take_another():
    rng = np.random.default_rng(0)
    X, person = rng.normal(size=(120, 5)), np.repeat(np.arange(40), 3)
    same, other = (trusted_cv(LogisticRegression(), scoring="f1", groups=person, seed=seed) for seed in (0, 1))
    result = audit(lambda X, y: same(X, y), X, person % 2, groups=person, chance=same)
    assert result.verdict == "cannot tell" and "give one of them another seed, such as seed=1" in " ".join(result.reasons())
    assert audit(other, X, person % 2, groups=person, chance=same).verdict == "no inflation found"


def test_scores_below_a_baseline_with_strata_question_the_split():
    level = iter(0.7 + AROUND)
    with pytest.warns(UserWarning, match="shuffle the folds if the table is sorted by site, and keep each person in one fold"):
        said(0.5, *(0.5 + AROUND), strata=np.arange(120) // 60, chance=lambda X, y: next(level))
    with pytest.warns(UserWarning, match="as `chance`, once your analysis keeps each group in one fold too"):
        said(0.3, *(0.3 + AROUND), strata=np.arange(120) // 60)


def test_the_command_line_is_silent_about_the_known_level_of_an_auc(tmp_path, capsys):
    (tmp_path / "data.csv").write_text("x,outcome\n" + "".join(f"{row},{row % 2}\n" for row in range(40)))
    (tmp_path / "a.py").write_text(SCRIPT.replace("KEY", "auc").replace("VALUE", "0.5 + 0.01 * (table.outcome[:20].mean() - 0.5)"))
    assert main(["replay", str(tmp_path / "a.py"), str(tmp_path / "data.csv"), "--no-repeats", "--no-sandbox"]) == 0
    assert "Too high a number" not in capsys.readouterr().out
