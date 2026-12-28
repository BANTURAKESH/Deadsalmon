"""What an audit says about itself: no reassurance that the check cannot support."""

import json
from functools import partial

import numpy as np
import pytest

from deadsalmon import AuditResult, audit, cli

audit = partial(audit, chance=0.5)  # the scores here are AUCs, or stand for one

X = np.zeros((60, 1))
Y = np.repeat([0, 1], 30)


def repeats():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(40), 4)
    return rng.normal(size=(40, 400))[person] + rng.normal(size=(160, 400)), person


def steady(X, y):
    return 0.5 + 0.001 * float(y[0] - y[-1])


def test_a_clean_audit_on_guessed_groups_says_it_cannot_tell():
    data, person = repeats()
    result = audit(steady, data, person % 2, groups="inferred", n_null=5)
    assert not result.flagged and result.may_miss_repeats
    assert result.verdict == "cannot tell" and "cannot tell" in str(result)


def test_a_clean_audit_that_ignored_likely_repeats_says_it_cannot_tell():
    data, person = repeats()
    with pytest.warns(UserWarning, match="look like repeats"):
        assert audit(steady, data, person % 2, n_null=5).verdict == "cannot tell"


def test_a_clean_audit_on_known_groups_says_how_much_it_could_have_missed():
    data, person = repeats()
    result = audit(steady, data, person % 2, groups=person, n_null=40)
    assert result.verdict == "no inflation found"
    assert "the average inflation on this table is at most about +0.000 (one-sided 95% limit)" in str(result)


def test_a_leak_is_a_leak_even_on_guessed_groups():
    data, person = repeats()
    assert audit(lambda X, y: 0.8 + 0.001 * y[:8].sum(), data, person % 2, groups="inferred", n_null=5).verdict == "inflated"


def test_the_upper_bound_covers_the_true_level_as_often_as_promised():
    def covers(seed):
        rng = np.random.default_rng(seed)
        return audit(lambda X, y: 0.55 + rng.normal(0, 0.05), X, Y, n_null=20, check_groups=False).upper_bound >= 0.55

    assert 0.93 < np.mean([covers(seed) for seed in range(1500)]) < 0.97


def test_the_two_bounds_are_equally_far_from_the_mean_with_a_baseline_function():
    rng = np.random.default_rng(0)
    result = audit(lambda X, y: rng.normal(0.7, 0.05), X, Y, chance=lambda X, y: rng.normal(0.6, 0.05), check_groups=False)
    assert result.lower_bound < result.null_scores.mean() < result.upper_bound
    assert result.upper_bound + result.lower_bound == pytest.approx(2 * result.null_scores.mean())


def test_a_constant_score_at_chance_is_not_flagged():
    assert not audit(lambda X, y: 0.5, X, Y, check_groups=False).flagged


def test_scores_below_chance_say_that_a_leak_can_be_hidden():
    result = AuditResult(0.7, np.array([0.38, 0.40]), 0.5, 0.37, below_chance=True)
    assert result.verdict == "cannot tell"
    assert "+0.0" not in str(result) and "below chance, which can hide a leak of about 0.11" in str(result)


def test_an_excess_below_the_margin_is_not_called_clean():
    result = AuditResult(0.7, np.array([0.55, 0.57]), 0.5, 0.55, min_inflation=0.1)
    assert result.verdict == "slightly above chance" and "min_inflation" in str(result)


def test_a_result_can_be_compared_without_an_error():
    first, second = (audit(steady, X, Y, n_null=3, check_groups=False) for _ in range(2))
    assert first != second


@pytest.fixture
def replay(tmp_path, monkeypatch, capsys):
    """Runs the command with a made-up audit result, to test only what it says."""
    (tmp_path / "analysis.py").write_text("")
    (tmp_path / "data.csv").write_text("person,outcome\n" + "".join(f"{i // 2},{i // 2 % 2}\n" for i in range(20)))

    def run(lower, null, *arguments, **fields):
        seen = {}

        def made_up(*_, min_inflation, **others):
            seen.update(others)
            return AuditResult(0.7, np.array([null - 0.01, null + 0.01]), 0.5, lower, min_inflation=min_inflation, **fields)

        monkeypatch.setattr(cli, "replay_audit", made_up)
        code = cli.main(["replay", str(tmp_path / "analysis.py"), str(tmp_path / "data.csv"), *arguments])
        return code, capsys.readouterr().out, seen

    return run


@pytest.mark.parametrize("lower, null, above, inflated", [
    (0.51, 0.52, True, False), (0.49, 0.60, False, False), (0.55, 0.60, True, True),
])
def test_inflated_needs_both_a_flag_and_a_large_enough_excess(replay, lower, null, above, inflated):
    code, out, _ = replay(lower, null, "--json", "--fail-if-inflated")
    result = json.loads(out)
    assert (result["above_chance"], result["inflated"], code) == (above, inflated, int(inflated))
    assert result["p_value"] == pytest.approx(1 / 3)
    assert result["inflation_at_most"] == pytest.approx(2 * null - lower - 0.5)


def test_a_small_but_clear_excess_is_not_called_clean(replay):
    _, out, _ = replay(0.51, 0.54, "--groups", "person")
    assert out.startswith("Slightly above chance.") and "+0.040" in out and "No inflation found" not in out


def test_guessed_groups_never_print_no_inflation_found(replay):
    _, out, _ = replay(0.48, 0.50, "--infer-groups", inferred_groups=True, may_miss_repeats=True)
    assert out.startswith("Cannot tell.") and "No inflation found" not in out
    assert "built on the same guess" in out and "--groups" in out
    _, out, _ = replay(0.48, 0.50, "--infer-groups", "--json", inferred_groups=True, may_miss_repeats=True)
    assert json.loads(out)["verdict"] == "cannot tell" and not json.loads(out)["inflated"]


def test_likely_repeats_that_were_shuffled_one_by_one_are_not_called_clean(replay):
    _, out, _ = replay(0.48, 0.50, may_miss_repeats=True)
    assert out.startswith("Cannot tell.") and "built on the same guess" not in out


def test_known_groups_say_how_much_could_have_been_missed(replay):
    _, out, _ = replay(0.48, 0.50, "--groups", "person")
    assert out.startswith("No inflation found.") and "at most about +0.020" in out


def test_without_ids_the_command_names_its_own_options(replay):
    _, out, _ = replay(0.48, 0.50, may_miss_repeats=True)
    assert "--groups" in out and "--no-repeats" in out and "check_groups" not in out and "`groups`" not in out
    assert "--no-repeats" not in replay(0.55, 0.60, may_miss_repeats=True)[1]


def test_real_signal_in_the_shuffled_outcomes_is_not_called_a_leak(replay):
    code, out, _ = replay(0.55, 0.60, "--groups", "person", "--fail-if-inflated", may_show_signal=True)
    assert out.startswith("Cannot tell.") and "real signal" in out and code == 0
    result = json.loads(replay(0.55, 0.60, "--groups", "person", "--json", may_show_signal=True)[1])
    assert result["verdict"] == "cannot tell" and "real signal" in result["reasons"][0]


def test_seed_timeout_and_jobs_reach_the_replay(replay):
    seen = replay(0.48, 0.50, "--seed", "7", "--timeout", "9", "--jobs", "3")[2]
    assert (seen["seed"], seen["timeout"], seen["jobs"]) == (7, 9, 3)


def test_scores_below_chance_are_explained_on_the_command_line(replay):
    _, out, _ = replay(0.37, 0.39, "--groups", "person", below_chance=True)
    assert out.startswith("Cannot tell.") and "+0.000" not in out and "below chance, which can hide a leak of about 0.11" in out


def test_strata_are_named_and_may_explain_the_excess(replay):
    _, out, _ = replay(0.55, 0.60, "--strata", "person", may_show_signal=True)
    assert out.startswith("Cannot tell.") and "as --baseline" in out
    assert "shuffled between single rows within each `person`" in out
    assert "or `person` itself predicting the outcome" in out and "p = 0.33" in out


def test_rows_that_are_all_different_individuals_can_be_cleared(replay):
    _, out, seen = replay(0.48, 0.50, "--no-repeats")
    assert out.startswith("No inflation found.") and "+0.020" in out
    assert seen["check_groups"] is False


def test_scores_in_small_units_are_shown_with_three_digits():
    """A mean squared error of returns or concentrations would otherwise print as 0.000."""
    import numpy as np

    from deadsalmon import audit

    around, X, y = np.linspace(-1e-6, 1e-6, 20), np.zeros((40, 1)), np.arange(40) % 2
    for level, words in ((-1.2e-4, "inflated: -0.00012"), (-2.4e-4, "at most about +")):
        left = iter([level, *(level + around)])
        result = audit(lambda X, y, left=left: next(left), X, y, chance=lambda X, y: -2.4e-4, check_groups=False)
        assert words in str(result) and "0.000 " not in str(result) + result.methods() and "+0.000" not in str(result)


def test_a_short_series_is_counted_in_rows_not_individuals():
    import numpy as np

    from deadsalmon import audit

    left = iter([0.8, *np.linspace(0.75, 0.85, 20)])
    text = str(audit(lambda X, y: next(left), np.zeros((15, 1)), np.arange(15) % 2, order=np.arange(15), check_groups=False, chance=lambda X, y: 0.5))
    assert "only 15 rows" in text and "individuals. If" not in text
