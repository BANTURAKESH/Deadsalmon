"""What an audit says about itself: no reassurance that the check cannot support."""

import json

import numpy as np
import pytest

from deadsalmon import AuditResult, audit, cli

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
    assert "cannot be ruled out" in str(result)


def test_a_leak_is_a_leak_even_on_guessed_groups():
    data, person = repeats()
    assert audit(lambda X, y: 0.8, data, person % 2, groups="inferred", n_null=5).verdict == "inflated"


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
    result = AuditResult(0.7, np.array([0.38, 0.40]), 0.5, 0.37)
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
    (tmp_path / "data.csv").write_text("person,outcome\n" + "".join(f"{i // 2},{i // 2 % 2}\n" for i in range(20)))

    def run(lower, null, *arguments, **fields):
        made_up = AuditResult(0.7, np.array([null - 0.01, null + 0.01]), 0.5, lower, **fields)
        seen = {}
        monkeypatch.setattr(cli, "replay_audit", lambda *a, **k: seen.update(k) or made_up)
        code = cli.main(["replay", "analysis.py", str(tmp_path / "data.csv"), *arguments])
        return code, capsys.readouterr().out, seen

    return run


@pytest.mark.parametrize("lower, null, flagged, inflated", [
    (0.51, 0.52, True, False), (0.49, 0.60, False, False), (0.55, 0.60, True, True),
])
def test_inflated_needs_both_a_flag_and_a_large_enough_excess(replay, lower, null, flagged, inflated):
    code, out, _ = replay(lower, null, "--json", "--fail-if-inflated")
    result = json.loads(out)
    assert (result["flagged"], result["inflated"], code) == (flagged, inflated, int(inflated))
    assert result["p_value"] == pytest.approx(1 / 3)
    assert result["inflation_at_most"] == pytest.approx(2 * null - lower - 0.5)


def test_a_small_but_clear_excess_is_not_called_clean(replay):
    _, out, _ = replay(0.51, 0.54, "--groups", "person")
    assert out.startswith("Slightly above chance.") and "+0.040" in out and "No inflation found" not in out


def test_guessed_groups_never_print_no_inflation_found(replay):
    _, out, _ = replay(0.48, 0.50, "--infer-groups", inferred_groups=True, may_miss_repeats=True)
    assert out.startswith("Cannot tell.") and "No inflation found" not in out
    assert "does not clear" in out and "built on the same guess" in out and "--groups" in out
    _, out, _ = replay(0.48, 0.50, "--infer-groups", "--json", inferred_groups=True, may_miss_repeats=True)
    assert json.loads(out)["verdict"] == "cannot tell" and not json.loads(out)["inflated"]


def test_likely_repeats_that_were_shuffled_one_by_one_are_not_called_clean(replay):
    _, out, _ = replay(0.48, 0.50, may_miss_repeats=True)
    assert out.startswith("Cannot tell.") and "built on the same guess" not in out


def test_known_groups_say_how_much_could_have_been_missed(replay):
    _, out, _ = replay(0.48, 0.50, "--groups", "person")
    assert out.startswith("No inflation found.") and "up to +0.020 cannot be ruled out" in out
    assert "does not clear" not in out


def test_single_rows_keep_their_caution_and_inflated_ones_do_not_need_it(replay):
    assert "does not clear" in replay(0.48, 0.50)[1]
    assert "does not clear" not in replay(0.55, 0.60)[1]


def test_seed_timeout_and_jobs_reach_the_replay(replay):
    seen = replay(0.48, 0.50, "--seed", "7", "--timeout", "9", "--jobs", "3")[2]
    assert (seen["seed"], seen["timeout"], seen["jobs"]) == (7, 9, 3)


def test_scores_below_chance_are_explained_on_the_command_line(replay):
    _, out, _ = replay(0.37, 0.39, "--groups", "person")
    assert "+0.000" not in out and "below chance, which can hide a leak of about 0.11" in out


def test_strata_are_named_and_may_explain_the_excess(replay):
    _, out, _ = replay(0.55, 0.60, "--strata", "person")
    assert "shuffled between single rows within each `person`" in out
    assert "or `person` itself predicting the outcome" in out and "p = 0.33" in out


def test_rows_that_are_all_different_individuals_can_be_cleared(replay):
    _, out, seen = replay(0.48, 0.50, "--no-repeats")
    assert out.startswith("No inflation found.") and "does not clear" not in out and "+0.020" in out
    assert seen["check_groups"] is False
