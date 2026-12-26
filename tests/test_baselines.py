import warnings

import numpy as np
import pytest

from deadsalmon import audit

X = np.zeros((100, 1))
RARE = np.repeat([0, 1], [90, 10])


def noisy(center, seed=0):
    rng = np.random.default_rng(seed)
    return lambda X, y: center + rng.normal(0, 0.01)


def majority(X, y):
    return max(np.mean(y == 0), np.mean(y == 1))


def test_a_majority_classifier_is_only_flagged_against_the_wrong_baseline():
    model = noisy(0.90, seed=1)
    assert audit(model, X, RARE, check_groups=False).flagged
    result = audit(model, X, RARE, chance=majority, check_groups=False)
    assert not result.flagged and result.chance == pytest.approx(0.9)


def test_a_leak_is_still_flagged_against_a_baseline_function():
    result = audit(noisy(0.95), X, RARE, chance=majority, check_groups=False)
    assert result.flagged and result.inflation == pytest.approx(0.05, abs=0.01)


def test_the_baseline_sees_the_same_shuffled_labels_as_the_pipeline():
    seen, base = [], []
    audit(lambda X, y: seen.append(y.copy()) or 0.01 * len(seen), X, RARE, n_null=4, check_groups=False,
          chance=lambda X, y: base.append(y.copy()) or 0.0)
    assert np.array_equal(seen[1:], base)


def test_a_baseline_that_moves_with_the_labels_is_compared_run_by_run():
    wobble = lambda X, y: float(y[:10].mean())  # noqa: E731
    result = audit(lambda X, y: wobble(X, y) + 0.001, X, np.tile([0, 1], 50), chance=wobble, check_groups=False)
    assert result.flagged and result.inflation == pytest.approx(0.001)


def test_error_scores_work_with_a_baseline_when_higher_is_better():
    y = np.random.default_rng(0).normal(size=100)
    spread = lambda X, y: -float(np.std(y))  # noqa: E731
    assert not audit(lambda X, y: -1.2 * float(np.std(y)), X, y, chance=spread, check_groups=False).flagged
    assert audit(lambda X, y: -0.5 * float(np.std(y)), X, y, chance=spread, check_groups=False).flagged


def test_the_word_dummy_explains_what_to_pass_instead():
    with pytest.raises(ValueError, match="function"):
        audit(noisy(0.5), X, RARE, chance="dummy")


def test_a_non_finite_baseline_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        audit(noisy(0.5), X, RARE, chance=lambda X, y: float("nan"), check_groups=False)


def test_scores_clearly_below_a_fixed_chance_level_give_a_warning():
    with pytest.warns(UserWarning, match="below chance"):
        audit(noisy(0.40), X, RARE, check_groups=False)


def test_no_warning_at_chance_or_when_a_baseline_function_agrees():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in range(50):
            audit(noisy(0.5, seed), X, RARE, check_groups=False)
        audit(noisy(0.90), X, RARE, chance=majority, check_groups=False)


def test_strata_where_every_label_is_the_same_are_pointed_out():
    strata = np.repeat([0, 1], 50)
    y = np.r_[np.zeros(50, int), np.tile([0, 1], 25)]
    with pytest.warns(UserWarning, match="50% of rows"):
        audit(noisy(0.5), X, y, strata=strata, check_groups=False)


@pytest.mark.parametrize("y, extra", [
    (np.repeat([0, 1], 50), {"strata": np.repeat([0, 1], 50)}),
    (np.zeros(100, int), {}),
])
def test_an_audit_where_no_label_can_move_is_refused(y, extra):
    with pytest.raises(ValueError, match="no label can move"):
        audit(noisy(0.5), X, y, check_groups=False, **extra)


TWO_SERIES = {"groups": np.repeat([0, 1], 50), "order": np.tile(np.arange(50), 2)}
EPISODE = np.repeat([0, 1], 25)


@pytest.mark.parametrize("y, extra", [
    (np.repeat([0, 1], 50), TWO_SERIES),
    (np.zeros(100, int), {"order": np.arange(100)}),
])
def test_series_that_never_change_label_are_refused_when_there_are_no_others(y, extra):
    with pytest.raises(ValueError, match="no label can move: .* series"):
        audit(noisy(0.5), X, y, **extra)


def test_series_that_never_change_label_are_pointed_out():
    with pytest.warns(UserWarning, match="50% of rows are in series"):
        audit(noisy(0.5), X, np.r_[np.zeros(50, int), EPISODE], **TWO_SERIES)


@pytest.mark.parametrize("extra", [TWO_SERIES, {"order": np.arange(100)}])
def test_no_warning_when_every_series_changes_label(extra):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        audit(noisy(0.5), X, np.random.default_rng(0).integers(0, 2, 100), **extra)


def test_a_margin_keeps_a_tiny_steady_excess_from_being_flagged():
    """One fixed split can sit slightly above 0.5 for good, and enough shuffles would then always flag it."""
    def slightly_high(X, y):
        return 0.51 + 0.001 * float(y[0])

    X, y = np.zeros((40, 2)), np.arange(40) % 2
    assert audit(slightly_high, X, y, n_null=50).flagged
    assert not audit(slightly_high, X, y, n_null=50, min_inflation=0.02).flagged
    assert audit(lambda X, y: 0.6 + 0.001 * float(y[0]), X, y, n_null=50, min_inflation=0.02).flagged


def test_a_negative_margin_is_rejected():
    with pytest.raises(ValueError, match="min_inflation"):
        audit(lambda X, y: 0.5, np.zeros((4, 1)), [0, 1, 0, 1], min_inflation=-0.1)
