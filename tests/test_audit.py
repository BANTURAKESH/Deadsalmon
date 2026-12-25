import numpy as np
import pytest

from deadsalmon import audit

Y = np.repeat([0, 1], 50)
X = np.zeros((100, 1))


def noisy_score(center, seed=0):
    rng = np.random.default_rng(seed)
    return lambda X, y: center + rng.normal(0, 0.05)


def test_flags_a_pipeline_that_scores_above_chance_on_null_data():
    result = audit(noisy_score(0.65), X, Y, n_null=20)
    assert result.flagged
    assert result.inflation == pytest.approx(0.15, abs=0.04)


def test_does_not_flag_a_pipeline_at_chance():
    assert not audit(noisy_score(0.5, seed=3), X, Y, n_null=20).flagged


def test_does_not_flag_a_pipeline_below_chance():
    assert not audit(noisy_score(0.35), X, Y, n_null=20).flagged


def test_false_alarm_rate_matches_alpha_for_a_pipeline_at_chance():
    flags = [audit(noisy_score(0.5, seed=s), X, Y, n_null=20).flagged for s in range(2000)]
    assert 0.03 < np.mean(flags) < 0.07


def test_real_labels_are_scored_first_and_null_labels_are_shuffled():
    seen = []
    audit(lambda X, y: seen.append(y.copy()) or 0.5 + 0.01 * len(seen), X, Y, n_null=5)
    assert len(seen) == 6
    assert np.array_equal(seen[0], Y)
    assert not any(np.array_equal(y, Y) for y in seen[1:])


def test_groups_are_passed_to_the_null():
    groups = np.repeat(np.arange(20), 5)
    y = np.repeat(np.arange(20) % 2, 5)
    seen = []
    audit(lambda X, y: seen.append(y.copy()) or 0.01 * len(seen), X, y, groups=groups, n_null=5)
    assert all(len(set(s[groups == g])) == 1 for s in seen for g in range(20))


def test_p_value_counts_null_scores_at_least_as_high_as_the_real_score():
    scores = iter([0.7, 0.8, 0.7, 0.6, 0.5])
    assert audit(lambda X, y: next(scores), X, Y, n_null=4).p_value == pytest.approx(3 / 5)


def test_same_seed_gives_the_same_null_labels():
    def run(seed):
        seen = []
        audit(lambda X, y: seen.append(y.copy()) or 0.01 * len(seen), X, Y, n_null=3, seed=seed)
        return np.array(seen[1:])

    assert np.array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))


def test_identical_null_scores_above_chance_are_flagged():
    assert audit(lambda X, y: 1.0, X, Y, n_null=5).flagged


def test_rejects_a_pipeline_that_returns_nan():
    with pytest.raises(ValueError, match="non-finite"):
        audit(lambda X, y: float("nan"), X, Y, n_null=5)


def test_rejects_fewer_than_two_null_runs():
    with pytest.raises(ValueError, match="n_null"):
        audit(noisy_score(0.5), X, Y, n_null=1)


def test_a_parallel_mapper_gives_the_same_result():
    from concurrent.futures import ThreadPoolExecutor

    def score(X, y):
        return float((y * X[:, 0]).sum())

    X = np.arange(40.0)[:, None]
    y = np.tile([0, 1], 20)
    plain = audit(score, X, y, n_null=10, seed=3)
    with ThreadPoolExecutor(4) as pool:
        parallel = audit(score, X, y, n_null=10, seed=3, mapper=pool.map)
    np.testing.assert_array_equal(plain.null_scores, parallel.null_scores)


def test_order_exposes_a_leak_between_neighbouring_times_that_row_shuffling_hides():
    rng = np.random.default_rng(0)
    drift = np.cumsum(rng.normal(size=(400, 30)), axis=0)
    y = (np.arange(400) // 40) % 2

    def nearest(X, y):
        distance = ((X[:, None] - X[None]) ** 2).sum(-1)
        np.fill_diagonal(distance, np.inf)
        return float((y[distance.argmin(1)] == y).mean())

    assert not audit(nearest, drift, y, n_null=10, check_groups=False).flagged
    assert audit(nearest, drift, y, n_null=10, order=np.arange(400)).inflation > 0.3
