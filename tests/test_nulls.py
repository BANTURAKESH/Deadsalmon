import numpy as np
import pytest

from deadsalmon import audit, shuffle_labels


def rng():
    return np.random.default_rng(0)


def test_row_shuffle_keeps_class_counts_but_moves_labels():
    y = np.repeat([0, 1], 50)
    shuffled = shuffle_labels(y, rng())
    assert sorted(shuffled) == sorted(y)
    assert not np.array_equal(shuffled, y)


def test_shuffle_does_not_modify_the_input():
    y = np.repeat([0, 1], 50)
    before = y.copy()
    shuffle_labels(y, rng())
    assert np.array_equal(y, before)


def test_group_shuffle_gives_every_row_of_a_group_the_same_label():
    groups = np.repeat(np.arange(20), 3)
    y = np.repeat(np.arange(20) % 2, 3)
    shuffled = shuffle_labels(y, rng(), groups=groups)
    assert all(len(set(shuffled[groups == g])) == 1 for g in range(20))
    assert not np.array_equal(shuffled, y)


def test_group_shuffle_works_when_rows_of_a_group_are_not_adjacent():
    groups = np.tile(np.arange(20), 3)
    y = groups % 2
    shuffled = shuffle_labels(y, rng(), groups=groups)
    assert all(len(set(shuffled[groups == g])) == 1 for g in range(20))
    assert shuffled.sum() == y.sum()


def test_strata_shuffle_keeps_class_counts_inside_each_stratum():
    strata = np.repeat(["a", "b"], 40)
    y = np.r_[np.repeat([0, 1], [30, 10]), np.repeat([0, 1], [5, 35])]
    shuffled = shuffle_labels(y, rng(), strata=strata)
    assert shuffled[strata == "a"].sum() == 10
    assert shuffled[strata == "b"].sum() == 35
    assert all(not np.array_equal(shuffled[strata == s], y[strata == s]) for s in "ab")


def test_groups_and_strata_combine():
    groups = np.repeat(np.arange(40), 2)
    strata = np.repeat(["a", "b"], 40)
    group_label = np.r_[np.repeat([0, 1], [15, 5]), np.repeat([0, 1], [4, 16])]
    y = np.repeat(group_label, 2)
    shuffled = shuffle_labels(y, rng(), groups=groups, strata=strata)
    assert all(len(set(shuffled[groups == g])) == 1 for g in range(40))
    assert shuffled[strata == "a"].sum() == 10
    assert shuffled[strata == "b"].sum() == 32


def test_rejects_labels_that_vary_inside_a_group():
    with pytest.raises(ValueError, match="vary within a group"):
        shuffle_labels(np.array([0, 1, 1, 1]), rng(), groups=np.array([0, 0, 1, 1]))


def test_rejects_a_group_that_spans_strata():
    with pytest.raises(ValueError, match="more than one stratum"):
        shuffle_labels(
            np.array([0, 0, 1, 1]),
            rng(),
            groups=np.array([0, 0, 1, 1]),
            strata=np.array(["a", "b", "b", "b"]),
        )


def runs(labels):
    return int(np.sum(np.diff(labels) != 0))


def test_order_rotates_labels_so_episodes_stay_in_one_piece():
    y = np.repeat([0, 1, 0, 1], [30, 20, 15, 35])
    rng = np.random.default_rng(0)
    for _ in range(20):
        moved = shuffle_labels(y, rng, order=np.arange(100))
        assert moved.sum() == 55 and runs(moved) <= 4 and not np.array_equal(moved, y)


def test_order_follows_time_even_when_rows_are_mixed_up():
    y = np.repeat([0, 1, 0, 1], 25)
    mixed = np.random.default_rng(1).permutation(100)
    moved = shuffle_labels(y[mixed], np.random.default_rng(0), order=mixed)
    assert np.array_equal(moved[np.argsort(mixed)], shuffle_labels(y, np.random.default_rng(0), order=np.arange(100)))


def test_order_moves_labels_by_at_least_a_tenth_of_the_series():
    y = np.arange(100)
    rng = np.random.default_rng(0)
    offsets = {int((shuffle_labels(y, rng, order=np.arange(100))[0] - 0) % 100) for _ in range(500)}
    assert min(offsets) >= 10 and max(offsets) <= 90


def test_order_with_groups_rotates_each_series_on_its_own():
    series = np.repeat([0, 1], 50)
    y = np.r_[np.repeat([0, 1], 25), np.repeat([2, 3], 25)]
    moved = shuffle_labels(y, np.random.default_rng(0), groups=series, order=np.tile(np.arange(50), 2))
    assert set(moved[:50]) == {0, 1} and set(moved[50:]) == {2, 3} and not np.array_equal(moved, y)


def test_order_cannot_be_combined_with_strata():
    with pytest.raises(ValueError, match="strata"):
        shuffle_labels(np.tile([0, 1], 10), np.random.default_rng(0), strata=np.zeros(20), order=np.arange(20))


def test_order_needs_a_series_long_enough_to_rotate():
    with pytest.raises(ValueError, match="at least 10"):
        shuffle_labels(np.tile([0, 1], 3), np.random.default_rng(0), order=np.arange(6))


def never(X, y):
    pytest.fail("the pipeline ran before the inputs were checked")


@pytest.mark.parametrize("y, extra, reason", [
    (np.tile([0, 1], 20), {"groups": np.repeat(np.arange(20), 2)}, "vary within a group"),
    (np.repeat([0, 1], 20), {"groups": np.repeat([0, 1], 20), "strata": np.tile([0, 1], 20)}, "more than one stratum"),
    (np.repeat([0, 1], 20), {"strata": np.zeros(40), "order": np.arange(40)}, "strata"),
    (np.tile([0, 1], 20), {"groups": np.repeat(np.arange(8), 5), "order": np.arange(40)}, "at least 10"),
    (np.repeat([0, 1], 20), {"strata": np.repeat([0, 1], 20)}, "no label can move"),
])
def test_bad_inputs_are_refused_before_the_pipeline_runs(y, extra, reason):
    with pytest.raises(ValueError, match=reason):
        audit(never, np.zeros((40, 1)), y, check_groups=False, **extra)
