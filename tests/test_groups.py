import warnings

import numpy as np
import pandas as pd
import pytest

from deadsalmon import audit, find_groups


def table(people, samples, features=600, shared=0.5, seed=0):
    """Rows from the same person share part of every feature."""
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), samples)
    own = rng.normal(size=(len(person), features))
    X = np.sqrt(shared) * rng.normal(size=(people, features))[person] + np.sqrt(1 - shared) * own
    order = rng.permutation(len(person))
    return X[order], person[order]


def same(groups):
    return groups[:, None] == groups[None, :]


def neighbour_score(X, y):
    """Predicts each row from its most similar other row, so repeats leak."""
    C = np.corrcoef(X)
    np.fill_diagonal(C, -2)
    return float((y[C.argmax(1)] == y).mean())


def test_repeat_samples_are_found_and_put_back_together():
    X, person = table(40, 4)
    found = find_groups(X)
    assert found.suspicious and found.linked > 0.9
    assert (same(found.groups) == same(person)).mean() > 0.99


def test_repeats_are_found_with_many_rows_and_few_features():
    X, person = table(60, 15, features=77, shared=0.5)
    found = find_groups(X)
    assert found.suspicious
    assert (same(found.groups) & same(person)).sum() / same(person).sum() > 0.9


@pytest.mark.parametrize("seed", range(5))
def test_many_independent_rows_with_few_features_are_not_suspicious(seed):
    X, _ = table(900, 1, features=77, seed=seed)
    X += np.random.default_rng(seed).normal(size=(900, 8)) @ np.random.default_rng(99).normal(size=(8, 77))
    assert not find_groups(np.sinh(X)).suspicious


@pytest.mark.parametrize("seed", range(5))
def test_independent_rows_are_not_suspicious(seed):
    X, _ = table(160, 1, seed=seed)
    found = find_groups(X)
    assert not found.suspicious and len(set(found.groups)) == 160


def test_shared_factors_and_two_classes_are_not_mistaken_for_repeats():
    X, _ = table(160, 1)
    rng = np.random.default_rng(1)
    X += rng.normal(size=(160, 8)) @ rng.normal(size=(8, 600))
    X[:80, :60] += 1
    assert not find_groups(X).suspicious


def test_missing_values_text_and_constant_columns_are_handled():
    X, person = table(40, 4)
    X[::7, 5] = np.nan
    frame = pd.DataFrame(X).assign(code=[f"S{i}" for i in range(160)], constant=1.0)
    assert find_groups(frame).suspicious
    as_text = frame.astype(str).replace("nan", "")
    assert np.array_equal(find_groups(as_text).groups, find_groups(frame).groups)


@pytest.mark.parametrize("shape", [(100, 5), (10, 500)])
def test_tables_too_small_to_judge_are_reported_as_unchecked(shape):
    found = find_groups(np.random.default_rng(0).normal(size=shape))
    assert not found.checked and not found.suspicious


def test_audit_warns_when_rows_look_repeated_and_no_groups_are_given():
    X, person = table(40, 4)
    y = (person % 2).astype(int)
    with pytest.warns(UserWarning, match="look like repeats"):
        audit(neighbour_score, X, y, n_null=5)


@pytest.mark.parametrize("case", ["groups given", "independent rows", "switched off"])
def test_audit_stays_quiet_otherwise(case):
    X, person = table(160, 1) if case == "independent rows" else table(40, 4)
    y = (person % 2).astype(int)
    extra = {"groups given": {"groups": person}, "switched off": {"check_groups": False}}.get(case, {})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, y, n_null=5, **extra)


def test_inferred_groups_expose_a_leak_that_row_shuffling_hides():
    X, person = table(40, 4)
    y = (person % 2).astype(int)
    rows = audit(neighbour_score, X, y, n_null=10, check_groups=False)
    inferred = audit(neighbour_score, X, y, n_null=10, groups="inferred")
    assert not rows.flagged and not rows.inferred_groups
    assert inferred.flagged and inferred.inflation > 0.3 and inferred.inferred_groups


def test_an_inferred_group_with_mixed_labels_is_split_instead_of_failing():
    X, person = table(40, 4)
    y = np.random.default_rng(0).permutation(np.repeat([0, 1], 80))
    assert audit(neighbour_score, X, y, n_null=3, groups="inferred").inferred_groups


def test_inferring_groups_from_independent_rows_says_it_found_none():
    X, _ = table(160, 1)
    with pytest.warns(UserWarning, match="no repeats"):
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, np.tile([0, 1], 80), n_null=3, groups="inferred")


def test_other_words_for_groups_are_rejected():
    with pytest.raises(ValueError, match="inferred"):
        audit(lambda X, y: 0.5, np.zeros((4, 1)), [0, 1, 0, 1], groups="guess")


@pytest.mark.parametrize("shape", [(20, 100), (100, 20), (20, 20)])
def test_the_smallest_tables_are_checked_without_false_alarms(shape):
    for seed in range(20):
        found = find_groups(np.random.default_rng(seed).normal(size=shape))
        assert found.checked and not found.suspicious


@pytest.mark.parametrize("people, samples, features", [(10, 2, 100), (50, 2, 20)])
def test_repeats_are_found_in_the_smallest_tables(people, samples, features):
    X, person = table(people, samples, features, shared=0.95)
    found = find_groups(X)
    assert found.suspicious and (same(found.groups) == same(person)).mean() > 0.95


def test_a_target_that_differs_between_repeats_cannot_use_guessed_groups_and_says_so():
    X, _ = table(40, 4)
    y = np.random.default_rng(0).normal(size=160)
    with pytest.warns(UserWarning, match="varies within the guessed groups"):
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, y, n_null=3, groups="inferred", chance=0.5)


def test_a_target_with_one_value_per_person_keeps_the_guessed_groups():
    X, person = table(40, 4)
    y = np.random.default_rng(0).normal(size=40)[person]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, y, n_null=5, groups="inferred", chance=0.5)


def test_a_target_that_differs_between_some_repeats_says_how_many_rows_that_affects():
    X, person = table(40, 4)
    y = (np.arange(40) % 2)[person].astype(float)
    y[np.isin(person, range(10))] = np.random.default_rng(0).normal(size=40)
    with pytest.warns(UserWarning, match="25% of rows look like repeats but are shuffled one by one"):
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, y, n_null=3, groups="inferred", chance=0.5)
