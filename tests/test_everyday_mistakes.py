"""What people pass in their first minutes, and sound pipelines that must not be accused."""

import json
from functools import partial

import numpy as np
import pytest

from deadsalmon import audit, shuffle_labels, trusted_cv

audit = partial(audit, chance=0.5)  # the scores here are AUCs, or stand for one

rng = np.random.default_rng(0)
X, y = rng.normal(size=(60, 5)), np.repeat([0, 1], 30)


def constant(value):
    return lambda X, y: value


def scores(*values):
    """A pipeline that gives these scores one after another, the first on the labels as given."""
    left = iter(values)
    return lambda X, y: next(left)


@pytest.mark.parametrize("wrong, advice", [
    (0.7, "pass the function itself"), (None, "must be a function"), (type("Model", (), {"fit": 1})(), "cross_val_score"),
])
def test_a_pipeline_that_is_not_a_function_is_explained(wrong, advice):
    with pytest.raises(TypeError, match=advice):
        audit(wrong, X, y)


@pytest.mark.parametrize("returned, named", [(None, "None"), ({"auc": 0.7}, "dict"), ("0.7 or so", "str")])
def test_a_pipeline_that_returns_no_number_is_explained(returned, named):
    with pytest.raises(TypeError, match=f"one number, but returned {named}"):
        audit(constant(returned), X, y, check_groups=False)


def test_a_table_with_another_number_of_rows_than_labels_is_refused():
    with pytest.raises(ValueError, match="X has 60 rows, but y has 40 labels"):
        audit(constant(0.5), X, y[:40], groups=np.arange(40))
    audit(constant(0.5), {"any": X}, y, check_groups=False)  # a dict has no rows to count


@pytest.mark.parametrize("options, advice", [
    (dict(chance=float("nan")), "chance must be a finite number"), (dict(n_null=2.5), "whole number"),
    (dict(groups="inferred", order=np.arange(60)), "real series"),
])
def test_settings_that_cannot_work_are_named(options, advice):
    with pytest.raises((TypeError, ValueError), match=advice):
        audit(constant(0.5), X, y, **options)


def test_a_column_name_as_outcome_is_explained():
    with pytest.raises(ValueError, match="pass the column itself"):
        audit(constant(0.5), X, "outcome")


def test_very_few_individuals_with_real_signal_are_not_called_a_leak():
    person = np.repeat(np.arange(4), 15)
    real = lambda X, labels: 0.5 + abs(np.corrcoef(labels, person // 2)[0, 1]) / 2  # noqa: E731
    with pytest.warns(UserWarning, match="only 6 ways"):
        assert audit(real, X, person // 2, groups=person).verdict == "cannot tell"


def test_the_result_can_be_saved_and_says_how_it_was_made():
    result = audit(constant(0.5), X, y, groups=np.arange(60) // 2, n_null=7, seed=3, alpha=0.1)
    saved = json.loads(json.dumps(result.to_dict()))
    assert set(saved["design"].pop("versions")) >= {"deadsalmon", "numpy", "scipy"}
    assert saved["verdict"] == result.verdict and len(saved["null_scores"]) == 7
    assert saved["design"] == {"rows": 60, "units": 30, "groups": "given", "groups_compared": False, "copies_compared": True, "strata": False,
                               "order": False, "chance": "number", "n_null": 7, "alpha": 0.1, "seed": 3, "commonest": 0.5, "sorted": False, "averaged": None, "baseline": None}
    assert saved["deadsalmon"] and saved["above_chance"] is False


def test_the_sentence_for_a_paper_names_the_design_and_the_numbers():
    text = audit(constant(0.5), X, y, groups=np.arange(60) // 2, n_null=7).methods()
    assert "7 times" in text and "30 groups" in text and "0.500" in text and "deadsalmon" in text
    assert "within strata" in audit(constant(0.5), X, y, strata=np.arange(60) % 2, check_groups=False).methods()


def test_a_cleared_pipeline_with_signal_is_told_that_a_batch_can_cause_it():
    said = lambda real, **options: " ".join(audit(scores(real, *np.linspace(0.45, 0.55, 20)), X, y, **options).reasons())  # noqa: E731
    assert "`strata`" in said(0.8, check_groups=False)
    assert "`strata`" not in said(0.5, check_groups=False)
    assert "`strata`" not in said(0.8, strata=np.arange(60) % 2, check_groups=False)


def test_a_cleared_pipeline_is_told_that_its_groups_are_trusted():
    assert "two names" in " ".join(audit(scores(0.5, *np.linspace(0.45, 0.55, 20)), X, y, groups=np.arange(60) // 2).reasons())


def test_a_score_that_never_changes_clears_nothing():
    result = audit(constant(0.5), X, y, check_groups=False)
    assert result.verdict == "cannot tell" and "did not change" in result.reasons()[0]


@pytest.mark.parametrize("labels, groups, strata, ways", [
    ([0, 0, 1, 1], None, None, 6), ([0, 0, 0, 1, 1, 1], None, None, 20), ([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3], None, 6),
    ([0, 1, 0, 1, 1], None, [0, 0, 1, 1, 1], 6), ([1.5, 2.5, 3.5], None, None, 6),
])
def test_the_ways_to_hand_out_labels_are_counted_exactly(labels, groups, strata, ways):
    from deadsalmon.core import _arrangements

    assert _arrangements(np.array(labels), groups, strata) == pytest.approx(ways)


def test_the_baseline_makes_random_folds_from_groups_of_unequal_size():
    from sklearn.linear_model import LogisticRegression

    size = np.arange(1, 21)
    person = np.repeat(np.arange(20), size)
    baseline, together, labels = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person), 0, (person % 2)
    for i in range(300):
        fold = baseline._folds(shuffle_labels(labels, i, groups=person), balance=True)
        assert all(len(np.unique(fold[person == name])) == 1 for name in range(20))
        together += fold[person == 19][0] == fold[person == 18][0]
    assert 0.04 < together / 300 < 0.25  # scikit-learn's own group folds never put the two largest together


def test_the_baseline_needs_as_many_groups_as_folds():
    from sklearn.linear_model import Ridge

    with pytest.raises(ValueError, match="5 folds from 3 groups"):
        trusted_cv(Ridge(), scoring="r2", groups=np.arange(60) % 3)(X, y)


def test_the_same_seed_gives_the_same_labels_for_ever():
    """The benchmark depends on these. Never change the expected values."""
    first = lambda: np.random.default_rng(0)  # noqa: E731
    rows, person = np.arange(13), np.repeat(np.arange(6), [2, 3, 1, 2, 3, 2])
    site = np.array([0, 0, 0, 1, 1, 1])
    days = np.arange(25)
    assert shuffle_labels(rows, first()).tolist() == [10, 2, 7, 4, 5, 12, 0, 3, 6, 9, 11, 8, 1]
    assert shuffle_labels(person * 10, first(), groups=person).tolist() == [30, 30, 20, 20, 20, 50, 40, 40, 0, 0, 0, 10, 10]
    assert shuffle_labels(rows, first(), strata=(rows > 5).astype(int)).tolist() == [3, 2, 5, 4, 0, 1, 10, 11, 7, 8, 6, 9, 12]
    assert shuffle_labels(person * 10, first(), groups=person, strata=site[person]).tolist() == [20, 20, 0, 0, 0, 10, 50, 50, 40, 40, 40, 30, 30]
    assert shuffle_labels(rows, first(), order=-rows).tolist() == [10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert shuffle_labels(days, first(), groups=(days >= 12).astype(int), order=days).tolist() == [3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 17, 18, 19, 20, 21, 22, 23, 24, 12, 13, 14, 15, 16]


def test_a_seed_can_be_given_as_a_number():
    assert np.array_equal(shuffle_labels(y, 0), shuffle_labels(y, np.random.default_rng(0)))


@pytest.mark.parametrize("scoring", ["f1", "r2"])
def test_the_ready_made_baseline_keeps_individuals_together_and_changes_its_folds(scoring):
    from sklearn.linear_model import LogisticRegression, Ridge

    person = np.repeat(np.arange(20), 3)
    outcome = (person % 2) if scoring == "f1" else np.random.default_rng(1).normal(size=20)[person]
    seen = []

    class Spy(LogisticRegression if scoring == "f1" else Ridge):
        def fit(self, X, y):
            seen.append(frozenset(X[:, 0].astype(int)))
            return super().fit(X, y)

    table = np.column_stack([person, X])
    baseline = trusted_cv(Spy(), scoring=scoring, groups=person)
    first = baseline(table, outcome)
    assert first == baseline(table, outcome)  # the same labels give the same folds, in any process
    baseline(table, shuffle_labels(outcome, 1, groups=person))
    assert len(seen) == 15 and all(len(train) == 16 for train in seen)  # 4 of 20 people are left out as a whole
    assert set(seen[:5]) != set(seen[10:])


def test_the_ready_made_baseline_works_as_chance_and_in_other_processes():
    import pickle

    from sklearn.linear_model import Ridge

    person = np.repeat(np.arange(20), 3)
    age = np.random.default_rng(1).normal(size=20)[person]
    baseline = pickle.loads(pickle.dumps(trusted_cv(Ridge(), scoring="r2", groups=person)))
    result = audit(trusted_cv(Ridge(), scoring="r2", groups=person, seed=1), X, age, groups=person, chance=baseline)
    assert result.verdict == "no inflation found"


def test_the_ready_made_baseline_refuses_what_it_cannot_split():
    from sklearn.linear_model import Ridge

    with pytest.raises(ValueError, match="folds"):
        trusted_cv(Ridge(), scoring="r2", folds=1)
    with pytest.raises(TypeError, match="scikit-learn model"):
        trusted_cv(lambda X, y: 0, scoring="r2")
