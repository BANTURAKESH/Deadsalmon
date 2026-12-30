import warnings

import numpy as np
import pytest
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, make_scorer, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline

from deadsalmon import audit, trusted_cv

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


# Scores that mean nothing for a fold whose outcomes are all the same, as when one person is left out at a time

LEFT_OUT = np.repeat(np.arange(24), 4)
AGE = np.repeat(np.random.default_rng(3).integers(40, 70, 24), 4)
ILL = np.repeat(np.random.default_rng(4).permutation(np.tile([0, 1], 12)), 4)
MEASURED = np.random.default_rng(5).normal(size=(96, 20))


def one_out(model, scoring, y, X=MEASURED):
    return scoring(y, cross_val_predict(model, X, y, groups=LEFT_OUT, cv=LeaveOneGroupOut()))


@pytest.mark.parametrize("model, y, scoring", [
    (Ridge(), AGE, "r2"), (Ridge(), AGE + 0.1, "r2"), (Ridge(), AGE, "explained_variance"), (Ridge(), AGE, make_scorer(r2_score)),
    (Ridge(), np.column_stack([AGE, np.arange(96)]), "r2"), *[(LogisticRegression(), ILL, name) for name in
    ("f1", "f1_macro", "precision", "recall", "average_precision", "balanced_accuracy", "matthews_corrcoef", "jaccard")]],
    ids=["r2", "r2 of fractions", "explained_variance", "own r2", "r2 of two outcomes", "f1", "f1_macro", "precision", "recall", "average_precision",
         "balanced_accuracy", "matthews_corrcoef", "jaccard"])
def test_a_score_that_needs_different_outcomes_in_each_fold_is_refused_without_them(model, y, scoring):
    with pytest.raises(ValueError, match="24 of the 24 folds.*all the same.*pooled=True"):
        trusted_cv(model, scoring=scoring, groups=LEFT_OUT, folds=24)(MEASURED, y)


@pytest.mark.parametrize("model, y, scoring", [
    (Ridge(), AGE, "neg_mean_absolute_error"), (LogisticRegression(), ILL, "accuracy"), (LogisticRegression(), ILL, "f1_micro"),
    (LogisticRegression(), ILL, "neg_brier_score"), (LogisticRegression(), ILL, "recall_weighted"), (Ridge(), AGE, lambda model, X, y: -abs(model.predict(X) - y).max())],
    ids=["error", "accuracy", "f1_micro", "Brier score", "weighted recall, which is accuracy", "own scorer"])
def test_a_score_that_every_fold_has_is_averaged_when_one_person_is_left_out(model, y, scoring):
    assert np.isfinite(trusted_cv(model, scoring=scoring, groups=LEFT_OUT, folds=24)(MEASURED, y))


def test_one_fold_without_a_case_does_not_stop_an_f1_that_is_averaged_over_five():
    """The analysis has such folds too, and averages them in the same way."""
    rare = np.repeat(np.arange(24) < 4, 4).astype(int)
    assert 0 <= trusted_cv(LogisticRegression(), scoring="f1", groups=LEFT_OUT)(MEASURED, rare) < 1


def mostly(value):
    """16 people with the same outcome and 8 with others. With 8 folds of 3 people, a few folds hold only the first kind."""
    return np.repeat(np.r_[np.full(16, value), np.arange(1.0, 9)], 4)


def test_r2_is_averaged_if_it_is_zero_in_a_few_folds_and_refused_if_rounding_decides_it():
    """R2 of equal outcomes is 0 if their mean is exact, as for whole numbers. Otherwise it can be -1e30, and one such fold decides the average."""
    seed = next(seed for seed in range(200) if equal_folds(mostly(0), 8, seed) == 1)
    assert -100 < trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=8, seed=seed)(MEASURED, mostly(0)) < 1
    seed = next(seed for seed in range(200) if equal_folds(mostly(0.1), 8, seed) == 1)
    with pytest.raises(ValueError, match="in 1 of the 8 folds"):
        trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=8, seed=seed)(MEASURED, mostly(0.1))


def equal_folds(y, folds, seed):
    fold = trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=folds, seed=seed)._folds(y, False)
    return sum(len(np.unique(y[fold == i])) == 1 for i in range(folds))


def test_r2_of_two_outcomes_is_refused_if_only_the_second_never_changes_in_a_fold():
    with pytest.raises(ValueError, match="24 of the 24 folds"):
        trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=24)(MEASURED, np.column_stack([np.arange(96), AGE]))


@pytest.mark.parametrize("cases, folds, refused", [(4, 5, False), (7, 12, True)])
def test_the_average_over_all_shuffles_decides_whether_f1_is_refused(cases, folds, refused):
    """Not a single one of them: with many shuffles, one always has more folds without a case, and a sound analysis would stop by bad luck."""
    y, person = np.repeat(np.arange(40) < cases, 2).astype(int), np.repeat(np.arange(40), 2)
    X = np.random.default_rng(1).normal(size=(80, 4))
    trusted = trusted_cv(LogisticRegression(), scoring="f1", groups=person, folds=folds, balanced=False)
    rng = np.random.default_rng(2)
    shuffled = [np.repeat(rng.permutation(y[::2]), 2) for _ in range(60)]
    empty = [sum(len(np.unique(each[test])) == 1 for _, test in trusted._deal(each)) for each in shuffled]
    assert min(empty) <= folds / 2 < max(empty) and (np.mean(empty) > folds / 2) == refused
    if refused:
        with pytest.raises(ValueError, match="in 5.% of the folds of the baseline, on average over the shuffles, .*pooled=True"):
            audit(lambda X, y: 0.0, X, y, groups=person, chance=trusted, n_null=60)
    else:
        assert audit(lambda X, y: trusted(X, y), X, y, groups=person, chance=trusted, n_null=60).verdict != "inflated"


@pytest.mark.parametrize("scoring", ["r2", make_scorer(r2_score)])
def test_a_baseline_that_cannot_score_its_folds_says_so_before_your_analysis_runs(scoring):
    """The folds change with the outcomes, so the first ones can be fine and later ones not."""
    runs = []
    with pytest.raises(ValueError, match="all the same.*pooled=True"):
        audit(lambda X, y: runs.append(1) or 0.0, MEASURED, mostly(0.1), groups=LEFT_OUT, n_null=100, chance=trusted_cv(Ridge(), scoring=scoring, groups=LEFT_OUT, folds=8))
    assert not runs


def test_the_refusal_says_that_it_comes_from_shuffled_outcomes():
    with pytest.raises(ValueError, match="on shuffle 1 of 20, in 24 of the 24 folds"):
        audit(lambda X, y: 0.0, MEASURED, AGE, groups=LEFT_OUT, chance=trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=24))


def test_the_refusal_is_not_blamed_on_the_kind_of_table():
    with pytest.raises(ValueError, match="^in 24 of the 24 folds"):
        trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=24)({"table": MEASURED}, AGE)


def test_r2_and_f1_of_all_predictions_together_get_the_right_verdict_with_a_pooled_baseline():
    choose = SelectKBest(f_regression, k=7)
    inside = make_pipeline(choose, Ridge())
    trusted = trusted_cv(inside, scoring="r2", groups=LEFT_OUT, folds=24, pooled=True)
    assert audit(lambda X, y: one_out(Ridge(), r2_score, y, choose.fit_transform(X, y)), MEASURED, AGE, groups=LEFT_OUT, chance=trusted).verdict == "inflated"
    assert audit(lambda X, y: one_out(inside, r2_score, y), MEASURED, AGE, groups=LEFT_OUT, chance=trusted).verdict == "no inflation found"
    trusted = trusted_cv(LogisticRegression(), scoring="f1", groups=LEFT_OUT, folds=24, pooled=True)
    assert audit(lambda X, y: one_out(LogisticRegression(), f1_score, y), MEASURED, ILL, groups=LEFT_OUT, chance=trusted).verdict == "no inflation found"


POOLS = "predictions of all folds together"


def test_an_answer_against_an_averaged_baseline_says_what_a_pooled_score_needs():
    """A sound R2 of all predictions together lies above the average of the folds, so it looks inflated."""
    y = np.random.default_rng(6).normal(size=96)
    model = make_pipeline(SelectKBest(f_regression, k=8), Ridge())
    folds = np.random.default_rng(7)

    def sound(X, y):
        return r2_score(y, cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=int(folds.integers(10**6)))))

    def answer(**how):
        return audit(sound, MEASURED, y, n_null=40, check_groups=False, chance=trusted_cv(model, scoring="r2", balanced=False, **how))

    assert answer().verdict == "inflated"
    assert POOLS in str(answer()) and "pooled=True" in str(answer())
    assert "need balanced=False" not in str(answer())  # it has that already
    assert answer(pooled=True).verdict == "no inflation found"
    assert "pass pooled=True" not in str(answer(pooled=True))


def test_a_clean_answer_against_an_averaged_baseline_says_that_it_trusts_the_averaging():
    average = trusted_cv(LogisticRegression(), scoring="average_precision", groups=LEFT_OUT, seed=1)
    clean = audit(average, MEASURED, ILL, groups=LEFT_OUT, chance=trusted_cv(LogisticRegression(), scoring="average_precision", groups=LEFT_OUT))
    assert clean.verdict == "no inflation found"
    assert "pooled=True" not in str(clean)  # both are a trusted_cv that averages, so there is nothing to ask
    own = audit(lambda X, y: average(X, y), MEASURED, ILL, groups=LEFT_OUT, chance=trusted_cv(LogisticRegression(), scoring="average_precision", groups=LEFT_OUT))
    assert POOLS in str(own) and "pooled=True" in str(own)


def test_a_baseline_far_below_the_analysis_is_named_before_a_leak():
    """The mean R2 of tiny folds can be -200, and then every sound R2 of all predictions together looks inflated."""
    visits = AGE + np.random.default_rng(8).normal(size=96) / 3
    answer = str(audit(lambda X, y: one_out(Ridge(), r2_score, y), MEASURED, visits, strata=LEFT_OUT, check_groups=False,
                       chance=trusted_cv(Ridge(), scoring="r2", groups=LEFT_OUT, folds=24)))
    assert answer.startswith("inflated") or "inflated" in answer.splitlines()[0]
    assert -1 < answer.find("pooled=True") < answer.find("Look first for") and answer.count("pooled=True") == 1


def test_a_leak_in_an_error_is_not_explained_away_by_r2():
    """Negative errors can lie below -1 too, and there a baseline below the analysis means a leak."""
    y = np.random.default_rng(9).normal(size=96)
    trusted = trusted_cv(Ridge(), scoring="neg_mean_squared_error")
    answer = str(audit(lambda X, y: trusted(X, y) + 0.8, MEASURED, y, chance=trusted, check_groups=False))
    assert "inflated" in answer and "R2" not in answer


def test_an_answer_below_chance_says_what_a_pooled_score_needs():
    average = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=LEFT_OUT)
    low = audit(lambda X, y: average(X, y) - 0.2, MEASURED, ILL, groups=LEFT_OUT, chance=average)
    assert low.below_chance and "pooled=True" in str(low)


def test_a_score_that_is_no_number_is_also_explained_by_folds_with_one_class():
    with pytest.raises(ValueError, match="Missing values or text in X can cause this, and so can a fold with one class.*pooled=True"):
        audit(lambda X, y: np.nan, MEASURED, ILL, groups=LEFT_OUT, chance=0.5)
