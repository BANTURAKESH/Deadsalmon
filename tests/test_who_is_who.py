"""The verdict only clears or accuses a pipeline when the audit could have told the difference."""

import warnings
from functools import partial

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from deadsalmon import AuditResult, audit, shuffle_labels

audit = partial(audit, chance=0.5)  # the scores here are AUCs, or stand for one

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
MODEL = LogisticRegression(max_iter=300)
PERSON = np.repeat(np.arange(40), 4)


def folds(y, kind=StratifiedKFold):
    """New folds for every shuffle, but the same ones each time the tests run."""
    return kind(5, shuffle=True, random_state=int(np.dot(np.unique(y, return_inverse=True)[1], np.arange(len(y))) % 2**31))


def scored(scoring, model=MODEL, kind=StratifiedKFold):
    return lambda X, y: cross_val_score(model, X, y, cv=folds(y, kind), scoring=scoring).mean()


def noise(seed, rows=200, features=10):
    return np.random.default_rng([5, seed]).normal(size=(rows, features))


def verdicts(make, tables=10):
    return [make(seed).verdict for seed in range(tables)]


def patients(seed, likeness, features=500):
    rng = np.random.default_rng([6, seed])
    return likeness * rng.normal(size=(40, features))[PERSON] + rng.normal(size=(160, features))


def test_repeats_too_weak_to_notice_are_never_cleared_without_ids():
    results = [audit(scored("roc_auc"), patients(seed, 0.4), PERSON % 2) for seed in range(5)]
    doubtful = [result for result in results if result.verdict == "cannot tell"]
    assert len(doubtful) >= 4  # shuffling single rows flags about 1 in 20 by chance
    assert "no inflation found" not in {result.verdict for result in results}
    assert "`groups`" in str(doubtful[0]) and "cannot be ruled out" not in str(doubtful[0])
    assert audit(scored("roc_auc"), patients(0, 0.4), PERSON % 2, groups=PERSON).verdict == "inflated"


def test_rows_that_the_user_calls_independent_can_be_cleared():
    result = audit(scored("roc_auc"), noise(0), np.arange(200) % 2, check_groups=False)
    assert result.verdict == "no inflation found" and not result.may_miss_repeats


def test_a_date_without_an_id_does_not_clear_a_pipeline():
    X, y = patients(0, 2, 100), PERSON % 2
    date = np.random.default_rng(0).permutation(160)
    nearest = scored("roc_auc", KNeighborsClassifier(1))
    assert audit(nearest, X, y, order=date).verdict == "cannot tell"
    assert audit(nearest, X, y, groups=PERSON).verdict == "inflated"


def risks(seed, spread):
    """40 people followed for 25 days. One feature shows how often each person has the outcome."""
    rng = np.random.default_rng([7, seed])
    person, risk = np.repeat(np.arange(40), 25), spread * rng.normal(size=40)
    y = (rng.random(1000) < 1 / (1 + np.exp(-risk[person]))).astype(int)
    return np.c_[risk[person] + 0.5 * rng.normal(size=1000), rng.normal(size=(1000, 4))], y, person, np.tile(np.arange(25), 40)


@pytest.mark.parametrize("spread", [0.5, 1.0])
def test_people_who_differ_in_how_often_they_have_the_outcome_are_not_called_a_leak(spread):
    X, y, person, day = risks(0, spread)
    result = audit(lambda X, y: cross_val_score(MODEL, X, y, groups=person, cv=GroupKFold(5), scoring="roc_auc").mean(),
                   X, y, groups=person, order=day)
    assert result.flagged and result.may_show_signal and result.verdict == "cannot tell"
    assert "real signal" in str(result) and "p = " in str(result)


def test_a_leak_between_neighbouring_days_is_still_called_one():
    rng = np.random.default_rng(0)
    person, day = np.repeat(np.arange(20), 60), np.tile(np.arange(60), 20)
    y = np.concatenate([np.roll(np.arange(60) // 10 % 2, rng.integers(60)) for _ in range(20)])  # the same share for everyone
    X = np.concatenate([np.cumsum(rng.normal(size=(60, 8)), axis=0) for _ in range(20)])
    nearest = scored("roc_auc", KNeighborsClassifier(1))
    assert audit(nearest, X, y, groups=person, order=day).inflation > 0.2


def test_a_periodic_outcome_with_real_signal_is_not_called_a_leak():
    rng = np.random.default_rng(0)
    y = np.arange(480) % 24 // 12
    X = rng.normal(size=(480, 5)) + 1.5 * y[:, None] * (np.arange(5) == 0)
    result = audit(lambda X, y: cross_val_score(MODEL, X, y, cv=KFold(5), scoring="roc_auc").mean(), X, y, order=np.arange(480))
    assert result.flagged and result.verdict == "cannot tell"


def test_two_very_different_classes_guessed_to_be_two_people_are_not_called_a_leak():
    X, y = noise(0, 40, 500), np.arange(40) % 2
    X[:, :400] += 3 * y[:, None] * np.random.default_rng(0).choice([-1, 1], 400)
    result = audit(scored("roc_auc"), X, y, groups="inferred")
    assert result.flagged and result.verdict == "cannot tell"


def trusted(scoring, seed=0):
    """Keeps every person in one fold. Renaming the people makes new folds on every call, balanced in older scikit-learn too."""
    rng = np.random.default_rng(seed)
    return lambda X, y: cross_val_score(
        MODEL, X, y, groups=rng.permutation(40)[PERSON], cv=StratifiedGroupKFold(5), scoring=scoring).mean()


RARE = (np.arange(40) % 10 < 3).astype(int)[PERSON]


@pytest.mark.parametrize("scoring", ["f1", "f1_macro", "average_precision", "accuracy", "roc_auc", "matthews_corrcoef"])
def test_a_trusted_cross_validation_is_a_baseline_that_passes_sound_pipelines(scoring):
    def one(seed):
        return audit(trusted(scoring, [8, seed]), patients(seed, 0.5, 20), RARE, groups=PERSON, chance=trusted(scoring))

    assert verdicts(one).count("inflated") <= 2


def test_a_dummy_baseline_is_wrong_for_f1():
    result = audit(scored("f1"), noise(0), np.arange(200) % 2, chance=scored("f1", DummyClassifier()), check_groups=False)
    assert result.verdict == "inflated"  # and that is why the documentation advises against it


def test_a_trusted_baseline_finds_a_leak_in_accuracy_that_a_dummy_hides():
    def caught(baseline):
        return sum(audit(scored("accuracy"), patients(seed, 0.5, 100), RARE, groups=PERSON, chance=baseline).verdict == "inflated"
                   for seed in range(5))

    assert caught(trusted("accuracy")) >= 4 > caught(scored("accuracy", DummyClassifier()))


def test_a_pipeline_cannot_be_its_own_baseline():
    pipeline = scored("f1")
    with pytest.raises(ValueError, match="cancel out"):
        audit(pipeline, noise(0), np.arange(200) % 2, chance=pipeline, check_groups=False)
    result = audit(pipeline, noise(0), np.arange(200) % 2, chance=lambda X, y: pipeline(X, y), check_groups=False)
    assert result.verdict == "cannot tell" and "same scores as the baseline" in str(result)


@pytest.mark.parametrize("y", [np.arange(60) % 5, np.arange(60) * 0.7, np.stack([np.arange(60) % 2] * 2, axis=1)])
def test_only_an_outcome_with_two_values_has_a_default_chance_level(y):
    with pytest.raises(ValueError, match="no default"):
        audit(lambda X, y: 0.5, noise(0, 60), y, chance=None, check_groups=False)
    assert audit(lambda X, y: 0.5, noise(0, 60), y, chance=0.5, check_groups=False).chance == 0.5


def regression(y_error, seed=0):
    X, y = noise(seed, 100, 300), np.random.default_rng(seed).normal(size=100)

    def leaky(X, y):
        best = np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:10]
        return y_error * cross_val_score(LinearRegression(), X[:, best], y, cv=folds(y, KFold), scoring="neg_root_mean_squared_error").mean()

    return audit(leaky, X, y, chance=lambda X, y: y_error * -y.std(), check_groups=False)


def test_an_error_that_is_lower_when_better_is_not_cleared():
    assert regression(1).verdict == "inflated"
    with pytest.warns(UserWarning, match="negative"):
        assert regression(-1).verdict == "cannot tell"


def test_scores_clearly_below_chance_are_not_cleared():
    rng = np.random.default_rng(0)
    result = audit(lambda X, y: 0.4 + 0.01 * rng.normal(), noise(0), np.arange(200) % 2, check_groups=False)
    assert result.below_chance and result.verdict == "cannot tell" and "can hide a leak of about 0.10" in str(result)


def test_a_pipeline_that_ignores_the_shuffled_labels_is_told_so():
    result = audit(lambda X, y: 0.86, noise(0), np.arange(200) % 2, check_groups=False)
    assert result.flagged and result.verdict == "cannot tell" and "did not change" in str(result)


def test_a_perfect_score_on_every_shuffle_is_a_leak_with_a_hint():
    result = audit(lambda X, y: 1.0, noise(0), np.arange(200) % 2, check_groups=False)
    assert result.verdict == "inflated" and "did not change" in str(result)


def test_missing_labels_are_counted_and_nothing_is_said_about_groups():
    y = np.r_[np.arange(195) % 2, [np.nan] * 5]
    with pytest.raises(ValueError, match="5 rows have no label") as error:
        audit(lambda X, y: 0.5, noise(0), y, check_groups=False)
    assert "vary within a group" not in str(error.value)


def test_the_margin_is_met_by_the_average_and_not_by_the_lower_bound():
    result = AuditResult(0.7, np.array([0.55, 0.57]), 0.5, 0.51, min_inflation=0.05)
    assert result.flagged and result.verdict == "inflated"
    assert not AuditResult(0.7, np.array([0.55, 0.57]), 0.5, 0.49, min_inflation=0.05).flagged
    assert AuditResult(0.7, np.array([0.53, 0.55]), 0.5, 0.51, min_inflation=0.05).verdict == "slightly above chance"


def test_the_false_alarm_rate_is_right_even_with_five_shuffles():
    rng = np.random.default_rng(0)
    y = np.arange(60) % 2
    X = np.zeros((60, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flags = [audit(lambda X, y: rng.normal(0.5, 0.05), X, y, n_null=5, check_groups=False).flagged for _ in range(6000)]
    assert 0.043 < np.mean(flags) < 0.058


def hourly(seed, by_day, by_night):
    """60 days of hourly rows. An event is more likely by day, which the hour shows."""
    rng = np.random.default_rng([9, seed])
    hour = np.arange(1440) % 24
    return np.c_[np.eye(24)[hour], rng.normal(size=(1440, 3))], (rng.random(1440) < np.where(hour < 12, by_day, by_night)).astype(int)


def forecast(X, y):
    return cross_val_score(MODEL, X, y, cv=TimeSeriesSplit(5), scoring="roc_auc").mean()


def test_a_noisy_daily_cycle_is_not_called_a_leak():
    X, y = hourly(0, 0.35, 0.12)
    result = audit(forecast, X, y, order=np.arange(1440), check_groups=False)
    assert result.flagged and result.verdict == "cannot tell" and "a cross-validation you trust as `chance`" in str(result)


def test_a_trusted_forecast_as_chance_separates_a_cycle_from_a_leak():
    X, y = hourly(0, 0.35, 0.12)
    X = np.c_[X, np.random.default_rng(0).normal(size=(1440, 300))]

    def forecast_on(select):
        def score(X, y):
            columns = select(X, y)
            return cross_val_score(MODEL, X[:, columns], y, cv=TimeSeriesSplit(5), scoring="roc_auc").mean()
        return score

    everything_but_noise = forecast_on(lambda X, y: np.arange(27))
    sees_the_test_rows = forecast_on(lambda X, y: np.r_[np.arange(24), 24 + np.argsort(-np.abs(np.corrcoef(X[:, 24:].T, y)[-1, :-1]))[:20]])
    kept = {"order": np.arange(1440), "check_groups": False, "n_null": 8, "chance": everything_but_noise}
    assert audit(sees_the_test_rows, X, y, **kept).verdict == "inflated"
    assert audit(lambda X, y: forecast(X[:, :26], y), X, y, min_inflation=0.02, **kept).verdict != "inflated"


@pytest.mark.parametrize("slope", [0.0, 0.2])
def test_a_column_that_is_constant_for_each_person_is_not_called_a_leak(slope):
    def one(seed):
        rng = np.random.default_rng([10, seed])
        person, age = np.repeat(np.arange(20), 40), rng.normal(size=20)
        y = (rng.random(800) < 1 / (1 + np.exp(-slope * age[person]))).astype(int)
        X = np.c_[age[person], rng.normal(size=(800, 3))]
        return audit(scored("roc_auc", kind=lambda n, **how: KFold(n, **how)), X, y, groups=person, order=np.tile(np.arange(40), 20), n_null=10)

    assert "inflated" not in verdicts(one, 5)


def sites(seed, rates):
    rng = np.random.default_rng([11, seed])
    site = np.repeat(np.arange(4), 60)
    y = np.concatenate([rng.permutation(np.arange(60) < rate * 60) for rate in rates]).astype(int)
    return np.c_[np.eye(4)[site], rng.normal(size=(240, 100))], y, site


def test_strata_that_predict_the_outcome_are_not_called_a_leak():
    X, y, site = sites(0, [0.25, 0.4, 0.6, 0.75])
    result = audit(scored("roc_auc"), X, y, strata=site, check_groups=False)
    assert result.flagged and result.may_show_signal and result.verdict == "cannot tell" and "p = " in str(result)


def test_strata_with_equal_shares_cannot_explain_a_leak():
    X, y, site = sites(0, [0.5] * 4)

    def leaky(X, y):
        best = np.argsort(-np.abs(np.corrcoef(X[:, 4:].T, y)[-1, :-1]))[:10]
        return scored("roc_auc")(X[:, 4 + best], y)

    assert audit(leaky, X, y, strata=site, check_groups=False).verdict == "inflated"


def test_rounding_is_not_an_excess():
    y = np.repeat([0, 1, 2], [120, 40, 40])
    for seed in range(4):
        X = noise(seed) + 0.8 * np.eye(10)[y]
        model = make_pipeline(StandardScaler(), SVC(C=0.3))
        result = audit(lambda X, y: cross_val_score(model, X, y, cv=StratifiedKFold(10, shuffle=True), scoring="balanced_accuracy").mean(),
                       X, y, chance=1 / 3, check_groups=False)
        assert result.verdict != "inflated" or result.inflation > 1e-6
    third = np.mean([1 / 3] * 10)
    assert third > 1 / 3
    exact = audit(lambda X, y: third, noise(0), y, chance=1 / 3, check_groups=False)
    assert not exact.flagged and exact.verdict == "cannot tell"  # a score that never changes clears nothing
    below = audit(lambda X, y: 0.1 + 0.2, noise(0), y, chance=0.30000000000000010, check_groups=False)
    assert not below.below_chance and below.p_value == 1


def with_new_folds(rng, labels=None):
    """A sound cross-validation with other folds on every call. With `labels`, it uses those and not the ones it is given."""
    def score(X, y):
        y = y if labels is None else labels
        return cross_val_score(MODEL, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9))), scoring="roc_auc").mean()

    return score


def test_a_real_score_no_better_than_shuffled_ones_asks_whether_the_labels_are_used():
    y = np.arange(200) % 2
    X = noise(0) + 0.7 * y[:, None] * (np.arange(10) == 0)
    result = audit(with_new_folds(np.random.default_rng(0), labels=y), X, y, check_groups=False)
    assert result.flagged and "Does the pipeline use the y it is given" in str(result)
    clear = AuditResult(0.9, np.array([0.6, 0.62, 0.61]), 0.5, 0.59)
    assert clear.verdict == "inflated" and "Does the pipeline" not in str(clear)


@pytest.mark.parametrize("seed", [1, 6, 11])
def test_a_leak_scored_with_r2_is_not_excused(seed):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(63, 1000)), rng.normal(5, 1, size=63)
    pick, cv = SelectKBest(f_regression, k=10), KFold(5, shuffle=True, random_state=0)
    leaky = lambda X, y: cross_val_score(Ridge(), pick.fit_transform(X, y), y, cv=cv, scoring="r2").mean()  # noqa: E731
    sound = lambda X, y: cross_val_score(make_pipeline(pick, Ridge()), X, y, cv=cv, scoring="r2").mean()  # noqa: E731
    assert audit(leaky, X, y, chance=sound, check_groups=False).verdict == "inflated"


def test_the_pipeline_only_ever_sees_shuffled_labels_with_every_class():
    seen = []
    audit(lambda X, y: seen.append(len(np.unique(y))) or 0.8 + 0.01 * y[:9].mean(), noise(0), np.arange(200) % 2, n_null=5, check_groups=False)
    assert seen == [2] * 6


@pytest.mark.parametrize("unit", [1, 1e-5, 1e-9])
def test_the_unit_of_the_outcome_does_not_change_the_answer(unit):
    rng = np.random.default_rng(0)
    X, noise_y = rng.normal(size=(60, 500)), rng.normal(size=60) * unit
    pick, cv = SelectKBest(f_regression, k=10), KFold(5, shuffle=True, random_state=0)
    score = {"cv": cv, "scoring": "neg_mean_squared_error"}
    leaky = lambda X, y: cross_val_score(Ridge(), pick.fit_transform(X, y), y, **score).mean()  # noqa: E731
    sound = lambda X, y: cross_val_score(make_pipeline(pick, Ridge()), X, y, **score).mean()  # noqa: E731
    assert audit(leaky, X, noise_y, chance=sound, check_groups=False).verdict == "inflated"
    signal = (X[:, 0] + 0.2 * rng.normal(size=60)) * unit
    simple = lambda X, y: cross_val_score(Ridge(), X[:, :5], y, **score).mean()  # noqa: E731
    assert audit(simple, X, signal, chance=lambda X, y: -y.var(), check_groups=False).p_value < 0.05


def test_strata_are_compared_by_individual_and_not_by_row():
    people = [(5, 1, 0)] * 8 + [(1, 0, 0)] * 40 + [(1, 1, 1)] * 40 + [(1, 0, 1)] * 40  # samples, outcome, site
    person = np.repeat(np.arange(len(people)), [each[0] for each in people])
    y, site = np.array(people)[person, 1], np.array(people)[person, 2]
    X = np.random.default_rng(0).normal(size=(len(y), 5)) + 2 * site[:, None] * (np.arange(5) == 0)
    sound = lambda X, y: cross_val_score(  # noqa: E731
        MODEL, X, y, groups=person, cv=StratifiedGroupKFold(5), scoring="roc_auc").mean()
    result = audit(sound, X, y, groups=person, strata=site)
    assert result.flagged and result.verdict == "cannot tell"


def test_strata_and_outcomes_can_be_text():
    """Older numpy cannot look for unique rows in a table of text."""
    site, y = np.array(["north", "south"], dtype=object)[PERSON % 2], np.array(["ill", "well"], dtype=object)[PERSON // 2 % 2]
    assert not audit(lambda X, y: 0.5, noise(0, 160), y, groups=PERSON, strata=site).may_show_signal
    assert audit(lambda X, y: 0.5, noise(0, 160), y, groups=PERSON, strata=np.where(PERSON < 25, "a", "b").astype(object)).may_show_signal


def test_a_fold_with_one_class_is_explained_for_older_scikit_learn_too():
    scores = iter([0.5, np.nan, 0.5])
    with pytest.raises(ValueError, match="StratifiedGroupKFold.*without shuffle=True before scikit-learn 1.8"):
        audit(lambda X, y: next(scores), noise(0), np.arange(200) % 2, n_null=2, check_groups=False)


def test_one_wild_baseline_score_does_not_clear_a_leak():
    draws = iter([*[0.0] * 19, -900.0])
    rng = np.random.default_rng(0)
    result = audit(lambda X, y: 0.8 + 0.01 * rng.normal(), noise(0), np.arange(200) % 2, chance=lambda X, y: next(draws) + rng.normal(0, 0.01),
                   check_groups=False)
    assert not result.flagged and result.verdict == "cannot tell" and "in 20 of 20 shuffles" in str(result)


def test_the_message_does_not_offer_a_fixed_level_for_scores_that_have_none():
    with pytest.raises(ValueError, match="cross-validation you trust") as error:
        audit(lambda X, y: 0.5, noise(0, 60), np.arange(60) * 0.7, chance=None, check_groups=False)
    assert "Pass 0" not in str(error.value) and "R2" in str(error.value)


def test_scores_a_little_below_chance_do_not_claim_that_nothing_is_hidden():
    result = AuditResult(0.5, np.array([0.45, 0.47]), 0.5, 0.445)
    assert result.verdict == "cannot tell"
    assert "+0.000" not in str(result) and "about 0.040 below chance, which can hide a leak of about that size" in str(result)


def test_before_and_after_designs_are_told_what_to_pass():
    person, after = np.repeat(np.arange(60), 2), np.tile([0, 1], 60)
    with pytest.raises(ValueError, match="pass the individual as `strata`, with check_groups=False"):
        audit(lambda X, y: 0.5, noise(0, 120), after, groups=person)
    doubtful = audit(lambda X, y: 0.5, noise(0, 120), after, strata=person)
    assert doubtful.verdict == "cannot tell" and "or the strata are the individuals" in str(doubtful)
    around = np.random.default_rng(0)

    def sound(X, y):
        return around.normal(0.5, 0.05)

    assert audit(sound, noise(0, 120), after, strata=person, check_groups=False).verdict == "cannot tell"
    assert audit(sound, noise(0, 120), after, strata=person, check_groups=False, chance=partial(sound)).verdict == "no inflation found"


def test_an_outcome_table_with_one_column_says_so():
    with pytest.raises(ValueError, match=r"shape \(60, 1\).*one column"):
        audit(lambda X, y: 0.5, noise(0, 60), (np.arange(60) % 2)[:, None], check_groups=False)


def test_ids_of_mixed_types_and_text_tables_get_clear_errors():
    mixed = np.array([f"p{i // 2}" for i in range(60)], dtype=object)
    mixed[:2] = 3
    with pytest.raises(ValueError, match="groups mixes text and numbers"):
        audit(lambda X, y: 0.5, noise(0, 60), np.arange(60) // 2 % 2, groups=mixed)
    text = noise(0, 60).astype(object)
    text[:, 0] = "m"
    with pytest.raises(ValueError, match="needs numeric columns"):
        audit(lambda X, y: 0.5, text, np.arange(60) % 2, groups="inferred")


@pytest.mark.parametrize("written, sorts", [
    ("%Y-%m-%d", True), ("%Y-%m-%dT%H:%M", True), ("%Y-%m", True), ("%Y-%m-%d %H:%M:%S+00:00", True), ("%Y-%m-%d %I:%M %p", False), ("%d/%m/%Y", False), ("%Y-%-m-%-d", False), ("%j", False)])
def test_dates_as_text_must_sort_in_the_order_of_time(written, sorts):
    days = np.arange("2024-01-01", "2024-03-01", dtype="datetime64[D]")
    order = np.array([day.strftime(written) for day in days.tolist()], dtype=object)
    y = np.arange(len(days)) // 10 % 2
    if sorts:
        shuffle_labels(y, np.random.default_rng(0), order=order)
    else:
        with pytest.raises(ValueError, match="order holds text"):
            shuffle_labels(y, np.random.default_rng(0), order=order)
    shuffle_labels(y, np.random.default_rng(0), order=days)
