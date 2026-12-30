import numpy as np
import pytest

from deadsalmon import check_future

n = 200
rng = np.random.default_rng(0)
slow = np.cumsum(rng.normal(size=(n, 3)), axis=0)
y = (np.cumsum(rng.normal(size=n)) > 0).astype(int)
time = np.arange(n)


@pytest.fixture(autouse=True)
def the_same_numbers_in_any_order_of_the_tests():
    global rng
    rng = np.random.default_rng(1)


def nearest(X, y, allowed):
    """Predicts each row from the 5 most similar rows that it may use."""
    guess = np.full(len(y), np.nan)
    for i in range(50, len(y)):
        rows = allowed(i)
        guess[i] = y[rows[np.argsort(((X[rows] - X[i]) ** 2).sum(axis=1))[:5]]].mean()
    return guess


def past_only(X, y):
    return nearest(X, y, lambda i: np.arange(i))


def everything(X, y):
    return nearest(X, y, lambda i: np.delete(np.arange(len(y)), i))


def test_a_forecast_that_learns_from_later_rows_is_found_and_one_that_does_not_is_never_cleared():
    leaky, sound = check_future(everything, slow, y, order=time), check_future(past_only, slow, y, order=time)
    assert leaky.uses_future and str(leaky).startswith("uses the future")
    assert not sound.uses_future and str(sound).startswith("cannot tell") and "does not clear" in str(sound)


def test_the_rows_may_come_in_any_order_and_the_outcome_may_be_a_number():
    mixed = rng.permutation(n)
    back = np.argsort(mixed)
    found = check_future(lambda X, y: everything(X[back], y[back])[mixed], slow[mixed], np.arange(n)[mixed] * 0.5, order=time[mixed])
    assert found.uses_future


def test_the_last_row_of_one_series_is_not_followed_by_the_first_of_another():
    seen = []

    def next_label_of_another_series(X, y):
        seen.append(y)
        return np.where(np.arange(n) % 10 == 9, np.roll(y, -1), 0.5)  # right only at the ends of series of 10

    assert not check_future(next_label_of_another_series, slow, y, order=time, groups=time // 10).uses_future
    assert check_future(lambda X, y: np.roll(y, -1), slow, y, order=time, groups=time // 10).uses_future
    assert len(seen) > 20 and all(sorted(labels) == sorted(y) for labels in seen)


def test_rows_at_the_same_time_are_not_later():
    assert not check_future(lambda X, y: np.where(time % 2 == 0, np.roll(y, -1), 0.5), slow, y, order=time // 2, steps=1).uses_future


def test_a_forecast_that_never_changes_shows_nothing():
    assert not check_future(lambda X, y: np.ones(n), slow, y, order=time).uses_future


@pytest.mark.parametrize("forecast, options, advice", [
    (lambda X, y: 0.7, {}, "one prediction per row"), (lambda X, y: np.full(n, np.nan), {}, "fewer than 10 predictions"),
    (past_only, dict(n_null=1), "at least 2"), (past_only, dict(n_null=2.5), "whole number"), (past_only, dict(steps=0), "steps"),
    (past_only, dict(alpha=5), "alpha"), (past_only, dict(alpha=0), "alpha"), (past_only, dict(X=slow[:30]), "X has 30 rows"), (past_only, dict(order=time[:5]), "one value per row"),
])
def test_what_cannot_be_checked_is_refused(forecast, options, advice):
    with pytest.raises(ValueError, match=advice):
        check_future(forecast, y=y, **{"X": slow, "order": time, **options})


def test_a_forecast_that_is_not_a_function_is_explained():
    with pytest.raises(TypeError, match="function of"):
        check_future(np.zeros(n), slow, y, order=time)


def learns_the_share(X, y, rows, noise=None):
    """Every prediction is the share of cases among some rows, so it says nothing about the row that comes next."""
    return np.full(len(y), y[rows].mean()) + (0 if noise is None else noise.normal(size=len(y)))


def test_a_change_of_later_labels_shows_a_leak_that_does_not_follow_the_next_labels():
    late = np.arange(120, 160)
    found = check_future(lambda X, y: learns_the_share(X, y, late), slow, y, order=time)
    assert found.moved > 0 and found.uses_future and "changed when only the labels of later rows did" in str(found)
    past = check_future(lambda X, y: np.where(time < 50, np.nan, learns_the_share(X, y, np.arange(50))), slow, y, order=time)
    assert past.moved == 0 and not past.uses_future


def test_a_forecast_with_changing_random_numbers_is_judged_by_the_next_labels_only():
    noise, late = np.random.default_rng(0), np.arange(120, 160)
    found = check_future(lambda X, y: learns_the_share(X, y, late, noise), slow, y, order=time)
    assert found.moved is None and not found.uses_future and "Fix its random numbers" in str(found)
    assert check_future(lambda X, y: np.roll(y, -1) + 0.1 * noise.normal(size=n), slow, y, order=time).uses_future


def test_labels_of_another_series_are_not_later_ones():
    series = time // 50

    def whole_series_held_out(X, y):
        return np.array([y[series != name].mean() for name in series])

    found = check_future(whole_series_held_out, slow, y, order=time % 50, groups=series)
    assert found.moved == 0 and not found.uses_future


def test_a_forecast_that_gives_the_same_answer_twice_by_luck_is_not_accused():
    """Like a decision tree without random_state, which picks one of several equally good splits: past only, but not the same on every call."""
    accused = 0
    for seed in range(60):
        coin = np.random.default_rng(seed)

        def one_of_two_answers(X, y, coin=coin):
            return np.where(time < 50, np.nan, y[:50].mean() + 0.1 * coin.integers(2) * (time % 7))

        accused += check_future(one_of_two_answers, slow, y, order=time, seed=seed).uses_future
    assert accused <= 8  # 3 are expected by chance


def test_a_change_counts_only_if_it_comes_back_every_time():
    calls = []

    def changes_on_the_third_call(X, y):
        calls.append(1)
        return np.where(time < 50, np.nan, 0.5 + (len(calls) == 3))

    assert check_future(changes_on_the_third_call, slow, y, order=time).moved is None


# --- a third round of reviews ---------------------------------------------------------------------------------------


def test_a_forecast_that_goes_on_from_its_last_fit_is_not_accused():
    from sklearn.linear_model import LogisticRegression

    noise, models = np.random.default_rng(3).normal(size=(300, 5)), {}

    def warm(X, y):
        guess = np.full(300, np.nan)
        for start in range(100, 300, 25):
            model = models.setdefault(start, LogisticRegression(warm_start=True))
            guess[start:start + 25] = model.fit(X[:start], y[:start]).decision_function(X[start:start + 25])
        return guess

    assert check_future(warm, noise, np.arange(300) % 2, order=np.arange(300)).moved is None


def lag(y, series, by=1):
    """The outcome `by` rows ago in the same series, nan where there is none."""
    known = np.r_[np.zeros(by, dtype=bool), series[by:] == series[:-by]]
    return np.where(known, np.roll(y, by), np.nan).astype(float)


def test_short_series_are_judged_by_the_steps_they_have():
    patient, visit, outcome = np.repeat(np.arange(60), 5), np.tile(np.arange(5), 60), rng.integers(2, size=300)
    assert not check_future(lambda X, y: lag(y, patient), np.zeros((300, 1)), outcome, order=visit, groups=patient).uses_future
    with pytest.raises(ValueError, match="fewer than 10 predictions"):
        check_future(lambda X, y: y * 1.0, np.zeros((300, 1)), outcome, order=np.zeros(300))


def test_a_leak_from_the_next_row_only_is_not_called_zero_percent():
    long = np.arange(1500)
    found = check_future(lambda X, y: np.r_[y[1:], 0].astype(float), np.zeros((1500, 1)), long % 2, order=long)
    assert found.uses_future and " 0%" not in str(found) and "less than 1% of earlier predictions" in str(found)


@pytest.mark.parametrize("unit", [1, -1])
def test_a_sound_rule_that_bets_on_reversal_or_on_a_trend_is_not_accused(unit):
    """Shuffling deals out a fixed set of labels, so after many high ones fewer are left."""
    def average_so_far(X, y):
        return np.where(time < 10, np.nan, unit * (np.cumsum(y) - y) / np.maximum(time, 1))

    accused = sum(check_future(average_so_far, slow, rng.integers(2, size=n), order=time, seed=seed).uses_future for seed in range(60))
    assert accused <= 8  # 3 are expected by chance


def test_the_size_of_a_prediction_counts_only_through_its_rank():
    def check(size):
        noise = np.random.default_rng(0)  # never the same answer twice, so only the next labels can tell
        return check_future(lambda X, y: size(np.roll(y, -1) + noise.normal(size=n)), slow, y, order=time)

    plain, huge = check(np.asarray), check(np.sinh)
    assert plain.uses_future and huge.lower_bound == pytest.approx(plain.lower_bound)


def test_series_with_one_later_row_cannot_be_checked_by_a_change_and_the_result_says_so():
    patient, visit = np.repeat(np.arange(60), 3), np.tile(np.arange(3), 60)

    def spread_of_all_visits(X, y):
        return np.where(visit == 0, np.nan, y.reshape(60, 3).std(axis=1)[patient])

    found = check_future(spread_of_all_visits, np.zeros((180, 1)), rng.integers(2, size=180), order=visit, groups=patient)
    assert found.moved is None and "at least two later rows" in str(found)


def test_a_forecast_may_use_things_that_cannot_be_copied(tmp_path):
    with open(tmp_path / "notes.txt", "w") as notes:
        assert not check_future(lambda X, y: lag(y, np.zeros(n)), {"file": notes}, y, order=time).uses_future


def test_a_leak_in_the_second_series_only_is_found():
    series = (time >= 120).astype(int)

    def leaks_there(X, y):
        return np.where(series == 1, y[series == 1].mean() + y[-1], 0.5)

    assert check_future(leaks_there, slow, y, order=time, groups=series).moved


def test_a_leak_in_the_longest_of_many_series_is_found():
    series = np.r_[np.repeat(np.arange(10), 10), np.full(100, 10)]
    assert check_future(lambda X, y: np.where(series == 10, y[-1], 0.5), slow, y, order=time, groups=series).moved


def test_the_row_just_after_a_change_is_not_judged():
    """The label of the row itself is among the later ones, and a forecast of the last outcome moves there."""
    assert check_future(lambda X, y: lag(y, np.zeros(n)), slow, y, order=time).moved == 0


def test_rows_that_are_predicted_only_sometimes_say_nothing():
    known_later = np.arange(150, 200)

    def skips_some(X, y):
        return np.where((time < 50) | ((time < 100) & (y[known_later].mean() > y[150])), np.nan, y[:50].mean())

    assert check_future(skips_some, slow, y, order=time).moved == 0


@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e9])
def test_the_unit_of_the_outcome_makes_no_difference(unit):
    def rounds_differently(X, y, call=[0]):  # noqa: B006  the last digit depends on the call, as it does with several threads
        call[0] += 1
        return np.cumsum(y)[::1] * 0 + y[:50].mean() * (1 + 1e-13 * (call[0] % 2)) + 0.0 * time

    outcome = rng.normal(size=n) * unit
    assert check_future(lambda X, y: np.where(time < 50, np.nan, rounds_differently(X, y)), slow, outcome, order=time).moved == 0
    assert check_future(everything, slow, outcome, order=time).moved


def test_a_forecast_that_edits_its_labels_changes_nothing_for_the_next_call():
    def careless(X, y):
        guess = lag(y, np.zeros(n))
        y[:] = 0
        return guess

    assert check_future(careless, slow, y, order=time).correlations.std() > 0


@pytest.mark.parametrize("rows", [3, 8, 20])
def test_holding_out_whole_series_with_balanced_folds_is_not_accused(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    draw, series = np.random.default_rng(0), np.repeat(np.arange(40), rows)
    X, outcome = draw.normal(size=(40 * rows, 4)), draw.integers(2, size=40 * rows)

    def held_out(X, y):
        return cross_val_predict(LogisticRegression(), X, y, groups=series, cv=StratifiedGroupKFold(5), method="predict_proba")[:, 1]

    assert not check_future(held_out, X, outcome, order=np.tile(np.arange(rows), 40), groups=series).moved


@pytest.mark.parametrize("call", [6, 8, 10, 12, 14])
def test_one_different_answer_in_any_repeat_is_enough_to_drop_an_accusation(call):
    """Calls 1 and 2 give the same labels, 3 to 6 other later ones, and then each kind comes back four times."""
    calls = []

    def leaks_but_slips_once(X, y):
        calls.append(1)
        return np.full(n, y[190:].mean() + y[199]) + (len(calls) == call and call > 6)

    found = check_future(leaks_but_slips_once, slow, np.arange(n) * 1.0, order=time)
    assert found.moved is None if call > 6 else found.moved


def test_a_series_of_three_rows_can_be_checked_if_its_first_row_is_predicted():
    patient, visit = np.repeat(np.arange(60), 3), np.tile(np.arange(3), 60)
    found = check_future(lambda X, y: y.reshape(60, 3)[:, 2][patient], np.zeros((180, 1)), rng.normal(size=180), order=visit, groups=patient)
    assert found.moved == 1


def test_a_step_with_fewer_than_ten_predictions_is_left_out():
    """Of the last 12 rows, 10 have two later rows, so only two steps can be judged. The last 11 are too few."""
    def last(rows):
        noise = np.random.default_rng(0)  # never the same answer twice, so only the next labels can tell
        return lambda X, y: np.where(time < n - rows, np.nan, np.roll(y, -5) + 1e-6 * noise.normal(size=n))

    with pytest.raises(ValueError, match="fewer than 10 predictions"):
        check_future(last(11), slow, time * 1.0, order=time)
    two, five = (check_future(last(12), slow, time * 1.0, order=time, steps=steps) for steps in (2, 5))
    assert two.lower_bound == five.lower_bound


def test_the_series_with_the_most_predictions_are_cut_not_the_longest():
    """Six long series without predictions come first, and a short one with predictions leaks."""
    series = np.r_[np.repeat(np.arange(6), 30), np.full(20, 6)]
    assert check_future(lambda X, y: np.where(series == 6, y[-5:].mean() + y[-1], np.nan), slow, np.arange(n) * 1.0, order=time, groups=series).moved


# --- several series, and predictions that come and go ----------------------------------------------------------------


@pytest.mark.parametrize("series_count, rows", [(200, 2), (100, 3), (60, 5), (20, 30)])
def test_the_average_of_the_whole_series_is_found_as_a_leak(series_count, rows):
    """Trading places keeps the average of a series, so only the comparison with the later rows of all series can tell."""
    series, visit = np.repeat(np.arange(series_count), rows), np.tile(np.arange(rows), series_count)
    outcome = np.random.default_rng(1).integers(2, size=len(series))

    def own_average(X, y):
        return (np.bincount(series, y) / rows)[series]

    assert check_future(own_average, np.zeros((len(series), 1)), outcome, order=visit, groups=series).uses_future


def test_two_visits_per_patient_are_enough_to_find_the_next_outcome():
    patient, visit = np.repeat(np.arange(200), 2), np.tile([0, 1], 200)
    found = check_future(lambda X, y: np.where(visit == 0, np.roll(y, -1), np.nan), np.zeros((400, 1)), rng.integers(2, size=400), order=visit, groups=patient)
    assert found.uses_future and found.correlations.mean() == pytest.approx(1, abs=0.05)


def test_rare_outcomes_in_short_series_are_still_checked_by_a_change():
    patient, visit = np.repeat(np.arange(100), 4), np.tile(np.arange(4), 100)
    for seed in range(20):
        outcome = (np.random.default_rng(seed).random(400) < 0.1).astype(int)
        found = check_future(lambda X, y: np.where(visit < 3, np.roll(y, -1), np.nan), np.zeros((400, 1)), outcome, order=visit, groups=patient, seed=seed)
        assert found.moved


def test_a_sound_forecast_that_stops_when_the_past_was_high_is_not_accused():
    """How many rows it predicts depends on the labels, so the number says something about the later ones."""
    def careful(X, y):
        before = np.cumsum(y) - y
        return np.where((time < 10) | (2 * before - time > 3), np.nan, before / np.maximum(time, 1))

    accused = sum(check_future(careful, slow, np.random.default_rng(seed).integers(2, size=n), order=time, seed=seed).uses_future for seed in range(60))
    assert accused <= 8  # 3 are expected by chance


def test_too_few_later_rows_ask_for_the_series():
    with pytest.raises(ValueError, match="pass groups"):
        check_future(lambda X, y: y * 1.0, np.zeros((200, 1)), y, order=time // 100)


# --- the last reviews -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [lambda y: (y - y.mean()) / y.std(), lambda y: (y - y.min()) / np.ptp(y)])
def test_scaling_a_single_series_by_all_of_its_outcomes_is_found(scale):
    found = 0
    for seed in range(10):
        level = np.cumsum(np.random.default_rng(seed).normal(size=n))
        found += check_future(lambda X, y: np.r_[np.nan, scale(y)[:-1]], slow, level, order=time, seed=seed).uses_future
    assert found >= 5


@pytest.mark.parametrize("count, warned", [(1, False), (3, True), (10, True), (11, False)])
def test_an_accusation_with_few_series_names_the_other_cause(count, warned):
    series, clock = np.arange(660) % count, np.arange(660) // count

    def next_outcome(X, y, noise=np.random.default_rng(0).normal(size=(200, 660)), call=[0]):  # noqa: B006, B008
        call[0] += 1
        return np.r_[y[count:], y[:count]] + 0.1 * noise[call[0]]

    text = str(check_future(next_outcome, np.zeros((660, 1)), rng.integers(2, size=660), order=clock, groups=series if count > 1 else None))
    assert text.startswith("uses the future") and ("holds out whole series" in text) == warned


def test_a_training_period_with_one_class_is_explained():
    from sklearn.linear_model import LogisticRegression

    def early(X, y):
        guess = np.full(n, np.nan)
        guess[20:] = LogisticRegression().fit(X[:20], y[:20]).predict_proba(X[20:])[:, 1]
        return guess

    rare = (np.arange(n) % 50 == 3).astype(int)
    with pytest.raises(ValueError, match=r"failed on shuffled labels: .*class.*return nan"):
        check_future(early, slow, rare, order=time)


def test_class_names_instead_of_numbers_are_explained():
    with pytest.raises(ValueError, match="must return numbers.*not the class names"):
        check_future(lambda X, y: y, slow, np.where(y == 1, "sick", "well"), order=time)


def test_a_long_series_does_not_take_much_longer_than_its_forecasts():
    import time as clock

    long, began = np.arange(100_000), clock.monotonic()
    check_future(lambda X, y: lag(y, np.zeros(len(long))), np.zeros((len(long), 1)), rng.integers(2, size=len(long)), order=long, n_null=2)
    assert clock.monotonic() - began < 10  # it took 13 seconds when every time was compared with every row
