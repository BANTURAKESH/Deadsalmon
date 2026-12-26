"""The experiment's own fast scores and folds are right, because its table rests on them."""

import numpy as np
import other_scores
import pytest
from other_scores import CLASS_SCORES, NUMBER_SCORES, folds, make_table
from sklearn import metrics

EXPECTED = {
    "AUC": lambda y, score: metrics.roc_auc_score(y, score),
    "balanced accuracy": lambda y, score: metrics.balanced_accuracy_score(y, score > 0),
    "accuracy": lambda y, score: metrics.accuracy_score(y, score > 0),
    "F1": lambda y, score: metrics.f1_score(y, score > 0, zero_division=0),
    "macro F1": lambda y, score: metrics.f1_score(y, score > 0, average="macro", zero_division=0),
    "average precision": metrics.average_precision_score,
    "R2": metrics.r2_score,
    "minus absolute error": lambda y, guess: -metrics.mean_absolute_error(y, guess),
    "minus root squared error": lambda y, guess: -metrics.root_mean_squared_error(y, guess),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_each_score_equals_the_one_in_scikit_learn(name):
    rng = np.random.default_rng(0)
    for _ in range(20):
        score = rng.normal(size=30).round(1)  # with ties
        if name in CLASS_SCORES:
            y = np.r_[0, 1, rng.integers(0, 2, 28)]
            assert CLASS_SCORES[name](y, score) == pytest.approx(EXPECTED[name](y, score))
            assert CLASS_SCORES[name](y, np.full(30, -1.0)) == pytest.approx(EXPECTED[name](y, np.full(30, -1.0)))
        else:
            y = rng.normal(size=30)
            assert NUMBER_SCORES[name](y, score) == pytest.approx(EXPECTED[name](y, score))


@pytest.mark.parametrize("cases", [0.2, 0.5, None])
def test_sound_folds_keep_people_together_and_leaky_ones_do_not(cases):
    X, y, person = make_table(np.random.default_rng(1), cases, repeats=True)
    fold = folds(y, person, np.random.default_rng(2))
    assert all(len(set(fold[person == p])) == 1 for p in set(person))
    single = folds(y, np.arange(len(y)), np.random.default_rng(2))
    assert any(len(set(single[person == p])) > 1 for p in set(person))


def test_every_fold_has_the_same_share_of_cases():
    _, y, person = make_table(np.random.default_rng(1), 0.2, repeats=True)
    fold = folds(y, person, np.random.default_rng(2))
    assert {y[fold == k].mean() for k in range(5)} == {0.2}


@pytest.mark.parametrize("cases", [0.2, 0.5, None])
def test_ten_folds_also_keep_people_together_and_each_has_cases(cases):
    _, y, person = make_table(np.random.default_rng(1), cases, repeats=True)
    fold = folds(y, person, np.random.default_rng(2), 10)
    assert set(fold) == set(range(10))
    assert all(len(set(fold[person == p])) == 1 for p in set(person))
    if cases:
        assert all(set(y[fold == k]) == {0, 1} for k in range(10))


def test_a_sound_pipeline_with_more_folds_than_the_trusted_one_scores_above_it_in_average_precision():
    tables = [other_scores.try_folds(0.2, True, table) for table in range(5)]
    assert {key[2] for key in tables[0]} == {"5 against 5", "10 against 5", "5 against 10"}
    excess = {level: np.mean([table["average precision", "sound", level][2] for table in tables])
              for level in ("5 against 5", "10 against 5", "5 against 10")}
    assert excess["10 against 5"] > 0.03
    assert abs(excess["5 against 5"]) < 0.02
    assert excess["5 against 10"] < -0.03


def test_the_folds_mode_saves_to_its_own_file_with_its_command_and_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(other_scores, "TABLES", 2)
    monkeypatch.setattr(other_scores, "SAVED", tmp_path / "default.txt")
    monkeypatch.setattr(other_scores, "SAVED_FOLDS", tmp_path / "folds.txt")
    monkeypatch.setattr("sys.argv", ["other_scores.py", "folds", "1"])
    other_scores.main()
    assert [path.name for path in tmp_path.iterdir()] == ["folds.txt"]
    text = (tmp_path / "folds.txt").read_text()
    assert "python experiments/other_scores.py folds" in text
    assert f"deadsalmon {other_scores.__version__}" in text and "of 2 tables" in text and "20 shuffles" in text
    assert text.count("10 against 5") >= 6 and text.count("average precision") == 4 and text.count("R2") == 2
